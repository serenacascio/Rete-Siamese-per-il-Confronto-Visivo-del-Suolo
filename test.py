"""
TEST - Siamese Network 

Dal training:
- stessa Resize(224,224) + Normalize(0.5,0.5,0.5)
- embedding L2-normalizzati
- checkpoint Lightning

Output (cartella results/):
- confusion matrix ROW-NORMALIZED (centroidi + kNN k=1/3/5/7)  
- ROC/AUC verification (cosine distance) 
- t-SNE embeddings

"""

import os
import glob
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.manifold import TSNE



# CONFIG

SEED = 42
DEVICE = "cpu" # usa "cuda" per GPU

CARTELLA_TEST = r"Dataset\Test" # cartella con immagini di test (non viste dal training)
CARTELLA_GALLERY = r"Dataset\Gallery"  # cartella con le classi per costruire galleria/centroidi
CHECKPOINT_DIR = r"checkpoints"

BATCH_SIZE = 64
NUM_WORKERS = 4
dimensione_immagine = (224, 224)

K_LIST = [1, 3, 5, 7]
N_PAIRS_VERIF = 4000  # coppie per ROC



# SEED (training)

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # determinismo extra (training)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(SEED)



# MODELLO (identico al training)

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 5),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 5),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 5),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, *dimensione_immagine)
            flatten_dim = self.conv(dummy).view(1, -1).size(1)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 64)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return nn.functional.normalize(x, p=2, dim=1)


class SiameseNetwork(nn.Module):
    # Nel test ci basta il forward che restituisce embedding
    def __init__(self, embedding_net):
        super().__init__()
        self.embedding_net = embedding_net

    def forward(self, x):
        return self.embedding_net(x)


def find_best_checkpoint(ckpt_dir: str) -> str:
    cands = sorted(glob.glob(os.path.join(ckpt_dir, "*.ckpt")))
    if not cands:
        raise FileNotFoundError(f"Nessun .ckpt trovato in: {ckpt_dir}")
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def load_model_from_ckpt(ckpt_path: str) -> nn.Module:
    model = SiameseNetwork(embedding_net=FeatureExtractor()).to(DEVICE).eval()
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    # Normalizza prefissi Lightning se presenti
    new_state = {}
    for k, v in state.items():
        kk = k
        if kk.startswith("embedding_net.embedding_net."):
            kk = kk.replace("embedding_net.embedding_net.", "embedding_net.", 1)
        new_state[kk] = v

    missing, unexpected = model.load_state_dict(new_state, strict=False)
    if missing:
        print("[WARN] Chiavi mancanti nel load_state_dict:", missing)
    if unexpected:
        print("[WARN] Chiavi inattese nel load_state_dict:", unexpected)

    return model


# DATASET: immagini singole

class SingleImageFolder(Dataset):
    """
    root/class_name/*.jpg
    Ritorna: (tensor_img, label_int, path)
    """
    def __init__(self, root_dir: str, class_to_idx: dict):
        self.samples = []
        self.class_to_idx = class_to_idx

        for cls in sorted(os.listdir(root_dir)):
            cls_path = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_path):
                continue
            if cls not in class_to_idx:
                continue
            for f in os.listdir(cls_path):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(cls_path, f), class_to_idx[cls]))

        self.transform = transforms.Compose([
            transforms.Resize(dimensione_immagine),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), torch.tensor(y, dtype=torch.long), path


def get_class_mapping(root_dir: str):
    classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    return class_to_idx, idx_to_class



# EMBEDDINGS + DISTANZE

@torch.no_grad()
def compute_embeddings(model, loader):
    embs, labels, paths = [], [], []
    for x, y, p in loader:
        x = x.to(DEVICE)
        z = model(x).cpu().numpy()  # già L2 norm
        embs.append(z)
        labels.append(y.numpy())
        paths.extend(list(p))
    return np.vstack(embs), np.concatenate(labels), paths


def cosine_distance_matrix(A, B):
    # embeddings L2-normalizzati: cosine sim = dot
    sim = A @ B.T
    return 1.0 - sim


def predict_centroids_cosine(test_embs, gallery_embs, gallery_labels, num_classes):
    centroids = []
    for c in range(num_classes):
        cls_embs = gallery_embs[gallery_labels == c]
        mu = cls_embs.mean(axis=0)
        mu = mu / (np.linalg.norm(mu) + 1e-12)
        centroids.append(mu)
    centroids = np.vstack(centroids)  # [C, d]

    dists = cosine_distance_matrix(test_embs, centroids)
    preds = np.argmin(dists, axis=1)
    return preds


def predict_knn_cosine(test_embs, gallery_embs, gallery_labels, k):
    dists = cosine_distance_matrix(test_embs, gallery_embs)
    nn_idx = np.argsort(dists, axis=1)[:, :k]
    nn_labels = gallery_labels[nn_idx]
    preds = np.array([np.bincount(row, minlength=np.max(gallery_labels) + 1).argmax() for row in nn_labels])
    return preds



# PLOT

def plot_confusion_matrix_row_norm(cm, idx_to_class, title, save_path):
    labels = [idx_to_class[i] for i in range(len(idx_to_class))]
    cm = np.array(cm, dtype=np.float64)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_plot = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    plt.figure(figsize=(7, 6))
    plt.imshow(cm_plot, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar(fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")

    thresh = cm_plot.max() / 2.0 if cm_plot.max() > 0 else 0.5
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            text = f"{cm_plot[i, j] * 100:.1f}%"
            plt.text(
                j, i, text,
                ha="center", va="center",
                fontsize=10,
                color="white" if cm_plot[i, j] > thresh else "black"
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc(labels_bin, scores, title, save_path):
    fpr, tpr, _ = roc_curve(labels_bin, scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return roc_auc


def plot_tsne(embs, labels, idx_to_class, title, save_path):
    tsne = TSNE(n_components=2, perplexity=20, learning_rate="auto", init="pca", random_state=SEED)
    proj = tsne.fit_transform(embs)
    plt.figure(figsize=(6, 5))
    for c in sorted(idx_to_class):
        m = labels == c
        plt.scatter(proj[m, 0], proj[m, 1], s=10, label=idx_to_class[c])
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()



# VERIFICATION (coppie pos/neg)

def sample_pairs(labels, n_pairs):
    by_class = {}
    for i, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(i)
    classes = list(by_class.keys())

    pos, neg = [], []
    for _ in range(n_pairs):
        if random.random() < 0.5:
            c = random.choice(classes)
            if len(by_class[c]) < 2:
                continue
            i1, i2 = random.sample(by_class[c], 2)
            pos.append((i1, i2))
        else:
            c1, c2 = random.sample(classes, 2)
            i1 = random.choice(by_class[c1])
            i2 = random.choice(by_class[c2])
            neg.append((i1, i2))
    return pos, neg


def pair_distances_cosine(embs, pos_pairs, neg_pairs):
    pos_d, neg_d = [], []
    for i, j in pos_pairs:
        pos_d.append(1.0 - float(np.dot(embs[i], embs[j])))
    for i, j in neg_pairs:
        neg_d.append(1.0 - float(np.dot(embs[i], embs[j])))
    return np.array(pos_d), np.array(neg_d)



# MAIN

def main():
    os.makedirs("results", exist_ok=True)

    ckpt_path = find_best_checkpoint(CHECKPOINT_DIR)
    print(f"[OK] Uso checkpoint: {ckpt_path}")

    model = load_model_from_ckpt(ckpt_path)

    # mapping classi dalla gallery (così è consistente)
    class_to_idx, idx_to_class = get_class_mapping(CARTELLA_GALLERY)

    ds_g = SingleImageFolder(CARTELLA_GALLERY, class_to_idx)
    ds_t = SingleImageFolder(CARTELLA_TEST, class_to_idx)

    lg = DataLoader(ds_g, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    lt = DataLoader(ds_t, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    gallery_embs, gallery_labels, _ = compute_embeddings(model, lg)
    test_embs, test_labels, _ = compute_embeddings(model, lt)

    num_classes = len(class_to_idx)
    print(f"Gallery: {len(ds_g)} immagini | Test: {len(ds_t)} immagini | Classi: {num_classes}")


    # CONFUSION MATRIX - Centroidi

    pred_c = predict_centroids_cosine(test_embs, gallery_embs, gallery_labels, num_classes)
    cm_c = confusion_matrix(test_labels, pred_c)
    plot_confusion_matrix_row_norm(
        cm_c, idx_to_class,
        "Confusion Matrix - Centroidi (cosine) [row-normalized]",
        "results/cm_centroids_cosine_norm.png"
    )


    # CONFUSION MATRIX - kNN (k=1/3/5/7) 

    for k in K_LIST:
        pred_k = predict_knn_cosine(test_embs, gallery_embs, gallery_labels, k=k)
        cmk = confusion_matrix(test_labels, pred_k)
        plot_confusion_matrix_row_norm(
            cmk, idx_to_class,
            f"Confusion Matrix - kNN (k={k}, cosine)",
            f"results/cm_knn_k{k}_cosine_norm.png"
        )


    # ROC/AUC verification (cosine distance)

    pos_pairs, neg_pairs = sample_pairs(test_labels, N_PAIRS_VERIF)
    pos_d, neg_d = pair_distances_cosine(test_embs, pos_pairs, neg_pairs)

    labels_bin = np.concatenate([np.zeros_like(pos_d), np.ones_like(neg_d)])  # 1 = negative
    scores = np.concatenate([pos_d, neg_d])  # più alto = più dissimile
    auc_c = plot_roc(labels_bin, scores, "ROC Verification (cosine distance)", "results/roc_verification_cosine.png")
    print(f"AUC (cosine) = {auc_c:.4f}")


    # t-SNE embeddings

    plot_tsne(test_embs, test_labels, idx_to_class, "t-SNE Embedding Space (Test)", "results/tsne_test_embeddings.png")

    print("Output in cartella: results/")


if __name__ == "__main__":
    main()