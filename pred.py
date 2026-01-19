import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
import timm
import pandas as pd
import numpy as np
from tqdm import tqdm

from dataset import FoGDataset, TRIGGER_LABELS

ROUND_NUM = 2

# CONFIGS
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

BATCH_SIZE = 4

## Path to checkpoint
ROUND_NUM = 4
CKPT_PATH = f"models/convnextv2_tiny_round{ROUND_NUM}.pth"

## Path to the CSV that defines your "unlabeled" pool
UNLABELED_CSV = f"unlabel_pool/unlabeled_pool_cleaned_round{ROUND_NUM}.csv"
# UNLABELED_CSV = f"../WalkingData/selected_images.csv"


## Output paths
OUT_PROBS_NPY = f"aqc_scores/unlabeled_probs_beach_round{ROUND_NUM}.npy"
OUT_META_CSV  = f"aqc_scores/unlabeled_metadata_beach_round{ROUND_NUM}.csv"

## Transform
EVAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

# Model Definition
def create_convnextv2_tiny(num_labels: int):
    model_name = "convnextv2_tiny.fcmae_ft_in1k"

    backbone = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0,
        global_pool="avg",
    )

    class MultiLabelConvNeXt(nn.Module):
        def __init__(self, backbone, num_labels):
            super().__init__()
            self.backbone = backbone
            self.classifier = nn.Linear(backbone.num_features, num_labels)

        def forward(self, x):
            feats = self.backbone(x)          # (B, C)
            logits = self.classifier(feats)   # (B, num_labels)
            return logits

    return MultiLabelConvNeXt(backbone, num_labels)

# Prediction Function
@torch.no_grad()
def predict_unlabeled(model, loader, device):
    model.eval()
    num_samples = len(loader.dataset)
    num_labels = len(TRIGGER_LABELS)

    all_probs = np.zeros((num_samples, num_labels), dtype=np.float32)

    idx = 0
    pbar = tqdm(loader, desc="Predicting on unlabeled pool")
    for images, _ in pbar:  # labels are ignored, we treat this as unlabeled
        images = images.to(device)

        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()  # (B, num_labels)

        bsz = probs.shape[0]
        all_probs[idx:idx+bsz] = probs
        idx += bsz

    return all_probs

# Main Function
if __name__ == "__main__":

    print("Using device:", DEVICE)

    # 1) Load "unlabeled" dataframe
    unlabeled_df = pd.read_csv(UNLABELED_CSV)

    # 2) Build dataset & loader
    unlabeled_dataset = FoGDataset(unlabeled_df, TRIGGER_LABELS, transform=EVAL_TRANSFORM)
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,      # IMPORTANT: keep order stable for alignment with df
        num_workers=4
    )

    # 3) Create model and load checkpoint
    model = create_convnextv2_tiny(len(TRIGGER_LABELS)).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print("Loaded checkpoint from:", CKPT_PATH)

    # 4) Run prediction
    all_probs = predict_unlabeled(model, unlabeled_loader, DEVICE)

    # 5) Save outputs for acquisition function
    np.save(OUT_PROBS_NPY, all_probs)
    # also save the metadata (paths, scene, etc.) so you can match scores to images
    unlabeled_df['image_path'].to_csv(OUT_META_CSV, index=False)

    print(f"Saved probs to: {OUT_PROBS_NPY} (shape={all_probs.shape})")
    print(f"Saved metadata to: {OUT_META_CSV}")