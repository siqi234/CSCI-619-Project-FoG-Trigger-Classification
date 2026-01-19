import os
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
import timm

from dataset import FoGDataset, TRIGGER_LABELS 
ROUND_NUM = 4

# ================== CONFIG ==================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE    = 4
THRESHOLD     = 0.25
BASE_LR       = 1e-5    # smaller LR for finetuning
WEIGHT_DECAY  = 1e-4
EPOCHS_FT     = 3       # a few epochs is enough for demo

# Paths to original labeled data
CAMPUS_TRAIN_CSV = "FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/train_labels.csv"
MALL_TRAIN_CSV   = "FoG_Detection_Dataset/FoG_Detection_Dataset/0912_Mall/train_labels.csv"

# Test CSVs (you can adjust which scenes you include)
CAMPUS_TEST_CSV  = "FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/test_labels.csv"
MALL_TEST_CSV    = "FoG_Detection_Dataset/FoG_Detection_Dataset/0912_Mall/test_labels.csv"
BEACH_TEST_CSV   = "FoG_Detection_Dataset/FoG_Detection_Dataset/1009_Beach/test_labels.csv"  # or test_labels if you have it
# BEACH_TEST_CSV   = "unlabel_pool/unlabeled_pool_cleaned_round4.csv"  # or test_labels if you have it


# Path to AL-selected CSV (with labels merged)
AL_SELECTED_CSV  = f"unlabel_pool/finetune_dataset.csv"

# Base checkpoint (before AL)
BASE_CKPT_PATH   = f"models/convnextv2_tiny_round{ROUND_NUM-1}.pth"

# New checkpoint (after AL finetune)
OUT_CKPT_PATH    = f"models/convnextv2_tiny_round{ROUND_NUM}.pth"


# ================== TRANSFORMS ==================
TRAIN_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.2, 0.2, 0.2, 0.1),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

EVAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


# ================== MODEL DEFINITION ==================
def create_convnextv2_tiny(num_labels: int):
    model_name = "convnextv2_tiny.fcmae_ft_in1k"

    backbone = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0,      # no classification head
        global_pool="avg",  # (B, C)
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


# ================== TRAIN / EVAL HELPERS ==================
def train_one_epoch(model, loader, optimizer, criterion, epoch):
    model.train()
    total_loss = 0.0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for images, labels in pbar:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        pbar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss


def eval_on_loader(model, loader, threshold=0.3, desc="eval"):
    from sklearn.metrics import f1_score, accuracy_score

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).float()

            all_preds.append(preds.cpu())
            all_targets.append(labels.cpu())

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()

    print(f"[{desc}] Pred positives per class:", all_preds.sum(axis=0))
    print(f"[{desc}] GT positives per class:", all_targets.sum(axis=0))

    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    subset_acc = accuracy_score(all_targets, all_preds)
    per_label_acc = (all_preds == all_targets).mean(axis=0)
    mean_label_acc = per_label_acc.mean()

    return macro_f1, subset_acc, per_label_acc, mean_label_acc


# ================== MAIN ==================
if __name__ == "__main__":
    print("Using device:", DEVICE)

    # ---------- 1) Load original labeled data ----------
    df_campus = pd.read_csv(CAMPUS_TRAIN_CSV)
    df_mall   = pd.read_csv(MALL_TRAIN_CSV)

    # Keep only image_path + trigger labels
    cols_for_training = ["image_path"] + TRIGGER_LABELS
    df_campus = df_campus[cols_for_training]
    df_mall   = df_mall[cols_for_training]

    df_train_all = pd.concat([df_campus, df_mall], ignore_index=True)
    print("Original labeled train size (Campus+Mall):", len(df_train_all))

    # ---------- 2) Load AL-selected data with labels ----------
    if os.path.exists(AL_SELECTED_CSV):
        df_al = pd.read_csv(AL_SELECTED_CSV)
        # make sure we use only the necessary columns
        df_al = df_al[cols_for_training]
        print("AL-selected labeled size:", len(df_al))
    else:
        raise FileNotFoundError(f"AL-selected CSV not found: {AL_SELECTED_CSV}")

    # ---------- 3) Combine old + new labeled data ----------
    df_train_all_with_al = pd.concat([df_train_all, df_al], ignore_index=True)
    print("Total train size after AL:", len(df_train_all_with_al))

    # ---------- 4) Train/val split ----------
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(
        df_train_all_with_al,
        test_size=0.2,
        random_state=42,
        shuffle=True,
        stratify=None  # you can try stratify on one label if you like
    )
    print("Train size:", len(train_df), "| Val size:", len(val_df))

    # ---------- 5) Build datasets & loaders ----------
    train_dataset = FoGDataset(train_df, TRIGGER_LABELS, transform=TRAIN_TRANSFORM)
    val_dataset   = FoGDataset(val_df,   TRIGGER_LABELS, transform=EVAL_TRANSFORM)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # ---------- 6) Build test loader (across all 3 scenes) ----------
    df_campus_test = pd.read_csv(CAMPUS_TEST_CSV)
    df_mall_test   = pd.read_csv(MALL_TEST_CSV)
    df_beach_test  = pd.read_csv(BEACH_TEST_CSV)

    df_campus_test = df_campus_test[cols_for_training]
    df_mall_test   = df_mall_test[cols_for_training]
    df_beach_test  = df_beach_test[cols_for_training]

    # df_test_all = pd.concat([df_campus_test, df_mall_test, df_beach_test], ignore_index=True)
    # print("Total test size (Campus+Mall+Beach):", len(df_test_all))

    test_dataset = FoGDataset(df_beach_test, TRIGGER_LABELS, transform=EVAL_TRANSFORM)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # ---------- 7) Create model & load base checkpoint ----------
    model = create_convnextv2_tiny(len(TRIGGER_LABELS)).to(DEVICE)

    print("Loading base checkpoint:", BASE_CKPT_PATH)
    ckpt = torch.load(BASE_CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print("Loaded base model.")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    # ---------- 8) Evaluate BEFORE finetuning (optional, for comparison) ----------
    print("\n=== BEFORE AL FINETUNE: Test performance (Beach)===")
    base_test_f1, base_test_acc, _, _ = eval_on_loader(
        model, test_loader, threshold=THRESHOLD, desc="Test (before AL)"
    )
    print(f"Base Test Macro F1: {base_test_f1:.4f} | Base Test Accuracy: {base_test_acc:.4f}\n")

    # ---------- 9) Finetune on combined dataset ----------
    best_val_f1 = 0.0

    # for epoch in range(1, EPOCHS_FT + 1):
    #     train_loss = train_one_epoch(model, train_loader, optimizer, criterion, epoch)
    #     train_f1, _, _, _ = eval_on_loader(model, train_loader, threshold=THRESHOLD, desc=f"Train epoch {epoch}")
    #     val_f1, _, _, _   = eval_on_loader(model, val_loader,   threshold=THRESHOLD, desc=f"Val epoch {epoch}")

    #     print(f"[FT Epoch {epoch:02d}] "
    #           f"Train Loss={train_loss:.4f} | Train F1={train_f1:.4f} | Val F1={val_f1:.4f}")

    #     if val_f1 > best_val_f1:
    #         best_val_f1 = val_f1
    #         torch.save(
    #             {
    #                 "model_state": model.state_dict(),
    #                 "labels": TRIGGER_LABELS,
    #             },
    #             OUT_CKPT_PATH
    #         )
    #         print("New best fine-tuned model saved (Val F1 = {:.4f})".format(best_val_f1))

    # ---------- 10) Evaluate AFTER finetuning ----------
    print("\n=== AFTER AL FINETUNE: Test performance (Beach)===")
    # reload best finetuned model (just to be safe)
    if os.path.exists(OUT_CKPT_PATH):
        best_ckpt = torch.load(OUT_CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(best_ckpt["model_state"])
        print("Loaded best finetuned model.")

    ft_test_f1, ft_test_acc, _, _ = eval_on_loader(
        model, test_loader, threshold=THRESHOLD, desc="Test (after AL)"
    )
    print(f"FT Test Macro F1: {ft_test_f1:.4f} | FT Test Accuracy: {ft_test_acc:.4f}")

    print("\n=== SUMMARY ===")
    print(f"Before AL: Test Macro F1 = {base_test_f1:.4f}, Acc = {base_test_acc:.4f}")
    print(f"After  AL: Test Macro F1 = {ft_test_f1:.4f}, Acc = {ft_test_acc:.4f}")
