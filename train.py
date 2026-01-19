import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision.transforms as T
import timm
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd


from dataset import FoGDataset, TRIGGER_LABELS

# CONFIGS
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


EPOCHS = 10
BATCH_SIZE = 4
THRESHOLD = 0.3
LR = 1e-4
WEIGHT_DECAY = 1e-4

## Transform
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

## Load dataset
df_campus      = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/train_labels.csv')
df_mall        = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/0912_Mall/train_labels.csv')
df_beach       = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/1009_Beach/train_labels.csv')
df_beach_test  = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/1009_Beach/test_labels.csv')
df_campus_test = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/test_labels.csv')
df_mall_test   = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/0912_Mall/test_labels.csv')
df_mixed_test  = pd.read_csv('WalkingData/selected_images_backup.csv')

df_train_all   = pd.concat([df_campus, df_mall, df_beach], ignore_index=True)
df_test_all    = pd.concat([df_campus_test, df_mall_test, df_beach_test], ignore_index=True)

train_df, val_df = train_test_split(df_train_all, test_size=0.20, random_state=42, shuffle=True)

## Dataset
train_dataset = FoGDataset(train_df, TRIGGER_LABELS, transform=TRAIN_TRANSFORM)
val_dataset   = FoGDataset(val_df, TRIGGER_LABELS, transform=EVAL_TRANSFORM)
# test_dataset  = FoGDataset(df_beach_test, TRIGGER_LABELS, transform=EVAL_TRANSFORM)
# test_dataset  = FoGDataset(df_campus_test, TRIGGER_LABELS, transform=EVAL_TRANSFORM)
# test_dataset  = FoGDataset(df_mall_test, TRIGGER_LABELS, transform=EVAL_TRANSFORM)

test_dataset  = FoGDataset(df_mixed_test, TRIGGER_LABELS, transform=EVAL_TRANSFORM)

## Dataloader
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# Model
def create_convnextv2_tiny(num_labels: int):
    model_name = "convnextv2_tiny.fcmae_ft_in1k"

    # num_classes=0 -> return features instead of logits
    # global_pool="avg" -> global average pooling to (B, C)
    backbone = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0,      # no classification head
        global_pool="avg",  # gives (B, num_features)
    )

    class MultiLabelConvNeXt(nn.Module):
        def __init__(self, backbone, num_labels):
            super().__init__()
            self.backbone = backbone
            self.classifier = nn.Linear(backbone.num_features, num_labels)

        def forward(self, x):
            feats = self.backbone(x)      # shape: (B, C)
            logits = self.classifier(feats)  # shape: (B, num_labels)
            return logits

    return MultiLabelConvNeXt(backbone, num_labels)

# Train one epoch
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

# Evaluation
def eval_on_loader(model, loader, threshold=0.5, desc="eval"):
    model.eval()
    all_preds = []
    all_targets = []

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

    print("Pred positives per class:", all_preds.sum(axis=0))
    print("GT positives per class:", all_targets.sum(axis=0))

    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    subset_acc = accuracy_score(all_targets, all_preds)
    per_label_acc = (all_preds == all_targets).mean(axis=0)
    mean_label_acc = per_label_acc.mean()

    return macro_f1, subset_acc, per_label_acc, mean_label_acc



# Main
if __name__ == '__main__':
    print('Using device:', DEVICE)
    model = create_convnextv2_tiny(len(TRIGGER_LABELS)).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_f1 = 0.0
    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    # for epoch in range(1, EPOCHS + 1):
    #     train_loss = train_one_epoch(model, train_loader, optimizer, criterion, epoch)
    #     scheduler.step()
    #     train_f1, _, _, _ = eval_on_loader(model, train_loader, threshold=THRESHOLD)
    #     val_f1, _, _, _   = eval_on_loader(model, val_loader,   threshold=THRESHOLD)

    #     print(f"[Epoch {epoch:02d}] "
    #           f"Train Loss={train_loss:.4f} | Train F1={train_f1:.4f} | Val F1={val_f1:.4f}")

    #     ## Save best by validation macro F1
    #     if val_f1 > best_val_f1:
    #         best_val_f1 = val_f1
    #         torch.save(
    #             {
    #                 "model_state": model.state_dict(),
    #                 "labels": TRIGGER_LABELS,
    #             },
    #             "convnextv2_tiny_all.pth"
    #         )
    #         print("New best model saved (Val F1 = {:.4f})".format(best_val_f1))

    ## LOSO Testing
    best_ckpt = torch.load("models/convnextv2_tiny_all.pth", map_location=DEVICE)
    model.load_state_dict(best_ckpt["model_state"])

    test_f1, test_acc, test_per_label_acc, test_mean_label_acc = eval_on_loader(model, test_loader, threshold=THRESHOLD)
    print("===== Campus+Mall+Beach → Mixed =====")
    print("Test Macro F1 on Mixed:", test_f1)
    print("Test Accuracy on Mixed:", test_acc)
    print("Test Per Label Accuracy on Mixed:", test_per_label_acc)
    print("Test Mean Label Accuracy on Mixed:", test_mean_label_acc)