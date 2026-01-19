import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import timm

from dataset import TRIGGER_LABELS   # make sure this matches your labels

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.25

# ------------------ Transform ------------------
EVAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

# ------------------ Model ------------------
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
            feats = self.backbone(x)
            logits = self.classifier(feats)
            return logits

    return MultiLabelConvNeXt(backbone, num_labels)

# ------------------ Single Image Prediction ------------------
@torch.no_grad()
def predict_single_image(img_path, ckpt_path):

    print(f"Using device: {DEVICE}")

    # 1) Load model
    model = create_convnextv2_tiny(len(TRIGGER_LABELS)).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # 2) Load image
    img = Image.open(img_path).convert("RGB")
    inp = EVAL_TRANSFORM(img).unsqueeze(0).to(DEVICE)

    # 3) Forward pass
    logits = model(inp)
    probs = torch.sigmoid(logits).cpu().squeeze(0)
    preds = (probs > THRESHOLD).float()

    # 4) Print results
    print("\n===================================")
    print(f"Image: {img_path}")
    print("Predictions:")
    print("-----------------------------------")

    for i, label in enumerate(TRIGGER_LABELS):
        prob = probs[i].item()
        pred = int(preds[i].item())
        print(f"{label:15s}  prob={prob:.4f}   pred={pred}")

    print("===================================\n")

    return probs, preds


# ------------------ MAIN ------------------
if __name__ == "__main__":

    # ✏️ EDIT THESE TWO LINES
    IMAGE_PATH = "../WalkingData/ExoNet/DS-T-LG/['IMG_27_2'] frame 28968.jpg" 
    ".jpg"
    CKPT_PATH  = "models/convnextv2_tiny_round4.pth"

    predict_single_image(IMAGE_PATH, CKPT_PATH)
