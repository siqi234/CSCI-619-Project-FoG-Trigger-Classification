import torch
import torch.nn as nn
import torchvision.models as models
from dataloader import FoGTriggerDataset
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

NUM_LABELS = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, NUM_LABELS)


criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

csv_file = 'FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/labels.csv'
img_dir  = 'FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/raw_images'

#transform
train_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

train_dataset = FoGTriggerDataset(csv_file, img_dir, transform=train_tf, split='train')
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=1)

# training loop
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for images, targets in train_loader:
        images, targets = images.to(device), targets.to(device).float()

        optimizer.zero_grad()
        outputs = model(images)  # shape: [batch, num_labels]
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")


# test.py
# wide_obstacle_course_rgb-00-09-10-000.png,1,1,0,0,0,test
test_image_path = 'FoG_Detection_Dataset/FoG_Detection_Dataset/0912_Mall/raw_images/wide_obstacle_course_rgb-00-09-10-000.png'
model.eval()
with torch.no_grad():
    outputs = model(test_image_path.unsqueeze(0).to(device))  # add batch dimension
    preds = torch.sigmoid(outputs)  # convert logits → probabilities
    preds = (preds > 0.5).int()     # threshold for multi-label prediction
    print(preds)

