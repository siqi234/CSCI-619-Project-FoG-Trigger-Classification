import os
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import torch, torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
    
LABEL_COLS = ['floor_pattern_changes',
              'tight_turn',
              'dual_tasking',
              'narrow_passage',
              'distraction']

def unnormalize(img):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

    return img*std + mean 

class FoGTriggerDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None, split='train'): 
        self.df = pd.read_csv(csv_file)
        self.df = self.df[self.df['dataset_type']==split].reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        row = self.df.iloc[index]
        img_path = os.path.join(self.root_dir, row['image_name'])
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor(row[LABEL_COLS].values.astype(np.float32))

        filename = row['image_name']
        return image, labels, filename
    
# ======================test==================================
if __name__ == "__main__":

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

    print(train_dataset)
    print(train_loader)

    images, labels, filenames = next(iter(train_loader))
    

    grid = torchvision.utils.make_grid(unnormalize(images[:8]), nrow=4)
    plt.figure(figsize=(16, 5))
    plt.imshow(grid.permute(1,2,0))
    plt.axis('off')
    plt.show()

    print('Labels for the first 8 samples: ')
    print(labels[:8].numpy())

    print('Filenames in this batch:')
    print(filenames)