import pandas as pd
from pathlib import Path
from typing import List, Optional

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

# CONFIGS
TRIGGER_LABELS = ["floor_pattern_changes", "tight_turn", "dual_tasking", "narrow_passage", 'distraction']
DATA_TYPE = ['train', 'test'] # dataset_type values
SCENE_NAME = ['0813_Campus', '0912_Mall', '1009_Beach']

# FoG Dataset
class FoGDataset(Dataset):
    """
        Dataset for FoG trigger multi-label classification.

        Expects CSV(s) with at least:
            - data: data frame or path
            - label columns: one or more 0/1 columns
            - transform: optional
    """
    ## initialization
    def __init__(self, data, label_columns, transform=None):
        # NEW: data can be either path or DataFrame
        if isinstance(data, str):
            df = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise ValueError("data must be a CSV path or a pandas DataFrame")

        self.data = df
        self.label_columns = label_columns
        self.transform = transform

        # ensure labels are numeric floats
        for col in self.label_columns:
            self.data[col] = pd.to_numeric(self.data[col], errors='coerce').fillna(0).astype('float32')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.data.iloc[idx]
        img_path = row['image_path']

        try:
            image = Image.open(img_path).convert('RGB')
        except (IOError, FileNotFoundError):
            print(f"Warning: Could not load image at {img_path}")
            # Return a black image as fallback to prevent crashing
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)

        labels = row[self.label_columns].to_numpy(dtype='float32')
        labels = torch.from_numpy(labels)

        return image, labels
    
    
# Main Function
if __name__ == '__main__':

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor()
    ])

    data_type = DATA_TYPE[0] # train/test

    campus_df = pd.read_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/{SCENE_NAME[0]}/{data_type}_labels.csv')
    mall_df   = pd.read_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/{SCENE_NAME[1]}/{data_type}_labels.csv')
    # beach_df  = pd.read_csv(f'FoG_Detection_Dataset/FoG_Detection_Dataset/{SCENE_NAME[2]}/{data_type}_labels.csv')

    train_df = pd.concat([campus_df, mall_df], ignore_index=True)

    train_dataset = FoGDataset(
        data=train_df,
        label_columns=TRIGGER_LABELS,
        transform=transform)
    
    print(len(train_dataset))
    img, y = train_dataset[0]
    print("Image shape:", img.shape)
    print("Labels:", y, y.dtype)