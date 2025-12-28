import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

class FetalUltrasoundDataset(Dataset):
    def __init__(self, img_dir, annotations_file, transform=None, img_size=(256, 256), heatmap_sigma=3):
        """
        Args:
            img_dir (str): Directory with all the images.
            annotations_file (str or pd.DataFrame): Path to the csv file with annotations or DataFrame. 
                                                    Expected format: image_name, x1, y1, x2, y2, x3, y3, x4, y4
            transform (callable, optional): Optional transform to be applied on a sample.
            img_size (tuple): Target image size (H, W).
            heatmap_sigma (int): Sigma for Gaussian heatmap.
        """
        self.img_dir = img_dir
        if isinstance(annotations_file, str):
            self.landmarks_frame = pd.read_csv(annotations_file)
        else:
            self.landmarks_frame = annotations_file
            
        self.transform = transform
        self.img_size = img_size
        self.heatmap_sigma = heatmap_sigma

    def __len__(self):
        return len(self.landmarks_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.img_dir, self.landmarks_frame.iloc[idx, 0])
        image = cv2.imread(img_name, cv2.IMREAD_GRAYSCALE)
        
        # Handle case where image might not exist (optional robust check)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_name}")

        orig_h, orig_w = image.shape
        
        # Resize image immediately to target size for consistency if no complex transform
        # Note: albumentations handles resizing if included in transform pipeline. 
        # Here we do manual resize if no transform, or rely on transform.
        # But to map landmarks correctly, we need scale factors.
        
        scale_x = self.img_size[1] / orig_w
        scale_y = self.img_size[0] / orig_h
        
        image = cv2.resize(image, (self.img_size[1], self.img_size[0]))
        
        # Get landmarks
        # Assumptions: cols 1-8 are x1, y1, ... x4, y4
        landmarks = self.landmarks_frame.iloc[idx, 1:].values.astype('float').reshape(-1, 2)
        
        # Rescale landmarks
        landmarks[:, 0] = landmarks[:, 0] * scale_x
        landmarks[:, 1] = landmarks[:, 1] * scale_y

        if self.transform:
            # Albumentations expects RGB usually, but works with grayscale if configured
            # For simplicity, convert to 3 channels or keep 1 depending on config.
            # Let's keep it numpy array for albumentations
            augmented = self.transform(image=image, keypoints=landmarks)
            image = augmented['image']
            landmarks = augmented['keypoints']
            
        # Ensure landmarks are numpy array after aug
        landmarks = np.array(landmarks)

        # Generate Heatmaps
        heatmaps = self.generate_heatmaps(landmarks, self.img_size, self.heatmap_sigma) # 4, H, W

        # Normalize image to [0, 1] and convert to tensor if not done by transform
        if not isinstance(image, torch.Tensor):
            image = image.astype(np.float32) / 255.0
            image = torch.from_numpy(image).unsqueeze(0) # 1, H, W

        heatmaps = torch.from_numpy(heatmaps).float()

        return {'image': image, 'heatmaps': heatmaps, 'landmarks': landmarks, 'orig_size': (orig_h, orig_w), 'image_name': self.landmarks_frame.iloc[idx, 0]}

    def generate_heatmaps(self, landmarks, img_size, sigma):
        """
        Generate 4 Gaussian heatmaps.
        """
        H, W = img_size
        num_landmarks = len(landmarks)
        heatmaps = np.zeros((num_landmarks, H, W), dtype=np.float32)
        
        x_grid = np.arange(W)
        y_grid = np.arange(H)
        xx, yy = np.meshgrid(x_grid, y_grid)
        
        for i, (x, y) in enumerate(landmarks):
            if x < 0 or y < 0 or x >= W or y >= H:
                continue # Landmark out of bounds
            
            # 2D Gaussian
            dist = (xx - x)**2 + (yy - y)**2
            heatmaps[i] = np.exp(-dist / (2 * sigma**2))
            
        return heatmaps

def get_transforms(img_size=(256, 256), train=True):
    if train:
        return A.Compose([
            A.Rotate(limit=15, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=0, p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussianBlur(p=0.1),
            # Normalize? We do manual normalization in Dataset for grayscale control
            # A.Normalize(mean=(0.5,), std=(0.5,)), 
            # ToTensorV2(), 
        ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
    else:
        return None # No test-time augmentation for now, just resizing handled in dataset

def create_dataloaders(img_dir, annotations_file, batch_size=16, img_size=(256, 256), val_split=0.1, test_split=0.1, num_workers=2):
    
    # Read full dataframe
    df = pd.read_csv(annotations_file)
    
    # Simple random split
    val_len = int(len(df) * val_split)
    test_len = int(len(df) * test_split)
    train_len = len(df) - val_len - test_len
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    train_df = df.iloc[:train_len]
    val_df = df.iloc[train_len:train_len+val_len]
    test_df = df.iloc[train_len+val_len:]
    
    train_dataset = FetalUltrasoundDataset(img_dir, train_df, transform=get_transforms(img_size, train=True), img_size=img_size)
    val_dataset = FetalUltrasoundDataset(img_dir, val_df, transform=get_transforms(img_size, train=False), img_size=img_size) # No aug for val
    test_dataset = FetalUltrasoundDataset(img_dir, test_df, transform=None, img_size=img_size) # No aug for test
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader
