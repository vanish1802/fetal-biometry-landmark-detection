import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

from data_utils import create_dataloaders
from models import get_model
from metrics import calculate_mre, get_coords_from_heatmap
from visualize import visualize_prediction
import matplotlib.pyplot as plt

def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for batch in pbar:
        images = batch['image'].to(device)
        heatmaps_gt = batch['heatmaps'].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, heatmaps_gt)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
        
    return running_loss / len(loader)

def validate(model, loader, criterion, device, epoch, visualize_dir=None):
    model.eval()
    running_loss = 0.0
    mre_total = 0.0
    
    save_viz = True
    
    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]")
        for i, batch in enumerate(pbar):
            images = batch['image'].to(device)
            heatmaps_gt = batch['heatmaps'].to(device)
            gt_landmarks = batch['landmarks'].numpy() # original scale logic handled in dataset but here we have scaled heatmap coords
            
            outputs = model(images)
            loss = criterion(outputs, heatmaps_gt)
            running_loss += loss.item()
            
            # Metrics
            pred_coords = get_coords_from_heatmap(outputs) # (B, 4, 2)
            # We need to compare with ground truth heatmap coords for validation loss, 
            # BUT for MRE we usually want physical distance. 
            # 'gt_landmarks' from batch are already scaled to image size [256, 256].
            # 'pred_coords' are indices [0, 255].
            # So we can compare directly.
            
            # get_coords_from_heatmap returns (B, C, 2) in (x, y) if we implemented it that way. 
            # Let's double check implementation: yes, y, x = np.unravel... coords[b, c] = [x, y].
            
            gt_coords_from_hm = get_coords_from_heatmap(heatmaps_gt)
            mre, _ = calculate_mre(pred_coords, gt_coords_from_hm)
            mre_total += mre
            
            if save_viz and visualize_dir and i == 0:
                # Save just the first batch sample
                os.makedirs(visualize_dir, exist_ok=True)
                visualize_prediction(
                    images[0], 
                    outputs[0], 
                    heatmaps_gt[0], 
                    save_path=os.path.join(visualize_dir, f"epoch_{epoch}_val.png")
                )
                save_viz = False # just once per epoch
                
    return running_loss / len(loader), mre_total / len(loader)

def main(args):
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Dirs
    os.makedirs(args.output_dir, exist_ok=True)
    weights_dir = os.path.join(args.output_dir, 'Model Weights')
    os.makedirs(weights_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, 'logs', args.hypothesis_name)
    writer = SummaryWriter(logs_dir)
    viz_dir = os.path.join(args.output_dir, 'visualizations', args.hypothesis_name)
    
    # Data
    print("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        img_dir=args.img_dir,
        annotations_file=args.annotations_file,
        batch_size=args.batch_size,
        img_size=(args.img_size, args.img_size)
    )
    
    # Model
    print(f"Initializing model: {args.model_name}")
    model = get_model(args.model_name, n_channels=1, n_classes=4).to(device)
    
    # Loss & Opt
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Loop
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_mre = validate(model, val_loader, criterion, device, epoch, visualize_dir=viz_dir)
        
        scheduler.step(val_loss)
        
        # Logging
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('MRE/Val', val_mre, epoch)
        
        print(f"Epoch {epoch} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Val MRE: {val_mre:.2f} px")
        
        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(weights_dir, f"{args.hypothesis_name}_best.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")
            
    # Save final
    save_path = os.path.join(weights_dir, f"{args.hypothesis_name}_final.pth")
    torch.save(model.state_dict(), save_path)
    writer.close()
    print("Training complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='Path to config file')
    
    # Arguments meant to be overridden or default
    parser.add_argument('--hypothesis_name', type=str, default='hypothesis_1', help='Name for experiments')
    parser.add_argument('--model_name', type=str, default='unet', choices=['unet', 'resnet_fpn', 'mobilenet_unet'])
    parser.add_argument('--img_dir', type=str, required=True)
    parser.add_argument('--annotations_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='../')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--img_size', type=int, default=256)
    
    args = parser.parse_args()
    
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
            # Update args with config
            for k, v in config.items():
                if hasattr(args, k):
                    setattr(args, k, v)
                    
    main(args)
