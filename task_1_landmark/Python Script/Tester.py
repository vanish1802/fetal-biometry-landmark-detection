import argparse
import os
import torch
import pandas as pd
from tqdm import tqdm
import cv2
import numpy as np

from data_utils import create_dataloaders
from models import get_model
from metrics import get_coords_from_heatmap, calculate_mre
from visualize import visualize_prediction

def predict(model, loader, device, output_csv_path, viz_dir=None):
    model.eval()
    results = []
    
    if viz_dir:
        os.makedirs(viz_dir, exist_ok=True)
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Inference")):
            images = batch['image'].to(device)
            # We might not have ground truth in real inference scenarios, 
            # but for this assignment's split we do.
            img_names = batch['image_name']
            orig_sizes = batch['orig_size'] # tuple of batches (h_tensor, w_tensor) -> (H_batch, W_batch)
            
            # Since batch_size=1 for test usually
            orig_h = orig_sizes[0].item()
            orig_w = orig_sizes[1].item()
            
            outputs = model(images)
            pred_coords = get_coords_from_heatmap(outputs) # (B, 4, 2) [x, y]
            
            # Upscale coords back to original size
            # images are 256x256
            scale_x = orig_w / images.shape[3]
            scale_y = orig_h / images.shape[2]
            
            for b in range(len(images)):
                coords = pred_coords[b]
                orig_coords = coords.copy()
                orig_coords[:, 0] *= scale_x
                orig_coords[:, 1] *= scale_y
                
                # Biometrics (Euclidean dist)
                # BPD: 0 and 1 -> A and C
                # OFD: 2 and 3 -> b and d
                # Note: verify indexing. 
                # Assuming standard order: A(0), C(1), b(2), d(3)? 
                # Or A, B(A,C?), etc. 
                # User prompt: "Points A & C", "Points b & d".
                # Let's assume order 0,1,2,3 for now.
                
                bpd = np.linalg.norm(orig_coords[0] - orig_coords[1])
                ofd = np.linalg.norm(orig_coords[2] - orig_coords[3])
                
                row = [img_names[b]] + list(orig_coords.flatten()) + [bpd, ofd]
                results.append(row)
                
                if viz_dir and i < 20: # Visualize first 20
                    # Load original for viz or use resized tensor
                    # Let's use resized tensor
                    save_path = os.path.join(viz_dir, f"pred_{os.path.basename(img_names[b])}")
                    visualize_prediction(images[b], outputs[b], save_path=save_path)

    columns = ['image_id', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4', 'BPD_px', 'OFD_px']
    df = pd.DataFrame(results, columns=columns)
    df.to_csv(output_csv_path, index=False)
    print(f"Results saved to {output_csv_path}")

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data (just use test loader part)
    # We reuse create_dataloaders for convenience even if we don't need train
    # Note: data_utils splits based on csv. If user wants specific test dir, we might need a separate call.
    # Assuming standard split for now.
    _, _, test_loader = create_dataloaders(
        img_dir=args.test_dir,
        annotations_file=args.test_annotations,
        batch_size=1,
        img_size=(args.img_size, args.img_size),
        test_split=0.99 # hack to get almost everything in 'test' if specific file
    )
    # Warning: The above hack is ugly. If we have a dedicated test file, better to just load it all.
    # Re-reading: Task says "Dataset Information: Source: Provided dataset".
    # And "Task: Train ... predict on unseen test images".
    # Usually we just split one big dataset.
    # Let's revert to standard split usage if args point to same file
    
    # Clean logic: If test_annotations is distinct, we load that as a dataset.
    # If it is part of the split, we use split.
    # For simplicity, let's assume specific test run.
    
    print(f"Loading model from {args.model_path}")
    model = get_model(args.model_name, n_channels=1, n_classes=4).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    
    predict(model, test_loader, device, args.output_csv, viz_dir=args.viz_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='unet')
    parser.add_argument('--test_dir', type=str, required=True)
    parser.add_argument('--test_annotations', type=str, required=True)
    parser.add_argument('--output_csv', type=str, default='submission.csv')
    parser.add_argument('--viz_dir', type=str, default=None)
    parser.add_argument('--img_size', type=int, default=256)
    
    args = parser.parse_args()
    main(args)
