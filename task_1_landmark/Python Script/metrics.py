import numpy as np
import torch

def get_coords_from_heatmap(heatmap):
    """
    Extract (x, y) coordinates from heatmap absolute maxima.
    Args:
        heatmap: (B, C, H, W) tensor or numpy array
    Returns:
        coords: (B, C, 2) array of (x, y)
    """
    if torch.is_tensor(heatmap):
        heatmap = heatmap.detach().cpu().numpy()
        
    B, C, H, W = heatmap.shape
    coords = np.zeros((B, C, 2))
    
    for b in range(B):
        for c in range(C):
            hm = heatmap[b, c]
            # Find the index of the maximum value
            # argmax returns linear index, unravel_index converts to (row, col) i.e. (y, x)
            # We want (x, y) for plotting and metrics usually
            y, x = np.unravel_index(np.argmax(hm), hm.shape)
            coords[b, c] = [x, y]
            
    return coords

def calculate_mre(pred_coords, gt_coords, pixel_spacing=None):
    """
    Calculate Mean Radial Error (Euclidean distance).
    Args:
        pred_coords: (B, C, 2)
        gt_coords: (B, C, 2)
        pixel_spacing: Optional, tuple of (x_spacing, y_spacing) to scale pixels to mm
    Returns:
        mre_per_point: (C,)
        mre_avg: float
    """
    # Distance: sqrt((x1-x2)^2 + (y1-y2)^2)
    diff = pred_coords - gt_coords
    
    if pixel_spacing is not None:
         diff[:, :, 0] *= pixel_spacing[0]
         diff[:, :, 1] *= pixel_spacing[1]
         
    squared_diff = diff ** 2
    dist = np.sqrt(np.sum(squared_diff, axis=2)) # (B, C)
    
    mre_per_point = np.mean(dist, axis=0) # (C,)
    mre_avg = np.mean(dist)
    
    return mre_avg, mre_per_point

def calculate_sdr(pred_coords, gt_coords, thresholds=[2.0, 5.0, 10.0]):
    """
    Calculate Successful Detection Rate (SDR) under different thresholds (in pixels or mm).
    """
    diff = pred_coords - gt_coords
    dist = np.sqrt(np.sum(diff ** 2, axis=2)) # (B, C)
    
    metrics = {}
    for th in thresholds:
        success = (dist <= th).astype(float)
        metrics[f'SDR_{th}'] = np.mean(success) * 100
        
    return metrics
