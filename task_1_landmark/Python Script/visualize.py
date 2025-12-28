import matplotlib.pyplot as plt
import numpy as np
import cv2

def visualize_prediction(image, pred_heatmaps, gt_heatmaps=None, save_path=None):
    """
    Visualize ground truth vs predicted heatmaps and landmarks.
    Args:
        image: (H, W) or (1, H, W) numpy/tensor
        pred_heatmaps: (4, H, W) numpy/tensor
        gt_heatmaps: (4, H, W) numpy/tensor (optional)
    """
    if isinstance(image, torch.Tensor):
        image = image.squeeze().cpu().numpy()
    if isinstance(pred_heatmaps, torch.Tensor):
        pred_heatmaps = pred_heatmaps.detach().cpu().numpy()
    if gt_heatmaps is not None and isinstance(gt_heatmaps, torch.Tensor):
        gt_heatmaps = gt_heatmaps.detach().cpu().numpy()
        
    # Collapse heatmaps to 1 channel for visualization (max projection or sum)
    pred_hm_viz = np.max(pred_heatmaps, axis=0)
    
    rows = 1
    cols = 2 if gt_heatmaps is None else 3
    
    plt.figure(figsize=(15, 5))
    
    # Original Image
    plt.subplot(rows, cols, 1)
    plt.imshow(image, cmap='gray')
    plt.title("Input Image")
    plt.axis('off')
    
    # Prediction
    plt.subplot(rows, cols, 2)
    plt.imshow(image, cmap='gray')
    plt.imshow(pred_hm_viz, cmap='jet', alpha=0.5)
    plt.title("Predicted Heatmap Overlay")
    plt.axis('off')
    
    # Ground Truth
    if gt_heatmaps is not None:
        gt_hm_viz = np.max(gt_heatmaps, axis=0)
        plt.subplot(rows, cols, 3)
        plt.imshow(image, cmap='gray')
        plt.imshow(gt_hm_viz, cmap='jet', alpha=0.5)
        plt.title("Ground Truth Heatmap Overlay")
        plt.axis('off')
        
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_comparisons(images, pred_coords, gt_coords, save_path=None):
    """
    Plot batch of images with landmarks
    """
    # Assuming batch size <= 4 for plot, if more just take first 4
    B = min(len(images), 4)
    
    plt.figure(figsize=(15, 5 * B))
    
    for i in range(B):
        img = images[i].squeeze().cpu().numpy()
        p_c = pred_coords[i]
        g_c = gt_coords[i]
        
        plt.subplot(B, 1, i+1)
        plt.imshow(img, cmap='gray')
        
        # Plot GT
        plt.scatter(g_c[:, 0], g_c[:, 1], c='g', marker='x', s=50, label='GT')
        # Plot Pred
        plt.scatter(p_c[:, 0], p_c[:, 1], c='r', marker='o', s=50, label='Pred')
        
        plt.legend()
        plt.title(f"Sample {i+1}")
        
    if save_path:
        plt.savefig(save_path)
        plt.close()
