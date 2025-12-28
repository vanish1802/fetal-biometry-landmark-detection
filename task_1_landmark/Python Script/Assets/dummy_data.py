import os
import numpy as np
import pandas as pd
import cv2

def create_dummy_dataset(base_dir, num_samples=10):
    """
    Creates a dummy dataset with synthetic images and csv for testing.
    """
    img_dir = os.path.join(base_dir, "Images")
    os.makedirs(img_dir, exist_ok=True)
    
    data = []
    
    for i in range(num_samples):
        img_name = f"sample_{i:03d}.png"
        img_path = os.path.join(img_dir, img_name)
        
        # Create a black image with white ellipses to mimic a head
        img = np.zeros((512, 512), dtype=np.uint8)
        center = (np.random.randint(200, 312), np.random.randint(200, 312))
        axes = (np.random.randint(80, 120), np.random.randint(60, 100))
        angle = np.random.randint(0, 180)
        cv2.ellipse(img, center, axes, angle, 0, 360, 255, -1)
        
        # Add some noise
        noise = np.random.normal(0, 20, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        cv2.imwrite(img_path, img)
        
        # Generate random landmarks roughly on the ellipse boundary (dummy)
        # BPD: A, C
        # OFD: b, d
        # Just random points for pipeline testing
        x1, y1 = center[0] - axes[1], center[1]
        x2, y2 = center[0] + axes[1], center[1]
        x3, y3 = center[0], center[1] - axes[0]
        x4, y4 = center[0], center[1] + axes[0]
        
        # rotate points logic omitted for simplicity of dummy data, just saving absolute coords that "look" like landmarks
        # Ideally we'd rotate them with the ellipse but this is just for code testing.
        
        data.append([img_name, x1, y1, x2, y2, x3, y3, x4, y4])
        
    df = pd.DataFrame(data, columns=['filename', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4'])
    csv_path = os.path.join(base_dir, "annotations.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Created dummy dataset at {base_dir}")
    print(f"Images in {img_dir}")
    print(f"Annotations in {csv_path}")
    return csv_path
