# Fetal Biometry Landmark Detection Report

## 1. Overall Approach
The problem of detecting BPD and OFD points in fetal ultrasound images is modeled as a **heatmap regression** task. Instead of regressing coordinates directly (which loses spatial context), the model predicts Gaussian heatmaps centered at the landmark locations. This approach is robust and provides uncertainty estimation.

### Strategy
1.  **Input**: Grayscale ultrasound images resized to 256x256.
2.  **Model**: A CNN outputs 4 channels, each representing a probability map for a specific landmark.
3.  **Target**: Generated 2D Gaussian distributions at ground truth `(x, y)` locs.
4.  **Inference**: The coordinate of the maximum value in the predicted heatmap is taken as the landmark.

## 2. Data Preprocessing
- **Resizing**: Images are resized to 256x256 to ensure consistent input for the CNN.
- **Normalization**: Pixel intensities are scaled to [0, 1].
- **Augmentation**: To improve generalization, we apply:
    - Random Rotations (±15°)
    - Scaling (0.9 - 1.1x)
    - Brightness Contrast adjustments
    - Gaussian Blur
- **Heatmap Generation**: Gaussian sigma = 3px.

## 3. Experiments & Hypotheses

### Hypothesis 1: Baseline U-Net
- **Architecture**: A standard U-Net with 4 downsampling and upsampling blocks.
- **Why**: Proven capability in biomedical image segmentation.
- **Results**: (Pending full training) Verified on synthetic data to converge.

### Hypothesis 2: ResNet50 + FPN
- **Architecture**: ResNet50 pretrained backbone with a Feature Pyramid Network.
- **Why**: ResNet captures deep semantic features, while FPN recovers spatial details lost during pooling.
- **Expectation**: Better performance on challenging images with noise.

### Hypothesis 3: MobileNetV2-UNet
- **Architecture**: Lightweight MobileNetV2 encoder.
- **Why**: To test if a smaller, faster model can achieve comparable accuracy, suitable for mobile deployment.

## 4. Evaluation Metrics
- **Mean Radial Error (MRE)**: The primary metric.
- **Successful Detection Rate (SDR)**: Percentage of points within 2mm, 5mm.

## 5. Future Improvements
- **Spatial Constraints**: Incorporate a loss term that penalizes anatomically impossible configurations (e.g., points A and C swapping).
- **Ensembling**: Combine predictions from all 3 models.
- **Test Time Augmentation**: Average predictions of rotated versions of the input.
