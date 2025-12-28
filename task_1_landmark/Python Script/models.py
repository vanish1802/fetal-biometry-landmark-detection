import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# --- Hypothesis 1: Standard U-Net ---
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=4):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = DoubleConv(64, 128)
        self.down2 = DoubleConv(128, 256)
        self.down3 = DoubleConv(256, 512)
        self.down4 = DoubleConv(512, 1024)
        
        self.pool = nn.MaxPool2d(2)
        self.up1 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.up_conv1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up_conv2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up_conv3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up_conv4 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(self.pool(x1))
        x3 = self.down2(self.pool(x2))
        x4 = self.down3(self.pool(x3))
        x5 = self.down4(self.pool(x4))
        
        x = self.up1(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.up_conv1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.up_conv2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.up_conv3(x)
        
        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up_conv4(x)
        
        logits = self.outc(x)
        return torch.sigmoid(logits)

# --- Hypothesis 2: ResNet50 + FPN (Feature Pyramid Network inspired) ---
class ResNetFPN(nn.Module):
    def __init__(self, n_channels=1, n_classes=4):
        super(ResNetFPN, self).__init__()
        
        # Load pre-trained ResNet -> Modification for 1 channel input
        resnet = models.resnet50(pretrained=True)
        if n_channels != 3:
            resnet.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Top-down layers
        self.latlayer1 = nn.Conv2d(1024, 256, kernel_size=1, stride=1, padding=0)
        self.latlayer2 = nn.Conv2d(512, 256, kernel_size=1, stride=1, padding=0)
        self.latlayer3 = nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0)
        
        # Lateral layers (channel reduction)
        self.toplayer = nn.Conv2d(2048, 256, kernel_size=1, stride=1, padding=0)
        
        # Smooth layers
        self.smooth1 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.smooth2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.smooth3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        
        # Final segmentation head (upsampling to original size)
        # We will upsample P2 (output of smooth3) by 4x to get back to original size (ResNet starts with /4 stride effectively after maxpool)
        self.final_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # 2x
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # 2x -> Now matches input resolution roughly
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, n_classes, kernel_size=1)
        )

    def _upsample_add(self, x, y):
        _, _, H, W = y.size()
        return F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False) + y

    def forward(self, x):
        # Bottom-up
        c1 = self.encoder0(x) 
        c2 = self.encoder1(c1)
        c3 = self.encoder2(c2)
        c4 = self.encoder3(c3)
        c5 = self.encoder4(c4)
        
        # Top-down
        p5 = self.toplayer(c5)
        p4 = self._upsample_add(p5, self.latlayer1(c4))
        p3 = self._upsample_add(p4, self.latlayer2(c3))
        p2 = self._upsample_add(p3, self.latlayer3(c2))
        
        # Smooth
        p2 = self.smooth3(p2)
        
        out = self.final_conv(p2)
        # Handle potential size mismatch if input size wasn't perfectly divisible
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
            
        return torch.sigmoid(out)

# --- Hypothesis 3: MobileNetV2-UNet (Efficient Architecture) ---
class MobileNetUNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=4):
        super(MobileNetUNet, self).__init__()
        
        self.backbone = models.mobilenet_v2(pretrained=True).features
        if n_channels != 3:
             # Basic adaptation: sum weights or just replace layer 
             # Recreating the first layer
             self.backbone[0][0] = nn.Conv2d(n_channels, 32, 3, 2, 1, bias=False)
        
        # MobileNetV2 features at different scales
        # 0-1: /2, 32 ch
        # 2-3: /4, 24 ch. idx 3
        # 4-6: /8, 32 ch. idx 6
        # 7-13: /16, 96 ch. idx 13
        # 14-18: /32, 1280 ch. idx 18
        
        self.decoder4 = nn.Sequential(
            nn.Conv2d(1280, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        ) # -> /16
        
        self.decoder3 = nn.Sequential(
            nn.Conv2d(256 + 96, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        ) # -> /8
        
        self.decoder2 = nn.Sequential(
            nn.Conv2d(128 + 32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        ) # -> /4
        
        self.decoder1 = nn.Sequential(
            nn.Conv2d(64 + 24, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        ) # -> /2
        
        self.final_up = nn.Sequential(
             nn.Conv2d(32 + 32, 32, 3, 1, 1), # mixing with low level feat maybe or just upsample
             nn.BatchNorm2d(32),
             nn.ReLU(),
             nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
             nn.Conv2d(32, n_classes, 1)
        )
        
    def forward(self, x):
        # Extract features
        # We need to run partial backbone passes
        x0 = x
        x1 = self.backbone[0:4](x0) # /4 (idx 3 endpoint) -> 24ch
        x2 = self.backbone[4:7](x1) # /8 (idx 6 endpoint) -> 32ch
        x3 = self.backbone[7:14](x2) # /16 (idx 13 endpoint) -> 96ch
        x4 = self.backbone[14:](x3) # /32 -> 1280ch
        
        d4 = self.decoder4(x4)
        d4 = torch.cat([d4, x3], dim=1)
        
        d3 = self.decoder3(d4)
        d3 = torch.cat([d3, x2], dim=1)
        
        d2 = self.decoder2(d3)
        d2 = torch.cat([d2, x1], dim=1)
        
        d1 = self.decoder1(d2)
        # For the final layer we might need features from input conv roughly or just upsample
        # To keep it simple, let's grab the output of first stride=2 conv for concatenation
        # Actually x1 starts at /2 (layer 0) then goes to /4. 
        # layer 0 is stride 2 -> /2. output 32 ch.
        feat_low = self.backbone[0:2](x0) # /2
        d1 = torch.cat([d1, feat_low], dim=1)
        
        out = self.final_up(d1)
        
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
            
        return torch.sigmoid(out)

def get_model(model_name, n_channels=1, n_classes=4):
    if model_name == "unet":
        return UNet(n_channels, n_classes)
    elif model_name == "resnet_fpn":
        return ResNetFPN(n_channels, n_classes)
    elif model_name == "mobilenet_unet":
        return MobileNetUNet(n_channels, n_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
