import torch
import torch.nn as nn
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
import torch.nn.functional as F
from torch import Tensor
import numpy as np
from typing import Any, Optional, Tuple, Type
from swin_transformer_v2 import swin_transformer_v2_t, swin_transformer_v2_s, swin_transformer_v2_b, \
    swin_transformer_v2_l, swin_transformer_v2_h, swin_transformer_v2_g

class SwinBackbone(nn.Module):
    def __init__(self, input_resolution=(1024, 1024)):
        super(SwinBackbone, self).__init__()
        self.swin = swin_transformer_v2_t(
            input_resolution=(32,32),
            window_size=8,
            use_checkpoint=True,
            sequential_self_attention=False,
        )

        self.swin.load_state_dict(torch.load("swin_transformer_v2/cifar10_swin_t_deformable_best_model_backbone.pt"))
        self.swin.update_resolution(new_window_size=8, new_input_resolution=(1024, 1024))

        # Define conv layers after each fusion
        self.fuse3 = nn.Sequential(
            nn.Conv2d(768+384, 512, kernel_size=3, padding=1),  # C6 (768) + C5 (384)
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        self.fuse2 = nn.Sequential(
            nn.Conv2d(512+192, 384, kernel_size=3, padding=1),  # prev + C4 (192)
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        self.fuse1 = nn.Sequential(
            nn.Conv2d(384+96, 256, kernel_size=3, padding=1),   # prev + C3 (96)
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        self.final_fuse = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1),
            nn.GELU()
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        padh = 1024 - h
        padw = 1024 - w
        x = F.pad(x, (0, padw, 0, padh))

        features = self.swin(x)  # List: [C3, C4, C5, C6]
        C3, C4, C5, C6 = features  

        # Step 1: C6 → upsample to match C5
        
        x = F.interpolate(C6, size=C5.shape[-2:], mode='bilinear')
        x = torch.cat([x, C5], dim=1)  
        x = self.fuse3(x)# + C5         

        # Step 2: fuse with C4
        x = F.interpolate(x, size=C4.shape[-2:], mode='bilinear')
        x = torch.cat([x, C4], dim=1) 
        x = self.fuse2(x)# + C4            
        
        # Step 3: fuse with C3
        x = F.interpolate(x, size=C3.shape[-2:], mode='bilinear')
        x = torch.cat([x, C3], dim=1)  
        x = self.fuse1(x)# + C3  

        x = F.interpolate(x, size=[256, 256], mode='bilinear')
        x = self.final_fuse(x)           

        return x  # Feed into INR next

class INR(nn.Module):
    def __init__(self, imgsz, input_dim=272, hidden_dim=272, output_dim=256, num_layers=5, sigma=4, m=4):
        super(INR, self).__init__()
        self.imgsz = imgsz
        self.sigma = sigma
        self.m = m

        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList()

        self.layers.append(nn.Linear(input_dim, hidden_dim))
        self.activations.append(nn.PReLU())

        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.activations.append(nn.PReLU())

        self.layers.append(nn.Linear(hidden_dim, output_dim))

        self._init_weights()

    def forward(self, x):
        batch_size, channels, encoder_size, _ = x.shape

        # Generate positional encodings
        coords = get_coords([self.imgsz, self.imgsz], device=x.device, flatten=False)  # [imgsz, imgsz, 2]
        raw_coords = positional_encoding(coords, self.sigma, self.m, batch_size)  # [batch_size, 2 * m * input_dim, imgsz, imgsz]
        
        #x = F.interpolate(x, [self.imgsz, self.imgsz], mode='nearest')
        x = torch.cat((x, raw_coords), dim=1)  # [batch_size, channels + 4 * m, imgsz, imgsz] 256 + 64
        x = x.permute(0, 2, 3, 1).view(batch_size, self.imgsz * self.imgsz, -1) 

        # Pass through MLP layers with PReLU
        for layer, activation in zip(self.layers[:-1], self.activations):
            x = activation(layer(x)) + x

        x = self.layers[-1](x)
        #print(f"INR Output Shape: {x.shape}")
        #print(x)
        return x

    def _init_weights(self):
        """
        Initialize the weights of the MLP layers using Kaiming Uniform.
        """
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)


class DetectionHead(nn.Module):
    def __init__(self, input_dim=256, num_classes=1, hidden_dim=256, num_layers=5):
        """
        Detection Head for arbitrary resolution output.
        Args:
            input_dim (int): Dimensionality of INR output features.
            num_classes (int): Number of object classes.
            hidden_dim (int): Hidden layer dimension.
            num_layers (int): Number of layers in each task-specific head.
        """
        super(DetectionHead, self).__init__()
        
        # Task-specific heads
        self.cls_head = self._make_head(input_dim, num_classes, hidden_dim, num_layers) #BCEWithLogitsLoss focalLoss?

        self.share_head = self._make_head(input_dim, hidden_dim, hidden_dim, num_layers - 1)

        self.reg_head = self._make_head(hidden_dim, 4, hidden_dim, 2) # Add relu()? # 4 = [t, l, b, r] #GIoU Loss
        self.reg_relu = nn.ReLU(inplace=True)
        #self._make_head(input_dim, 4, hidden_dim, num_layers)  
        self.centerness_head = self._make_head(hidden_dim, 1, hidden_dim, 2)  # 1 = centerness score # BCELoss?
        #self._make_head(input_dim, 1, hidden_dim, num_layers) 
        
        self._init_weights()

    def _make_head(self, input_dim, output_dim, hidden_dim, num_layers):
        """
        Create a task-specific head using fully connected layers.
        """
        layers = [nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.PReLU()]
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.PReLU())
        layers.append(nn.Linear(hidden_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(self, features, resolution):
        """
        Forward pass for the detection head.
        Args:
            features (torch.Tensor): Input INR features [B, N, D], where N = H * W.
            resolution (tuple): Target resolution (H, W).
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - cls_logits: Classification scores [B, H, W, num_classes].
                - reg_preds: Bounding box offsets [B, H, W, 4].
                - centerness: Centerness scores [B, H, W, 1].
        """
        B, N, D = features.shape
        H, W = resolution, resolution
        
        # Task-specific predictions
        cls_logits = self.cls_head(features).sigmoid()  # [B, N, num_classes]
        shared_weight = self.share_head(features)
        
        reg_preds = self.reg_head(shared_weight)  # [B, N, 4]
        reg_preds = self.reg_relu(reg_preds)

        centerness = self.centerness_head(shared_weight).sigmoid()  # [B, N, 1]

        # Reshape outputs back to spatial dimensions
        cls_logits = cls_logits.view(B, H, W, -1)  # [B, H, W, num_classes]
        reg_preds = reg_preds.view(B, H, W, -1)  # [B, H, W, 4]
        centerness = centerness.view(B, H, W, -1)  # [B, H, W, 1]

        #print(f"Cls Pred: {cls_logits[0, :5, :5]}")  
        #print(f"Reg Pred: {reg_preds[0, :5, :5]}")  
        #print(f"Centerness: {centerness[0, :5, :5]}")  
        return cls_logits, reg_preds, centerness

    def _init_weights(self):
        """
        Initialize the weights of the MLP layers using Kaiming Uniform.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

class INRObjectDetection(nn.Module):
    def __init__(self, output_size, imgsz):
        super(INRObjectDetection, self).__init__()
        #self.backbone = SAMBackbone(sam, output_size=output_size) #ResNetFPNBackbone()
        self.backbone = SwinBackbone()
        self.inr = INR(output_size, input_dim=272)
        self.det_head = DetectionHead()
        self.resolution = output_size

    def forward(self, x):
        fpn_features = self.backbone(x)
        inr_features = self.inr(fpn_features)
        cls_pred, reg_pred, centerness_pred = self.det_head(inr_features, self.resolution)
        return cls_pred, reg_pred, centerness_pred


###############################################################################

def get_coords(shape, device='cuda', ranges=None, flatten=False):
    """ 
    Make coordinates at grid centers.
    Args:
        shape   (list): image size [H, W]
        ranges  (list): grid boundaries [[left, right], [down, up]] 
        flatten (bool): True
    Returns:
        coords  (torch.tensor): H * W, 2
    """
    # determine the center of each grid
    coord_seqs = []
    for i, n in enumerate(shape):
        if ranges is None:
            v0, v1 = -0.99, 0.99
        else:
            v0, v1 = ranges[i]
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n, device=device).float()
        coord_seqs.append(seq)
    
    # make mesh
    coords = torch.stack(torch.meshgrid(*coord_seqs,indexing='ij'), dim=-1)
    if flatten:
        coords = coords.view(-1, coords.shape[-1])
    return coords

def positional_encoding(v: Tensor, sigma: float, m: int, batch_size: int) -> Tensor:
    """
    Args:
        v (Tensor): input tensor of shape :math:`(N, *, text{input_size})`
        sigma (float): constant chosen based upon the domain of :attr:`v`
        m (int): [description]
    Returns:
        Tensor: mapped tensor of shape :math:`(N, *, 2 dot m dot \text{input_size})`
    """
    j = torch.arange(m, device=v.device)
    #coeffs = 2 * np.pi * sigma ** (j / m)
    coeffs = 2.0 ** j * np.pi
    vp = coeffs * torch.unsqueeze(v, -1)
    vp_cat = torch.cat((torch.cos(vp), torch.sin(vp)), dim=-1)
    return vp_cat.flatten(-2, -1).repeat(batch_size,1,1,1).permute(0, 3, 1, 2)

