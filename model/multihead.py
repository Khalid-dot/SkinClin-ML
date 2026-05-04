# # model/multihead.py
# import torch
# import torch.nn as nn
# from timm import create_model


# class MultiHeadEfficientFormer(nn.Module):
#     def __init__(self, backbone_name, num_classes_dermnet=20, 
#                  num_classes_ham=7, pretrained=False):
#         super().__init__()
        
#         # Load backbone WITHOUT its original head
#         self.backbone = create_model(
#             backbone_name,
#             pretrained=pretrained,
#             num_classes=0,  # removes classification head, returns features
#         )
#         feat_dim = self.backbone.num_features
        
#         # Domain-specific BN adapters — critical for clinical vs dermoscopic gap
#         self.bn_dermnet = nn.BatchNorm1d(feat_dim)
#         self.bn_ham = nn.BatchNorm1d(feat_dim)
        
#         # Two heads
#         self.head_dermnet = nn.Sequential(
#             nn.Dropout(0.3),
#             nn.Linear(feat_dim, num_classes_dermnet)
#         )
#         self.head_ham = nn.Sequential(
#             nn.Dropout(0.3),
#             nn.Linear(feat_dim, num_classes_ham)
#         )
    
#     def forward(self, x, domain='dermnet'):
#         features = self.backbone(x)
#         if domain == 'dermnet':
#             features = self.bn_dermnet(features)
#             return self.head_dermnet(features)
#         else:
#             features = self.bn_ham(features)
#             return self.head_ham(features)
    
#     def forward_features(self, x):
#         """For XAI/Grad-CAM++ use only."""
#         return self.backbone(x)











import torch
import torch.nn as nn
from timm import create_model

class MultiHeadEfficientFormer(nn.Module):
    def __init__(self, backbone_name, num_classes_dermnet=23, 
                 num_classes_ham=7, pretrained=False):
        super().__init__()
        
        # Load backbone WITHOUT its original head
        self.backbone = create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,  # removes classification head, returns features
        )
        
        # --- FIX: Dummy pass to dynamically find feature dimension ---
        dummy_input = torch.randn(1, 3, 224, 224)
        self.backbone.eval()
        with torch.no_grad():
            dummy_out = self.backbone(dummy_input)
        feat_dim = dummy_out.shape[1]
        self.backbone.train() # Set back to train mode
        # -------------------------------------------------------------
        
        self.norm_dermnet = nn.LayerNorm(feat_dim)
        self.norm_ham = nn.LayerNorm(feat_dim)
        
        # Two heads
        self.head_dermnet = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, num_classes_dermnet)
        )
        self.head_ham = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, num_classes_ham)
        )
    
    def forward(self, x, domain='dermnet'):
        features = self.backbone(x)
        
        # --- FIX: Unpack tuple if the backbone returns one ---
        if isinstance(features, (tuple, list)):
            features = features[0]
        # -----------------------------------------------------
            
        if domain == 'dermnet':
            features = self.norm_dermnet(features)
            return self.head_dermnet(features)
        else:
            features = self.norm_ham(features)
            return self.head_ham(features)
    
    def forward_features(self, x):
        """For XAI/Grad-CAM++ use only."""
        features = self.backbone(x)
        if isinstance(features, (tuple, list)):
            features = features[0]
        return features