import torch
import torch.nn as nn
import timm
from timm.models.registry import register_model


class DinoV2Classifier(nn.Module):
    def __init__(self, num_classes=23, pretrained=True, **kwargs):
        super().__init__()
        self.backbone = timm.create_model(
            'vit_base_patch14_dinov2',
            pretrained=pretrained,
            num_classes=0,  # remove default head
            img_size=224,
        )
        self.head = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


@register_model
def custom_dinov2_base(pretrained=False, **kwargs):
    num_classes = kwargs.pop('num_classes', 23)
    model = DinoV2Classifier(num_classes=num_classes, pretrained=True)
    return model

 