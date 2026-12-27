"""ResNet-50 image features combined with the patient's sex."""
import timm
import torch
from torch import nn


class BoneAgeNet(nn.Module):
    def __init__(self, weights=None, pretrained=True):
        super().__init__()
        self.cnn = timm.create_model("resnet50", pretrained=pretrained and not weights, num_classes=0)
        if weights:
            from safetensors.torch import load_file
            result = self.cnn.load_state_dict(load_file(weights), strict=False)
            assert not result.missing_keys, "weights file does not match ResNet-50"
        self.head = nn.Sequential(
            nn.Linear(2048 + 32, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 1))
        self.sex = nn.Sequential(nn.Linear(1, 32), nn.ReLU())

    def forward(self, x, male):
        return self.head(torch.cat([self.cnn(x), self.sex(male)], 1))