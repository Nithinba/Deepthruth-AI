import torch
import torch.nn as nn
import timm

class DeepTruthEfficientNet(nn.Module):
    def __init__(self, model_name: str = "efficientnet_b0", num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

class DeepTruthXception(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        # Using tf_xception or xception from timm
        self.backbone = timm.create_model("xception41", pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

class DeepTruthViT(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

class TemporalDeepfakeModel(nn.Module):
    def __init__(self, feature_extractor_name: str = "efficientnet_b0", hidden_dim: int = 256, num_classes: int = 2):
        super().__init__()
        self.extractor = timm.create_model(feature_extractor_name, pretrained=True, num_classes=0) # feature extractor
        feature_dim = self.extractor.num_features
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        # x shape: [batch_size, seq_len, channels, height, width]
        b, s, c, h, w = x.shape
        x = x.view(b * s, c, h, w)
        features = self.extractor(x)
        features = features.view(b, s, -1)
        
        lstm_out, _ = self.lstm(features)
        # Take the last time step output
        out = self.classifier(lstm_out[:, -1, :])
        return out
