import torch
import torch.nn.functional as F
import numpy as np

class InferenceEngine:
    def __init__(self, model: torch.nn.Module, device: str = "cpu", confidence_threshold: float = 0.85):
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.model.eval()
        self.confidence_threshold = confidence_threshold

    @torch.no_grad()
    def predict_face(self, face_tensor: torch.Tensor) -> dict:
        x = face_tensor.unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        fake_prob = probs[0][1].item()
        real_prob = probs[0][0].item()

        # Classification logic with UNCERTAIN category
        # Classes: 0 -> REAL, 1 -> FAKE
        if fake_prob >= 0.60:
            label = "FAKE"
            confidence = fake_prob
        elif real_prob >= 0.60:
            label = "REAL"
            confidence = real_prob
        else:
            label = "UNCERTAIN"
            confidence = max(fake_prob, real_prob)

        return {
            "label": label,
            "confidence": round(confidence * 100, 2),
            "probabilities": {
                "real": round(real_prob * 100, 2),
                "fake": round(fake_prob * 100, 2)
            }
        }
