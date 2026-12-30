import os
import yaml

DEFAULT_CONFIG = {
    "project": {
        "name": "DeepTruth AI",
        "version": "1.0.0",
        "environment": "development"
    },
    "hardware": {
        "device": "cuda", # auto-fallback to cpu implemented in code
        "mixed_precision": True
    },
    "preprocessing": {
        "img_size": 224,
        "face_detector": "mediapipe",
        "min_detection_confidence": 0.7
    },
    "training": {
        "batch_size": 32,
        "epochs": 20,
        "learning_rate": 1e-4,
        "weight_decay": 1e-2,
        "early_stopping_patience": 5
    },
    "inference": {
        "confidence_threshold": 0.85,
        "uncertainty_lower": 0.40,
        "uncertainty_upper": 0.60,
        "temporal_window_size": 10
    }
}

def load_config(config_path: str = None) -> dict:
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return DEFAULT_CONFIG
