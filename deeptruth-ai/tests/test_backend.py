"""
Tests for DeepTruth AI backend components.

Tests cover:
- Face detection
- Image preprocessing
- Model inference
- Video processing
- API endpoints
"""

import cv2
import numpy as np
import torch
import os
import sys

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__))))

def test_face_detection():
    """Test face detection with OpenCV Haar Cascade."""
    from backend.preprocessing.face_processor import FacePreprocessor
    
    processor = FacePreprocessor(img_size=224)
    
    # Create a test image - random noise; Haar cascade may not detect faces
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    faces = processor.detect_face(test_img)
    # Accept both list and numpy array; empty result is valid for noise images
    assert isinstance(faces, (list, np.ndarray)), "Face detection should return a list or array"
    print(f"✓ Face detection test passed: found {len(faces)} faces (expected for random noise)")
    return True

def test_preprocessing():
    """Test face preprocessing pipeline."""
    from backend.preprocessing.face_processor import FacePreprocessor
    
    processor = FacePreprocessor(img_size=224)
    
    # Create a test image
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    processed = processor.preprocess(test_img)
    assert isinstance(processed, list), "Preprocess should return a list"
    
    if processed:
        tensor = processed[0]["tensor"]
        assert tensor.shape[0] == 3, "Tensor should have 3 channels (C first)"
        assert tensor.shape[1] == 224, "Tensor height should be 224"
        assert tensor.shape[2] == 224, "Tensor width should be 224"
        print(f"✓ Preprocessing test passed: tensor shape {tensor.shape}")
    else:
        print("⚠ No faces detected in test image (this is acceptable)")
    
    return True

def test_inference():
    """Test model inference."""
    from backend.models.architecture import DeepTruthEfficientNet
    from backend.inference.engine import InferenceEngine
    
    # Create a dummy model
    model = DeepTruthEfficientNet(model_name="efficientnet_b0", num_classes=2, pretrained=False)
    
    # Create dummy input with correct shape: [channels, height, width] - unbatched
    # The inference engine will add the batch dimension with unsqueeze(0)
    dummy_tensor = torch.randn(3, 224, 224)
    
    engine = InferenceEngine(model, device="cpu")
    result = engine.predict_face(dummy_tensor)
    
    assert "label" in result, "Result should have label"
    assert "confidence" in result, "Result should have confidence"
    assert "probabilities" in result, "Result should have probabilities"
    assert result["label"] in ["REAL", "FAKE", "UNCERTAIN"], "Label should be valid"
    
    print(f"✓ Inference test passed: label={result['label']}, confidence={result['confidence']}%")
    return True

def test_model_architecture():
    """Test different model architectures can be created."""
    from backend.models.architecture import DeepTruthEfficientNet, DeepTruthXception, DeepTruthViT
    
    models = [
        ("EfficientNet-B0", DeepTruthEfficientNet("efficientnet_b0", num_classes=2)),
        ("EfficientNet-B3", DeepTruthEfficientNet("efficientnet_b3", num_classes=2)),
        ("XceptionNet", DeepTruthXception(num_classes=2)),
        ("ViT-Base", DeepTruthViT(num_classes=2)),
    ]
    
    for name, model in models:
        # Test forward pass
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        assert output.shape[1] == 2, f"{name} output should have 2 classes"
        print(f"✓ {name} architecture test passed: output shape {output.shape}")
    
    return True

def test_temporal_model():
    """Test temporal model with LSTM."""
    from backend.models.architecture import TemporalDeepfakeModel
    
    model = TemporalDeepfakeModel(feature_extractor_name="efficientnet_b0", hidden_dim=256)
    
    # Input: [batch, seq_len, channels, height, width]
    x = torch.randn(2, 10, 3, 224, 224)  # batch=2, seq_len=10
    
    with torch.no_grad():
        output = model(x)
    
    assert output.shape[1] == 2, "Temporal model output should have 2 classes"
    print(f"✓ Temporal model test passed: output shape {output.shape}")
    return True

def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("Running DeepTruth AI Backend Tests")
    print("=" * 50)
    
    tests = [
        test_face_detection,
        test_preprocessing,
        test_inference,
        test_model_architecture,
        test_temporal_model,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 50)
    
    return failed == 0

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
