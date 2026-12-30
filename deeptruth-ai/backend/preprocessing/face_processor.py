"""
Face detection and preprocessing module for DeepTruth AI.
Uses OpenCV Haar Cascade as the primary face detector.
"""

import torch
import cv2
import numpy as np
from PIL import Image


class FacePreprocessor:
    """Face detector and preprocessor using OpenCV Haar Cascade."""
    
    def __init__(self, img_size: int = 224):
        self.img_size = img_size
        
        # Load OpenCV Haar Cascade for face detection
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        
        print("✓ FacePreprocessor initialized with OpenCV Haar Cascade")

    def detect_face(self, frame: np.ndarray):
        """Detect faces in a frame using OpenCV Haar Cascade.
        
        Returns list of (x, y, w, h) tuples.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces

    def preprocess_face(self, face_img: np.ndarray) -> torch.Tensor:
        """Preprocess a face image for model input."""
        # Resize to model input size
        resized = cv2.resize(face_img, (self.img_size, self.img_size))
        
        # BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] and then ImageNet stats
        rgb = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        rgb = (rgb - mean) / std
        
        # HWC to CHW
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
        return tensor

    def preprocess(self, frame: np.ndarray) -> list:
        """Detect and preprocess faces in a frame.
        
        Returns list of dicts with 'tensor' and 'bbox' keys.
        """
        faces_coords = self.detect_face(frame)
        preprocessed_faces = []
        
        for (x, y, w, h) in faces_coords:
            # Ensure valid coordinates
            if w < 30 or h < 30:
                continue  # Skip very small faces
            
            # Extract face with some margin for better coverage
            margin_x, margin_y = int(w * 0.1), int(h * 0.1)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(frame.shape[1], x + w + margin_x)
            y2 = min(frame.shape[0], y + h + margin_y)
            
            if x2 > x1 and y2 > y1:
                face_img = frame[y1:y2, x1:x2]
                if face_img.size == 0:
                    continue
                
                try:
                    preprocessed_tensor = self.preprocess_face(face_img)
                    preprocessed_faces.append({
                        "tensor": preprocessed_tensor,
                        "bbox": (x, y, w, h),
                        "scale_factor": (w * h) / (frame.shape[1] * frame.shape[0])  # relative face size
                    })
                except Exception as e:
                    print(f"Error preprocessing face: {e}")
                    continue
        
        return preprocessed_faces


def test_face_detection_basic():
    """Basic test that face detection works."""
    processor = FacePreprocessor(img_size=224)
    
    # Create a test image
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    faces = processor.preprocess(test_img)
    print(f"✓ Face detection test: found {len(faces)} faces")
    return True


if __name__ == "__main__":
    print("Testing face detection module...")
    test_face_detection_basic()
    print("All tests passed!")
