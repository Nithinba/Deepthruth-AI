"""
Video analysis module for DeepTruth AI.
Handles uploaded video analysis, frame extraction, face tracking, and report generation.
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from collections import Counter
import time

from backend.preprocessing.face_processor import FacePreprocessor
from backend.inference.engine import InferenceEngine


class VideoAnalysisResult:
    """Data class to hold video analysis results."""
    def __init__(self):
        self.total_frames = 0
        self.faces_detected = 0
        self.predictions = []  # List of (frame_idx, face_bbox, label, confidence)
        self.suspicious_frames = []  # Frame indices with low confidence / high fake probability
        self.confidence_distribution = {"real": [], "fake": [], "uncertain": []}
        self.model_used = "Unknown"
        self.processing_time = 0.0


class VideoAnalyzer:
    def __init__(self, model: torch.nn.Module, device: str = "cpu", 
                 confidence_threshold: float = 0.85, uncertainty_lower: float = 0.40,
                 uncertainty_upper: float = 0.60, temporal_window: int = 10):
        self.device = device
        self.inference_engine = InferenceEngine(model, device=device, 
                                               confidence_threshold=confidence_threshold)
        self.face_processor = FacePreprocessor(img_size=224)
        self.confidence_threshold = confidence_threshold
        self.uncertainty_lower = uncertainty_lower
        self.uncertainty_upper = uncertainty_upper
        self.temporal_window = temporal_window
        self.model_used = "DeepTruth Model"
    
    def analyze_video(self, video_path: str, frame_interval: int = 1) -> VideoAnalysisResult:
        """
        Analyze a video file for deepfake content.
        
        Args:
            video_path: Path to video file
            frame_interval: Analyze every Nth frame
            
        Returns:
            VideoAnalysisResult with all predictions and statistics
        """
        result = VideoAnalysisResult()
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        result.total_frames = total_frames
        
        frame_idx = 0
        faces_tracked = 0
        processing_start = time.time()
        
        # Per-face temporal tracking
        face_history = defaultdict(lambda: {"labels": [], "confs": [], "bboxes": []})
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % frame_interval == 0:
                # Detect and process faces
                processed_faces = self.face_processor.preprocess(frame)
                
                for item in processed_faces:
                    bbox = item["bbox"]
                    face_id = f"face_{frame_idx}_{bbox[0]}_{bbox[1]}"
                    
                    # Predict
                    pred = self.inference_engine.predict_face(item["tensor"])
                    
                    # Track temporally
                    face_history[face_id]["labels"].append(pred["label"])
                    face_history[face_id]["confs"].append(pred["confidence"])
                    face_history[face_id]["bboxes"].append(bbox)
                    
                    faces_tracked += 1
                    result.predictions.append({
                        "frame": frame_idx,
                        "face_id": face_id,
                        "bbox": bbox,
                        "label": pred["label"],
                        "confidence": pred["confidence"],
                        "probabilities": pred["probabilities"]
                    })
                    
                    # Track confidence distribution
                    label = pred["label"]
                    if label in self.confidence_distribution:
                        self.confidence_distribution[label].append(pred["confidence"])
                    
                    # Check for suspicious frames (low confidence or uncertain)
                    if pred["label"] == "UNCERTAIN" or pred["confidence"] < self.confidence_threshold:
                        result.suspicious_frames.append(frame_idx)
            
            frame_idx += 1
        
        cap.release()
        
        result.faces_detected = faces_tracked
        result.processing_time = time.time() - processing_start
        
        # Compute overall classification using temporal smoothing
        result.overall_classification = self._compute_overall_classification(face_history)
        result.confidence_distribution = self._compute_distribution_stats(result.confidence_distribution)
        
        return result
    
    def _compute_overall_classification(self, face_history: dict) -> dict:
        """Compute overall video classification using temporal smoothing."""
        # Count predictions across all faces and frames
        all_labels = []
        all_confs = []
        
        for face_id, history in face_history.items():
            all_labels.extend(history["labels"])
            all_confs.extend(history["confs"])
        
        if not all_labels:
            return {"label": "UNCERTAIN", "confidence": 0.0}
        
        # Majority vote with confidence weighting
        label_counts = Counter(all_labels)
        most_common_label = label_counts.most_common(1)[0][0]
        majority_count = label_counts.most_common(1)[0][1]
        
        # Average confidence
        avg_confidence = np.mean(all_confs)
        
        # Adjust label based on confidence thresholds
        if majority_count / len(all_labels) < 0.5:
            # No clear majority
            final_label = "UNCERTAIN"
        elif most_common_label == "FAKE" and avg_confidence > 0.7:
            final_label = "FAKE"
        elif most_common_label == "REAL" and avg_confidence > 0.7:
            final_label = "REAL"
        else:
            final_label = "UNCERTAIN"
        
        return {
            "label": final_label,
            "confidence": round(avg_confidence * 100, 2),
            "majority_vote": most_common_label,
            "majority_ratio": majority_count / len(all_labels)
        }
    
    def _compute_distribution_stats(self, dist: dict) -> dict:
        """Compute statistics for confidence distribution."""
        stats = {}
        for key, values in dist.items():
            if values:
                stats[key] = {
                    "mean": round(np.mean(values) * 100, 2),
                    "min": round(np.min(values) * 100, 2),
                    "max": round(np.max(values) * 100, 2),
                    "count": len(values)
                }
            else:
                stats[key] = {"mean": 0, "min": 0, "max": 0, "count": 0}
        return stats
    
    def generate_report(self, result: VideoAnalysisResult) -> dict:
        """Generate a comprehensive analysis report."""
        total_predictions = len(result.predictions)
        real_count = sum(1 for p in result.predictions if p["label"] == "REAL")
        fake_count = sum(1 for p in result.predictions if p["label"] == "FAKE")
        uncertain_count = sum(1 for p in result.predictions if p["label"] == "UNCERTAIN")
        
        overall = result.overall_classification
        
        report = {
            "video_info": {
                "total_frames_analyzed": result.total_frames,
                "faces_detected": result.faces_detected,
                "processing_time_seconds": round(result.processing_time, 2),
                "model": self.model_used
            },
            "overall_classification": overall,
            "prediction_summary": {
                "total_predictions": total_predictions,
                "real_predictions": real_count,
                "fake_predictions": fake_count,
                "uncertain_predictions": uncertain_count,
                "real_percentage": round(real_count / total_predictions * 100, 2) if total_predictions > 0 else 0,
                "fake_percentage": round(fake_count / total_predictions * 100, 2) if total_predictions > 0 else 0,
                "uncertain_percentage": round(uncertain_count / total_predictions * 100, 2) if total_predictions > 0 else 0
            },
            "confidence_distribution": result.confidence_distribution,
            "suspicious_frames": sorted(list(set(result.suspicious_frames))),
            "individual_predictions": result.predictions[-50:]  # Last 50 for brevity
        }
        
        return report


if __name__ == "__main__":
    print("Video analysis module ready.")
