"""
Dataset preparation pipeline for DeepTruth AI.
Extracts faces from videos, creates balanced train/val/test splits.
"""

import os
import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm
import random

def extract_faces_from_video(video_path: str, output_dir: str, face_detector=None, max_frames: int = None):
    """Extract faces from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames_extracted = 0
    
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return 0
    
    os.makedirs(output_dir, exist_ok=True)
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames and frame_count >= max_frames:
            break
        
        # Detect faces
        if face_detector:
            faces = face_detector.detect_face(frame)
        else:
            # Simple fallback - detect largest face region
            faces = [(0, 0, frame.shape[1], frame.shape[0])]
        
        for (x, y, w, h) in faces:
            # Extract face with some margin
            margin_x, margin_y = int(w * 0.2), int(h * 0.2)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(frame.shape[1], x + w + margin_x)
            y2 = min(frame.shape[0], y + h + margin_y)
            
            if x2 > x1 and y2 > y1:
                face_img = frame[y1:y2, x1:x2]
                face_path = os.path.join(output_dir, f"frame_{frame_count}_face_{len(os.listdir(output_dir))}.jpg")
                cv2.imwrite(face_path, face_img)
        
        frame_count += 1
    
    cap.release()
    return frame_count


def create_balanced_split(
    real_videos: list,
    fake_videos: list,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    """
    Create train/val/test splits by original video.
    Prevents data leakage by splitting at the video level.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # Group by video source - ensure all frames from same video go to same split
    all_videos = [(vid, "real") for vid in real_videos] + [(vid, "fake") for vid in fake_videos]
    
    # Shuffle videos
    random.shuffle(all_videos)
    
    n_total = len(all_videos)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    splits = {
        "train": all_videos[:n_train],
        "val": all_videos[n_train:n_train + n_val],
        "test": all_videos[n_train + n_val:]
    }
    
    return splits


def write_dataset_yaml(
    base_dir: str,
    splits: dict,
    class_names: list = ["real", "fake"]
):
    """Write dataset YAML configuration for training."""
    yaml_content = f"""train: {base_dir}/train/images
val: {base_dir}/val/images
test: {base_dir}/test/images

nc: {len(class_names)}
names: {class_names}
"""
    
    # Write splits to directories
    for split_name, video_list in splits.items():
        split_dir = os.path.join(base_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        for video_id, label in video_list:
            src_dir = os.path.join(base_dir, f"{label}_frames", video_id)
            dst_dir = os.path.join(split_dir, "images")
            os.makedirs(dst_dir, exist_ok=True)
            # Copy frames
            if os.path.exists(src_dir):
                for f in os.listdir(src_dir):
                    shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))
    
    yaml_path = os.path.join(base_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    
    return yaml_path


if __name__ == "__main__":
    print("Dataset pipeline ready. Use create_balanced_split() and extract_faces_from_video()")
