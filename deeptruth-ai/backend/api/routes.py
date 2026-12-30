"""
Backend API routes for video and image analysis.
"""

from fastapi import APIRouter, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException, Depends
from backend.video.analyzer import VideoAnalyzer, VideoAnalysisResult
from backend.preprocessing.face_processor import FacePreprocessor
from backend.models.architecture import DeepTruthEfficientNet
from backend.inference.engine import InferenceEngine
from backend.utils.config import load_config
from typing import Dict, Any
import torch
from collections import defaultdict

router = APIRouter(prefix="/api/v1", tags=["analysis"])

config = load_config()
device = "cuda" if torch.cuda.is_available() else "cpu"

# Initialize global model and analyzer
model = DeepTruthEfficientNet(model_name="efficientnet_b0", num_classes=2, pretrained=True)
model.to(device)
model.eval()

face_processor = FacePreprocessor(img_size=224)
video_analyzer = VideoAnalyzer(
    model=model,
    device=device,
    confidence_threshold=0.85,
    uncertainty_lower=0.40,
    uncertainty_upper=0.60,
    temporal_window=10
)


@router.post("/analyze/image", response_model=Dict[str, Any])
async def analyze_image_endpoint(file: UploadFile = File(...)):
    """Analyze a single uploaded image for deepfakes."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    
    processed_faces = face_processor.preprocess(img)
    predictions = []
    
    for item in processed_faces:
        pred = video_analyzer.inference_engine.predict_face(item["tensor"])
        predictions.append({
            "bbox": item["bbox"],
            "result": pred
        })
    
    # Compute overall classification
    all_labels = [p["result"]["label"] for p in predictions]
    if all_labels:
        label_counts = Counter(all_labels)
        majority_label = label_counts.most_common(1)[0][0]
        overall_label = majority_label if label_counts.most_common(1)[0][1] / len(all_labels) > 0.5 else "UNCERTAIN"
    else:
        overall_label = "UNCERTAIN"
    
    return {
        "status": "success",
        "overall_prediction": {
            "label": overall_label,
            "confidence": max([p["result"]["confidence"] for p in predictions], default=0)
        },
        "faces_detected": len(predictions),
        "predictions": predictions
    }


@router.post("/analyze/video", response_model=Dict[str, Any])
async def analyze_video_endpoint(file: UploadFile = File(...)):
    """Analyze an uploaded video for deepfakes."""
    contents = await file.read()
    
    # Save temporarily
    temp_path = f"/tmp/uploaded_{file.filename}"
    with open(temp_path, "wb") as f:
        f.write(contents)
    
    try:
        result = video_analyzer.analyze_video(temp_path, frame_interval=2)
        report = video_analyzer.generate_report(result)
        return {
            "status": "success",
            "analysis": report
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)


@router.websocket("/ws/live-analysis")
async def live_analysis_ws(websocket: WebSocket):
    """WebSocket endpoint for live webcam deepfake analysis."""
    await websocket.accept()
    
    try:
        while True:
            data = await websocket.receive_bytes()
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue
            
            processed_faces = face_processor.preprocess(frame)
            predictions = []
            
            for item in processed_faces:
                pred = video_analyzer.inference_engine.predict_face(item["tensor"])
                predictions.append({
                    "bbox": item["bbox"],
                    "result": pred
                })
            
            # Compute overall classification for this frame
            all_labels = [p["result"]["label"] for p in predictions]
            if all_labels:
                label_counts = Counter(all_labels)
                majority_label = label_counts.most_common(1)[0][0]
                overall_label = majority_label if label_counts.most_common(1)[0][1] / len(all_labels) > 0.5 else "UNCERTAIN"
            else:
                overall_label = "UNCERTAIN"
            
            await websocket.send_json({
                "faces_detected": len(predictions),
                "overall_prediction": {
                    "label": overall_label,
                    "confidence": max([p["result"]["confidence"] for p in predictions], default=0)
                },
                "predictions": predictions
            })
    except WebSocketDisconnect:
        pass
