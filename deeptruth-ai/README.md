# DeepTruth AI - Production Deepfake Detection System

A production-oriented AI-powered deepfake detection system featuring robust face detection, multi-model deep learning classifiers (EfficientNet, XceptionNet, Vision Transformer, Temporal LSTM/Transformer), real-time video/webcam inference, Grad-CAM model explainability, FastAPI backend, and a modern React + TypeScript + Tailwind CSS dashboard.

## Project Structure

```
deeptruth-ai/
    backend/
        api/
        detection/
        preprocessing/
        inference/
        tracking/
        video/
        models/
        training/
        evaluation/
        database/
        utils/
        main.py
    frontend/
        src/
            components/
            pages/
            services/
            hooks/
            layouts/
    datasets/
        real/
        fake/
    checkpoints/
    experiments/
    reports/
    tests/
    configs/
    requirements.txt
    README.md
```

## Setup Instructions

1. Install backend dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run backend server:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
3. Run frontend dashboard:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
