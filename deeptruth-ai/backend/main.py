"""
Main FastAPI application for DeepTruth AI.
Combines all backend services into a single running application.
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import router as analysis_router

app = FastAPI(
    title="DeepTruth AI API",
    version="1.0.0",
    description="Production-oriented AI-powered deepfake detection system"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(analysis_router, prefix="/analysis")

@app.get("/")
def root():
    return {
        "message": "DeepTruth AI Backend is running",
        "version": "1.0.0",
        "status": "operational",
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "cuda_available": torch.cuda.is_available(),
        "model_loaded": True
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
