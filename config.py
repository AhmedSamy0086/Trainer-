"""
Configuration settings for the AI Microservice
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
TEMP_DIR = DATA_DIR / "temp_videos"
OUTPUT_DIR = DATA_DIR / "output_reports"
MODELS_DIR = BASE_DIR / "models"

# Create directories if they don't exist
TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    """Application settings"""
    
    # Server settings
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    # CORS settings
    ALLOWED_ORIGINS = os.getenv(
        "ALLOWED_ORIGINS", 
        "http://localhost:3000,http://localhost:5000"
    ).split(",")
    
    # Firebase settings
    FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "smart-tennis-coach")
    FIREBASE_CREDENTIALS_PATH = os.getenv(
        "FIREBASE_CREDENTIALS_PATH",
        str(BASE_DIR / "config" / "firebase-credentials.json")
    )
    
    # AI Service settings
    AI_SERVICE_API_KEY = os.getenv("AI_SERVICE_API_KEY", "")
    
    # Video processing settings
    MAX_VIDEO_DURATION_SECONDS = int(os.getenv("MAX_VIDEO_DURATION_SECONDS", "60"))
    MAX_VIDEO_SIZE_MB = int(os.getenv("MAX_VIDEO_SIZE_MB", "500"))
    FRAME_EXTRACTION_FPS = int(os.getenv("FRAME_EXTRACTION_FPS", "10"))
    
    # MediaPipe settings
    MEDIAPIPE_MODEL_COMPLEXITY = int(os.getenv("MEDIAPIPE_MODEL_COMPLEXITY", "2"))
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE = float(
        os.getenv("MEDIAPIPE_MIN_DETECTION_CONFIDENCE", "0.5")
    )
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE = float(
        os.getenv("MEDIAPIPE_MIN_TRACKING_CONFIDENCE", "0.5")
    )
    
    # Analysis settings
    IDEAL_ANGLES = {
        "serve": {
            "right_shoulder": {"min": 80, "max": 100, "ideal": 90},
            "right_elbow": {"min": 140, "max": 160, "ideal": 150},
            "right_hip": {"min": 160, "max": 180, "ideal": 170},
            "right_knee": {"min": 160, "max": 180, "ideal": 170},
            "spine_angle": {"min": 70, "max": 90, "ideal": 80},
        },
        "forehand": {
            "right_shoulder": {"min": 70, "max": 90, "ideal": 80},
            "right_elbow": {"min": 90, "max": 120, "ideal": 105},
            "right_hip": {"min": 140, "max": 160, "ideal": 150},
            "right_knee": {"min": 140, "max": 160, "ideal": 150},
            "spine_angle": {"min": 60, "max": 80, "ideal": 70},
        },
        "backhand": {
            "left_shoulder": {"min": 70, "max": 90, "ideal": 80},
            "left_elbow": {"min": 90, "max": 120, "ideal": 105},
            "left_hip": {"min": 140, "max": 160, "ideal": 150},
            "left_knee": {"min": 140, "max": 160, "ideal": 150},
            "spine_angle": {"min": 60, "max": 80, "ideal": 70},
        },
        "volley": {
            "right_shoulder": {"min": 80, "max": 100, "ideal": 90},
            "right_elbow": {"min": 100, "max": 130, "ideal": 115},
            "right_hip": {"min": 150, "max": 170, "ideal": 160},
            "right_knee": {"min": 150, "max": 170, "ideal": 160},
            "spine_angle": {"min": 70, "max": 90, "ideal": 80},
        },
    }
    
    # Error detection thresholds
    ERROR_THRESHOLDS = {
        "critical": 15,  # degrees deviation
        "warning": 10,
        "info": 5,
    }
    
    # Scoring weights
    SCORE_WEIGHTS = {
        "form": 0.4,
        "timing": 0.25,
        "balance": 0.2,
        "power": 0.15,
    }


# Create settings instance
settings = Settings()
