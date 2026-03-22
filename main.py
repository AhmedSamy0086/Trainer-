"""
Smart Tennis Coach - AI Microservice
FastAPI-based service for tennis video analysis using MediaPipe and OpenCV
"""

import os
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import settings
from services.analysis_service import AnalysisService
from services.firebase_service import FirebaseService

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global service instances
analysis_service: AnalysisService = None
firebase_service: FirebaseService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global analysis_service, firebase_service
    
    # Startup
    logger.info("Starting AI Microservice...")
    
    # Initialize services
    firebase_service = FirebaseService()
    analysis_service = AnalysisService(firebase_service)
    
    logger.info("AI Microservice started successfully!")
    
    yield
    
    # Shutdown
    logger.info("Shutting down AI Microservice...")


# Create FastAPI app
app = FastAPI(
    title="Smart Tennis Coach AI Service",
    description="AI-powered tennis technique analysis service",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== REQUEST/RESPONSE MODELS ==============

class AnalyzeRequest(BaseModel):
    analysis_id: str
    video_url: str
    video_type: str
    user_id: str


class AnalyzeResponse(BaseModel):
    success: bool
    message: str
    job_id: str


class AnalysisResult(BaseModel):
    analysis_id: str
    status: str
    pose_data: dict
    angle_measurements: list
    detected_errors: list
    scores: dict
    comparison_result: dict
    error_message: str = None


class GeneratePlanRequest(BaseModel):
    plan_id: str
    player_id: str
    focus_areas: list
    duration_weeks: int
    sessions_per_week: int
    difficulty: str
    recent_analyses: list


class HealthResponse(BaseModel):
    status: str
    version: str


# ============== API ENDPOINTS ==============

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - health check"""
    return HealthResponse(
        status="healthy",
        version="1.0.0"
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version="1.0.0"
    )


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_video(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks
):
    """
    Start video analysis in background
    
    - Downloads video from Firebase Storage
    - Extracts frames using OpenCV
    - Performs pose estimation with MediaPipe
    - Calculates joint angles
    - Detects technique errors
    - Generates structured report
    - Uploads results to Firestore
    """
    try:
        logger.info(f"Received analysis request: {request.analysis_id}")
        
        # Add analysis task to background
        background_tasks.add_task(
            analysis_service.process_video_analysis,
            analysis_id=request.analysis_id,
            video_url=request.video_url,
            video_type=request.video_type,
            user_id=request.user_id
        )
        
        return AnalyzeResponse(
            success=True,
            message="Analysis started successfully",
            job_id=request.analysis_id
        )
        
    except Exception as e:
        logger.error(f"Error starting analysis: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-plan")
async def generate_plan(request: GeneratePlanRequest):
    """
    Generate AI training plan based on player analysis
    
    - Analyzes recent performance data
    - Identifies weak areas
    - Creates personalized exercises
    - Structures weekly sessions
    """
    try:
        logger.info(f"Received plan generation request: {request.plan_id}")
        
        # Generate plan
        plan_data = await analysis_service.generate_training_plan(
            plan_id=request.plan_id,
            player_id=request.player_id,
            focus_areas=request.focus_areas,
            duration_weeks=request.duration_weeks,
            sessions_per_week=request.sessions_per_week,
            difficulty=request.difficulty,
            recent_analyses=request.recent_analyses
        )
        
        return {
            "success": True,
            "plan_id": request.plan_id,
            "sessions": plan_data["sessions"],
            "title_ar": plan_data.get("title_ar"),
            "title_en": plan_data.get("title_en"),
            "description_ar": plan_data.get("description_ar"),
            "description_en": plan_data.get("description_en"),
        }
        
    except Exception as e:
        logger.error(f"Error generating plan: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analysis-status/{analysis_id}")
async def get_analysis_status(analysis_id: str):
    """Get analysis status and results"""
    try:
        status = await firebase_service.get_analysis_status(analysis_id)
        return status
    except Exception as e:
        logger.error(f"Error getting analysis status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== MAIN ENTRY POINT ==============

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        workers=1 if settings.DEBUG else 4
    )
