"""
Video Processor Module
Handles video download, frame extraction, and preprocessing
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

from config import settings, TEMP_DIR

logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Processes tennis videos for analysis
    
    - Downloads videos from URLs
    - Extracts frames at specified FPS
    - Preprocesses frames for pose detection
    """
    
    def __init__(self):
        """Initialize video processor"""
        self.temp_dir = TEMP_DIR
        logger.info("VideoProcessor initialized")
    
    def download_video(self, video_url: str, analysis_id: str) -> str:
        """
        Download video from URL
        
        Args:
            video_url: URL to video (Firebase Storage or other)
            analysis_id: Analysis ID for naming
            
        Returns:
            Path to downloaded video file
        """
        logger.info(f"Downloading video for analysis: {analysis_id}")
        
        # Determine file extension
        parsed_url = urlparse(video_url)
        ext = Path(parsed_url.path).suffix or ".mp4"
        
        # Create temp file path
        video_path = self.temp_dir / f"{analysis_id}{ext}"
        
        try:
            # Download video
            response = requests.get(video_url, stream=True, timeout=300)
            response.raise_for_status()
            
            # Check file size
            content_length = response.headers.get('content-length')
            if content_length:
                size_mb = int(content_length) / (1024 * 1024)
                if size_mb > settings.MAX_VIDEO_SIZE_MB:
                    raise ValueError(
                        f"Video size ({size_mb:.1f}MB) exceeds maximum "
                        f"({settings.MAX_VIDEO_SIZE_MB}MB)"
                    )
            
            # Save video
            with open(video_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            logger.info(f"Video downloaded: {video_path}")
            return str(video_path)
            
        except Exception as e:
            logger.error(f"Failed to download video: {e}")
            raise
    
    def extract_frames(
        self,
        video_path: str,
        target_fps: int = None,
        max_duration: int = None
    ) -> Tuple[list, dict]:
        """
        Extract frames from video
        
        Args:
            video_path: Path to video file
            target_fps: Target FPS for extraction (default: settings.FRAME_EXTRACTION_FPS)
            max_duration: Maximum duration in seconds
            
        Returns:
            Tuple of (frames list, video info dict)
        """
        if target_fps is None:
            target_fps = settings.FRAME_EXTRACTION_FPS
        
        if max_duration is None:
            max_duration = settings.MAX_VIDEO_DURATION_SECONDS
        
        logger.info(f"Extracting frames from: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / original_fps if original_fps > 0 else 0
        
        # Check duration
        if duration > max_duration:
            cap.release()
            raise ValueError(
                f"Video duration ({duration:.1f}s) exceeds maximum "
                f"({max_duration}s)"
            )
        
        # Calculate frame skip
        frame_skip = max(1, int(original_fps / target_fps))
        
        logger.info(
            f"Video info: {width}x{height}, {original_fps} FPS, "
            f"{duration:.1f}s, extracting every {frame_skip} frames"
        )
        
        frames = []
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract every Nth frame
            if frame_count % frame_skip == 0:
                # Preprocess frame
                processed_frame = self._preprocess_frame(frame)
                frames.append({
                    "frame_number": frame_count,
                    "timestamp": frame_count / original_fps,
                    "image": processed_frame,
                })
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        
        video_info = {
            "width": width,
            "height": height,
            "fps": original_fps,
            "duration": duration,
            "total_frames": total_frames,
            "extracted_frames": extracted_count,
        }
        
        logger.info(f"Extracted {extracted_count} frames")
        
        return frames, video_info
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for pose detection
        
        Args:
            frame: Raw frame from video
            
        Returns:
            Preprocessed frame
        """
        # Resize if too large (maintain aspect ratio)
        max_dimension = 1280
        height, width = frame.shape[:2]
        
        if max(height, width) > max_dimension:
            scale = max_dimension / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        
        return frame
    
    def create_thumbnail(
        self,
        video_path: str,
        time_seconds: float = 1.0
    ) -> Optional[np.ndarray]:
        """
        Create thumbnail from video
        
        Args:
            video_path: Path to video file
            time_seconds: Time in seconds to capture thumbnail
            
        Returns:
            Thumbnail image or None
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(fps * time_seconds)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        
        cap.release()
        
        if ret:
            # Resize to thumbnail size
            thumbnail = cv2.resize(frame, (320, 180))
            return thumbnail
        
        return None
    
    def cleanup(self, video_path: str):
        """
        Clean up temporary video file
        
        Args:
            video_path: Path to video file to delete
        """
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
                logger.info(f"Cleaned up: {video_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup {video_path}: {e}")
    
    def get_video_info(self, video_path: str) -> dict:
        """
        Get video information without extracting frames
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video info
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS),
        }
        
        cap.release()
        
        return info
