"""
Pose Detection using MediaPipe
Detects 33 body landmarks from video frames
"""

import logging
from typing import List, Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import settings

logger = logging.getLogger(__name__)


class PoseDetector:
    """
    MediaPipe Pose Detector wrapper
    
    Detects 33 body landmarks:
    - 0: Nose
    - 1-2: Eyes
    - 3-4: Ears
    - 5-6: Shoulders
    - 7-8: Elbows
    - 9-10: Wrists
    - 11-12: Hips
    - 13-14: Knees
    - 15-16: Ankles
    - 17-22: Feet
    - 23-32: Hand and finger landmarks
    """
    
    def __init__(self):
        """Initialize MediaPipe Pose"""
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=settings.MEDIAPIPE_MODEL_COMPLEXITY,
            smooth_landmarks=True,
            min_detection_confidence=settings.MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=settings.MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
        )
        
        logger.info("PoseDetector initialized")
    
    def detect_pose(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Detect pose in a single frame
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            Dictionary with landmarks or None if no pose detected
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = self.pose.process(rgb_frame)
        
        if not results.pose_landmarks:
            return None
        
        # Extract landmarks
        landmarks = []
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            landmarks.append({
                "id": idx,
                "x": landmark.x,
                "y": landmark.y,
                "z": landmark.z,
                "visibility": landmark.visibility,
            })
        
        return {
            "landmarks": landmarks,
            "world_landmarks": self._extract_world_landmarks(
                results.pose_world_landmarks
            ) if results.pose_world_landmarks else None,
        }
    
    def detect_poses_in_video(
        self, 
        video_path: str,
        sample_rate: int = None
    ) -> List[Dict]:
        """
        Detect poses in all frames of a video
        
        Args:
            video_path: Path to video file
            sample_rate: Process every Nth frame (default: settings.FRAME_EXTRACTION_FPS)
            
        Returns:
            List of pose data for each processed frame
        """
        if sample_rate is None:
            sample_rate = settings.FRAME_EXTRACTION_FPS
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Processing video: {total_frames} frames at {fps} FPS")
        
        frame_poses = []
        frame_count = 0
        processed_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every Nth frame
            if frame_count % sample_rate == 0:
                pose_data = self.detect_pose(frame)
                
                frame_poses.append({
                    "frame_number": frame_count,
                    "timestamp": frame_count / fps,
                    "pose": pose_data,
                })
                
                if pose_data:
                    processed_count += 1
            
            frame_count += 1
        
        cap.release()
        
        logger.info(
            f"Processed {frame_count} frames, "
            f"detected poses in {processed_count} frames"
        )
        
        return frame_poses
    
    def draw_pose_on_frame(
        self, 
        frame: np.ndarray, 
        pose_data: Dict,
        draw_connections: bool = True
    ) -> np.ndarray:
        """
        Draw pose landmarks on frame
        
        Args:
            frame: BGR image
            pose_data: Pose detection results
            draw_connections: Whether to draw skeleton connections
            
        Returns:
            Frame with pose drawn
        """
        if not pose_data or "landmarks" not in pose_data:
            return frame
        
        annotated_frame = frame.copy()
        
        # Create landmark list for drawing
        landmarks = self.mp_pose.PoseLandmark
        
        # Draw landmarks
        for landmark in pose_data["landmarks"]:
            x = int(landmark["x"] * frame.shape[1])
            y = int(landmark["y"] * frame.shape[0])
            
            cv2.circle(
                annotated_frame,
                (x, y),
                3,
                (0, 255, 0) if landmark["visibility"] > 0.5 else (0, 0, 255),
                -1
            )
        
        return annotated_frame
    
    def get_landmark_coordinates(
        self, 
        pose_data: Dict, 
        landmark_name: str
    ) -> Optional[Tuple[float, float, float]]:
        """
        Get coordinates of a specific landmark
        
        Args:
            pose_data: Pose detection results
            landmark_name: Name of landmark (e.g., "RIGHT_SHOULDER")
            
        Returns:
            (x, y, visibility) tuple or None
        """
        if not pose_data or "landmarks" not in pose_data:
            return None
        
        landmark_map = {
            "NOSE": 0,
            "LEFT_EYE": 2,
            "RIGHT_EYE": 5,
            "LEFT_EAR": 7,
            "RIGHT_EAR": 8,
            "MOUTH_LEFT": 9,
            "MOUTH_RIGHT": 10,
            "LEFT_SHOULDER": 11,
            "RIGHT_SHOULDER": 12,
            "LEFT_ELBOW": 13,
            "RIGHT_ELBOW": 14,
            "LEFT_WRIST": 15,
            "RIGHT_WRIST": 16,
            "LEFT_PINKY": 17,
            "RIGHT_PINKY": 18,
            "LEFT_INDEX": 19,
            "RIGHT_INDEX": 20,
            "LEFT_THUMB": 21,
            "RIGHT_THUMB": 22,
            "LEFT_HIP": 23,
            "RIGHT_HIP": 24,
            "LEFT_KNEE": 25,
            "RIGHT_KNEE": 26,
            "LEFT_ANKLE": 27,
            "RIGHT_ANKLE": 28,
            "LEFT_HEEL": 29,
            "RIGHT_HEEL": 30,
            "LEFT_FOOT_INDEX": 31,
            "RIGHT_FOOT_INDEX": 32,
        }
        
        landmark_id = landmark_map.get(landmark_name.upper())
        if landmark_id is None:
            return None
        
        landmark = pose_data["landmarks"][landmark_id]
        return (landmark["x"], landmark["y"], landmark["visibility"])
    
    def _extract_world_landmarks(self, world_landmarks) -> List[Dict]:
        """Extract 3D world landmarks"""
        landmarks = []
        for idx, landmark in enumerate(world_landmarks.landmark):
            landmarks.append({
                "id": idx,
                "x": landmark.x,
                "y": landmark.y,
                "z": landmark.z,
                "visibility": landmark.visibility,
            })
        return landmarks
    
    def release(self):
        """Release resources"""
        self.pose.close()
        logger.info("PoseDetector resources released")
