"""
Angle Calculator Module
Calculates joint angles from pose landmarks
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class AngleCalculator:
    """
    Calculates angles between body joints
    
    Key angles for tennis technique analysis:
    - Shoulder angles (rotation, abduction)
    - Elbow angles (flexion/extension)
    - Hip angles (rotation, flexion)
    - Knee angles (flexion/extension)
    - Spine angle (posture)
    - Wrist angles (for racket control)
    """
    
    # Joint angle definitions (3 points forming the angle)
    JOINT_ANGLES = {
        # Right side angles
        "right_shoulder": ("RIGHT_ELBOW", "RIGHT_SHOULDER", "RIGHT_HIP"),
        "right_elbow": ("RIGHT_WRIST", "RIGHT_ELBOW", "RIGHT_SHOULDER"),
        "right_hip": ("RIGHT_KNEE", "RIGHT_HIP", "RIGHT_SHOULDER"),
        "right_knee": ("RIGHT_ANKLE", "RIGHT_KNEE", "RIGHT_HIP"),
        
        # Left side angles
        "left_shoulder": ("LEFT_ELBOW", "LEFT_SHOULDER", "LEFT_HIP"),
        "left_elbow": ("LEFT_WRIST", "LEFT_ELBOW", "LEFT_SHOULDER"),
        "left_hip": ("LEFT_KNEE", "LEFT_HIP", "LEFT_SHOULDER"),
        "left_knee": ("LEFT_ANKLE", "LEFT_KNEE", "LEFT_HIP"),
        
        # Spine angle
        "spine": ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"),
        
        # Racket arm angles (when wrist is extended)
        "right_wrist": ("RIGHT_INDEX", "RIGHT_WRIST", "RIGHT_ELBOW"),
        "left_wrist": ("LEFT_INDEX", "LEFT_WRIST", "LEFT_ELBOW"),
    }
    
    def __init__(self):
        """Initialize angle calculator"""
        logger.info("AngleCalculator initialized")
    
    def calculate_angle(
        self,
        point1: Tuple[float, float],
        vertex: Tuple[float, float],
        point2: Tuple[float, float]
    ) -> float:
        """
        Calculate angle between three points
        
        Args:
            point1: First point (x, y)
            vertex: Vertex point (x, y)
            point2: Second point (x, y)
            
        Returns:
            Angle in degrees (0-180)
        """
        # Convert to numpy arrays
        a = np.array(point1)
        b = np.array(vertex)
        c = np.array(point2)
        
        # Calculate vectors
        ba = a - b
        bc = c - b
        
        # Calculate angle using dot product
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        
        # Clamp to valid range
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        
        # Convert to degrees
        angle = np.degrees(np.arccos(cosine_angle))
        
        return float(angle)
    
    def calculate_joint_angles(
        self,
        pose_data: Dict,
        joints: List[str] = None
    ) -> Dict[str, float]:
        """
        Calculate all joint angles from pose data
        
        Args:
            pose_data: Pose detection results with landmarks
            joints: List of joints to calculate (default: all)
            
        Returns:
            Dictionary of joint names and their angles
        """
        if not pose_data or "landmarks" not in pose_data:
            return {}
        
        angles = {}
        joints_to_calculate = joints or list(self.JOINT_ANGLES.keys())
        
        landmarks = {lm["id"]: lm for lm in pose_data["landmarks"]}
        
        for joint_name in joints_to_calculate:
            if joint_name not in self.JOINT_ANGLES:
                continue
            
            point_names = self.JOINT_ANGLES[joint_name]
            
            # Get landmark IDs for the points
            landmark_ids = self._get_landmark_ids(point_names)
            
            # Check if all landmarks are available and visible
            if not all(id in landmarks for id in landmark_ids):
                continue
            
            # Check visibility
            if any(landmarks[id]["visibility"] < 0.5 for id in landmark_ids):
                continue
            
            # Get coordinates
            p1 = (landmarks[landmark_ids[0]]["x"], landmarks[landmark_ids[0]]["y"])
            vertex = (landmarks[landmark_ids[1]]["x"], landmarks[landmark_ids[1]]["y"])
            p2 = (landmarks[landmark_ids[2]]["x"], landmarks[landmark_ids[2]]["y"])
            
            # Calculate angle
            angle = self.calculate_angle(p1, vertex, p2)
            angles[joint_name] = angle
        
        return angles
    
    def calculate_angle_statistics(
        self,
        frame_angles: List[Dict[str, float]]
    ) -> Dict[str, Dict]:
        """
        Calculate statistics for angles across frames
        
        Args:
            frame_angles: List of angle dictionaries for each frame
            
        Returns:
            Dictionary with min, max, avg for each joint
        """
        if not frame_angles:
            return {}
        
        # Collect all angles for each joint
        joint_angles = {}
        for frame in frame_angles:
            for joint, angle in frame.items():
                if joint not in joint_angles:
                    joint_angles[joint] = []
                joint_angles[joint].append(angle)
        
        # Calculate statistics
        statistics = {}
        for joint, angles in joint_angles.items():
            if not angles:
                continue
            
            statistics[joint] = {
                "min_angle": min(angles),
                "max_angle": max(angles),
                "avg_angle": sum(angles) / len(angles),
                "std_deviation": np.std(angles),
                "sample_count": len(angles),
            }
        
        return statistics
    
    def compare_to_ideal(
        self,
        measured_angle: float,
        ideal_range: Dict[str, float],
        video_type: str = "serve"
    ) -> Dict:
        """
        Compare measured angle to ideal range
        
        Args:
            measured_angle: The measured angle
            ideal_range: Dictionary with 'min', 'max', 'ideal' values
            video_type: Type of tennis technique
            
        Returns:
            Dictionary with deviation and status
        """
        ideal = ideal_range.get("ideal", (ideal_range["min"] + ideal_range["max"]) / 2)
        
        deviation = measured_angle - ideal
        
        # Determine status
        if ideal_range["min"] <= measured_angle <= ideal_range["max"]:
            status = "good"
            severity = "info"
        elif abs(deviation) <= 10:
            status = "acceptable"
            severity = "info"
        elif abs(deviation) <= 15:
            status = "needs_improvement"
            severity = "warning"
        else:
            status = "critical"
            severity = "critical"
        
        return {
            "measured": measured_angle,
            "ideal": ideal,
            "min_acceptable": ideal_range["min"],
            "max_acceptable": ideal_range["max"],
            "deviation": deviation,
            "status": status,
            "severity": severity,
        }
    
    def _get_landmark_ids(self, point_names: Tuple[str, ...]) -> Tuple[int, ...]:
        """Convert landmark names to IDs"""
        landmark_map = {
            "NOSE": 0,
            "LEFT_EYE": 2,
            "RIGHT_EYE": 5,
            "LEFT_EAR": 7,
            "RIGHT_EAR": 8,
            "LEFT_SHOULDER": 11,
            "RIGHT_SHOULDER": 12,
            "LEFT_ELBOW": 13,
            "RIGHT_ELBOW": 14,
            "LEFT_WRIST": 15,
            "RIGHT_WRIST": 16,
            "LEFT_INDEX": 19,
            "RIGHT_INDEX": 20,
            "LEFT_HIP": 23,
            "RIGHT_HIP": 24,
            "LEFT_KNEE": 25,
            "RIGHT_KNEE": 26,
            "LEFT_ANKLE": 27,
            "RIGHT_ANKLE": 28,
        }
        
        return tuple(landmark_map[name] for name in point_names)
    
    def calculate_body_alignment(self, pose_data: Dict) -> Dict:
        """
        Calculate overall body alignment metrics
        
        Args:
            pose_data: Pose detection results
            
        Returns:
            Dictionary with alignment metrics
        """
        if not pose_data or "landmarks" not in pose_data:
            return {}
        
        landmarks = {lm["id"]: lm for lm in pose_data["landmarks"]}
        
        alignment = {}
        
        # Shoulder alignment (horizontal)
        if 11 in landmarks and 12 in landmarks:
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            shoulder_slope = abs(left_shoulder["y"] - right_shoulder["y"])
            alignment["shoulder_level"] = shoulder_slope < 0.05  # 5% of image height
        
        # Hip alignment (horizontal)
        if 23 in landmarks and 24 in landmarks:
            left_hip = landmarks[23]
            right_hip = landmarks[24]
            hip_slope = abs(left_hip["y"] - right_hip["y"])
            alignment["hip_level"] = hip_slope < 0.05
        
        # Spine verticality
        if 11 in landmarks and 23 in landmarks:
            shoulder = landmarks[11]
            hip = landmarks[23]
            spine_angle = np.degrees(np.arctan2(
                abs(shoulder["x"] - hip["x"]),
                abs(shoulder["y"] - hip["y"])
            ))
            alignment["spine_vertical"] = spine_angle < 15
        
        return alignment
