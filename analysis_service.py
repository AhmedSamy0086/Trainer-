"""
Analysis Service - Main orchestrator for video analysis
"""

import json
import logging
from typing import Dict, List

from config import settings
from core.pose_detector import PoseDetector
from core.angle_calculator import AngleCalculator
from core.error_detector import ErrorDetector
from core.video_processor import VideoProcessor

logger = logging.getLogger(__name__)


class AnalysisService:
    """
    Main service for tennis video analysis
    
    Orchestrates the entire analysis pipeline:
    1. Download video
    2. Extract frames
    3. Detect poses
    4. Calculate angles
    5. Detect errors
    6. Generate scores
    7. Create report
    8. Upload results
    """
    
    def __init__(self, firebase_service):
        """
        Initialize analysis service
        
        Args:
            firebase_service: Firebase service instance
        """
        self.firebase = firebase_service
        self.video_processor = VideoProcessor()
        self.pose_detector = PoseDetector()
        self.angle_calculator = AngleCalculator()
        self.error_detector = ErrorDetector()
        
        logger.info("AnalysisService initialized")
    
    async def process_video_analysis(
        self,
        analysis_id: str,
        video_url: str,
        video_type: str,
        user_id: str
    ) -> Dict:
        """
        Process complete video analysis
        
        Args:
            analysis_id: Analysis document ID
            video_url: URL to video
            video_type: Type of technique (serve, forehand, etc.)
            user_id: User ID
            
        Returns:
            Analysis results dictionary
        """
        video_path = None
        
        try:
            logger.info(f"Starting analysis {analysis_id} for video type: {video_type}")
            
            # Step 1: Download video
            video_path = self.video_processor.download_video(video_url, analysis_id)
            
            # Step 2: Extract frames
            frames, video_info = self.video_processor.extract_frames(video_path)
            
            # Step 3: Detect poses in frames
            frame_poses = []
            for frame_data in frames:
                pose = self.pose_detector.detect_pose(frame_data["image"])
                frame_poses.append({
                    "frame_number": frame_data["frame_number"],
                    "timestamp": frame_data["timestamp"],
                    "pose": pose,
                })
            
            # Step 4: Calculate angles for each frame
            frame_angles = []
            for frame_pose in frame_poses:
                if frame_pose["pose"]:
                    angles = self.angle_calculator.calculate_joint_angles(
                        frame_pose["pose"]
                    )
                    frame_angles.append(angles)
            
            # Step 5: Calculate angle statistics
            angle_stats = self.angle_calculator.calculate_angle_statistics(
                frame_angles
            )
            
            # Step 6: Detect errors
            body_alignment = None
            if frame_poses and frame_poses[0]["pose"]:
                body_alignment = self.angle_calculator.calculate_body_alignment(
                    frame_poses[0]["pose"]
                )
            
            errors = self.error_detector.detect_errors(
                angle_stats,
                video_type,
                body_alignment
            )
            
            # Step 7: Calculate scores
            scores = self.error_detector.calculate_overall_score(
                errors,
                angle_stats
            )
            
            # Step 8: Prepare pose data summary
            pose_data = {
                "framesAnalyzed": len(frames),
                "keyPointsDetected": self._calculate_avg_keypoints(frame_poses),
                "confidenceScore": self._calculate_avg_confidence(frame_poses),
            }
            
            # Step 9: Prepare angle measurements for report
            angle_measurements = self._prepare_angle_measurements(
                angle_stats,
                video_type
            )
            
            # Step 10: Create result
            result = {
                "analysis_id": analysis_id,
                "status": "completed",
                "pose_data": pose_data,
                "angle_measurements": angle_measurements,
                "detected_errors": errors,
                "scores": scores,
                "comparison_result": None,  # TODO: Add reference comparison
            }
            
            # Step 11: Upload results to Firebase
            await self.firebase.send_analysis_results(analysis_id, result)
            
            logger.info(f"Analysis {analysis_id} completed successfully")
            
            return result
            
        except Exception as e:
            logger.error(f"Analysis {analysis_id} failed: {e}")
            
            # Send failure status
            await self.firebase.send_analysis_failure(analysis_id, str(e))
            
            raise
            
        finally:
            # Cleanup
            if video_path:
                self.video_processor.cleanup(video_path)
    
    async def generate_training_plan(
        self,
        plan_id: str,
        player_id: str,
        focus_areas: List[str],
        duration_weeks: int,
        sessions_per_week: int,
        difficulty: str,
        recent_analyses: List[Dict]
    ) -> Dict:
        """
        Generate AI training plan
        
        Args:
            plan_id: Plan document ID
            player_id: Player ID
            focus_areas: List of focus areas
            duration_weeks: Plan duration in weeks
            sessions_per_week: Sessions per week
            difficulty: Difficulty level
            recent_analyses: Recent analysis data
            
        Returns:
            Plan data dictionary
        """
        logger.info(f"Generating training plan {plan_id}")
        
        # Analyze weaknesses from recent analyses
        weak_areas = self._identify_weak_areas(recent_analyses)
        
        # Combine with requested focus areas
        all_focus_areas = list(set(focus_areas + weak_areas))
        
        # Generate sessions
        sessions = self._generate_sessions(
            all_focus_areas,
            duration_weeks,
            sessions_per_week,
            difficulty
        )
        
        # Generate title and description
        title_ar, title_en = self._generate_plan_title(all_focus_areas)
        description_ar, description_en = self._generate_plan_description(
            all_focus_areas,
            weak_areas
        )
        
        return {
            "plan_id": plan_id,
            "sessions": sessions,
            "title_ar": title_ar,
            "title_en": title_en,
            "description_ar": description_ar,
            "description_en": description_en,
        }
    
    def _calculate_avg_keypoints(self, frame_poses: List[Dict]) -> float:
        """Calculate average keypoints detected per frame"""
        total_keypoints = 0
        frames_with_pose = 0
        
        for frame in frame_poses:
            if frame["pose"] and "landmarks" in frame["pose"]:
                total_keypoints += len(frame["pose"]["landmarks"])
                frames_with_pose += 1
        
        if frames_with_pose == 0:
            return 0
        
        return round(total_keypoints / frames_with_pose, 1)
    
    def _calculate_avg_confidence(self, frame_poses: List[Dict]) -> float:
        """Calculate average detection confidence"""
        total_confidence = 0
        frames_with_pose = 0
        
        for frame in frame_poses:
            if frame["pose"] and "landmarks" in frame["pose"]:
                confidences = [
                    lm.get("visibility", 0) 
                    for lm in frame["pose"]["landmarks"]
                ]
                if confidences:
                    total_confidence += sum(confidences) / len(confidences)
                    frames_with_pose += 1
        
        if frames_with_pose == 0:
            return 0
        
        return round(total_confidence / frames_with_pose, 2)
    
    def _prepare_angle_measurements(
        self,
        angle_stats: Dict[str, Dict],
        video_type: str
    ) -> List[Dict]:
        """Prepare angle measurements for report"""
        ideal_angles = settings.IDEAL_ANGLES.get(video_type, settings.IDEAL_ANGLES["serve"])
        
        measurements = []
        for joint, stats in angle_stats.items():
            if joint in ideal_angles:
                ideal = ideal_angles[joint]
                measurements.append({
                    "joint": joint,
                    "minAngle": round(stats["min_angle"], 1),
                    "maxAngle": round(stats["max_angle"], 1),
                    "avgAngle": round(stats["avg_angle"], 1),
                    "idealRange": [ideal["min"], ideal["max"]],
                    "deviation": round(
                        stats["avg_angle"] - ideal.get("ideal", (ideal["min"] + ideal["max"]) / 2),
                        1
                    ),
                })
        
        return measurements
    
    def _identify_weak_areas(self, recent_analyses: List[Dict]) -> List[str]:
        """Identify weak areas from recent analyses"""
        weak_areas = []
        
        if not recent_analyses:
            return weak_areas
        
        # Check scores
        for analysis in recent_analyses:
            scores = analysis.get("scores", {})
            
            if scores.get("form", 100) < 70:
                weak_areas.append("form")
            if scores.get("timing", 100) < 70:
                weak_areas.append("timing")
            if scores.get("balance", 100) < 70:
                weak_areas.append("balance")
            if scores.get("power", 100) < 70:
                weak_areas.append("power")
            
            # Check for common errors
            errors = analysis.get("detected_errors", [])
            for error in errors:
                error_code = error.get("errorCode", "")
                if "SHOULDER" in error_code:
                    weak_areas.append("shoulder_rotation")
                if "ELBOW" in error_code:
                    weak_areas.append("arm_position")
                if "HIP" in error_code:
                    weak_areas.append("footwork")
                if "KNEE" in error_code:
                    weak_areas.append("balance")
        
        return list(set(weak_areas))
    
    def _generate_sessions(
        self,
        focus_areas: List[str],
        duration_weeks: int,
        sessions_per_week: int,
        difficulty: str
    ) -> List[Dict]:
        """Generate training sessions"""
        sessions = []
        session_counter = 1
        
        # Exercise library
        exercises = self._get_exercises_for_areas(focus_areas, difficulty)
        
        for week in range(1, duration_weeks + 1):
            for session_num in range(1, sessions_per_week + 1):
                # Select exercises for this session
                session_exercises = self._select_exercises(
                    exercises, session_counter, 4
                )
                
                sessions.append({
                    "sessionId": f"session_{week}_{session_num}",
                    "weekNumber": week,
                    "sessionNumber": session_num,
                    "titleAr": f"الجلسة {session_counter} - الأسبوع {week}",
                    "titleEn": f"Session {session_counter} - Week {week}",
                    "descriptionAr": f"جلسة تركز على {', '.join(focus_areas[:2])}",
                    "descriptionEn": f"Session focusing on {', '.join(focus_areas[:2])}",
                    "durationMinutes": 45 + (10 if difficulty == "advanced" else 0),
                    "exercises": session_exercises,
                    "isCompleted": False,
                })
                
                session_counter += 1
        
        return sessions
    
    def _get_exercises_for_areas(
        self, 
        focus_areas: List[str], 
        difficulty: str
    ) -> List[Dict]:
        """Get exercises for focus areas"""
        exercise_library = {
            "serve": [
                {"nameAr": "تمرين الإرسال الأساسي", "nameEn": "Basic Serve Drill", "sets": 3, "reps": 10},
                {"nameAr": "إرسال مع التركيز على الوثب", "nameEn": "Serve with Toss Focus", "sets": 3, "reps": 15},
                {"nameAr": "إرسال للأهداف", "nameEn": "Target Serve Practice", "sets": 4, "reps": 12},
            ],
            "forehand": [
                {"nameAr": "ضربات أمامية متتالية", "nameEn": "Forehand Rally", "sets": 3, "reps": 20},
                {"nameAr": "ضربة أمامية عميقة", "nameEn": "Deep Forehand Drill", "sets": 3, "reps": 15},
            ],
            "backhand": [
                {"nameAr": "ضربات خلفية متتالية", "nameEn": "Backhand Rally", "sets": 3, "reps": 20},
                {"nameAr": "ضربة خلفية عميقة", "nameEn": "Deep Backhand Drill", "sets": 3, "reps": 15},
            ],
            "footwork": [
                {"nameAr": "تمرين الحركة الجانبية", "nameEn": "Lateral Movement", "sets": 3, "reps": 10},
                {"nameAr": "تمرين الركض إلى الشبكة", "nameEn": "Approach Drill", "sets": 3, "reps": 8},
            ],
            "balance": [
                {"nameAr": "تمرين التوازن على قدم واحدة", "nameEn": "Single Leg Balance", "sets": 3, "reps": 30},
            ],
        }
        
        exercises = []
        for area in focus_areas:
            area_exercises = exercise_library.get(area, exercise_library["footwork"])
            
            # Adjust for difficulty
            multiplier = 1.5 if difficulty == "advanced" else 1.2 if difficulty == "intermediate" else 1
            
            for ex in area_exercises:
                exercises.append({
                    **ex,
                    "sets": int(ex["sets"] * multiplier),
                    "reps": int(ex["reps"] * multiplier),
                    "restSeconds": 30 if difficulty == "advanced" else 45,
                    "videoUrl": None,
                    "isCompleted": False,
                })
        
        return exercises
    
    def _select_exercises(
        self,
        exercises: List[Dict],
        session_number: int,
        count: int
    ) -> List[Dict]:
        """Select exercises for a session"""
        selected = []
        start_idx = ((session_number - 1) * 2) % len(exercises)
        
        for i in range(count):
            idx = (start_idx + i) % len(exercises)
            selected.append({
                "exerciseId": f"ex_{session_number}_{i}",
                **exercises[idx],
            })
        
        return selected
    
    def _generate_plan_title(self, focus_areas: List[str]) -> tuple:
        """Generate plan title in Arabic and English"""
        primary_focus = focus_areas[0] if focus_areas else "general"
        
        titles = {
            "serve": (
                "خطة تطوير الإرسال",
                "Serve Improvement Plan"
            ),
            "forehand": (
                "خطة تطوير الضربة الأمامية",
                "Forehand Improvement Plan"
            ),
            "backhand": (
                "خطة تطوير الضربة الخلفية",
                "Backhand Improvement Plan"
            ),
            "footwork": (
                "خطة تطوير الحركة",
                "Footwork Improvement Plan"
            ),
            "balance": (
                "خطة تطوير التوازن",
                "Balance Improvement Plan"
            ),
        }
        
        return titles.get(primary_focus, (
            "خطة تدريبية مخصصة",
            "Personalized Training Plan"
        ))
    
    def _generate_plan_description(
        self,
        focus_areas: List[str],
        weak_areas: List[str]
    ) -> tuple:
        """Generate plan description in Arabic and English"""
        
        focus_str_ar = "، ".join(focus_areas[:3])
        focus_str_en = ", ".join(focus_areas[:3])
        
        description_ar = (
            f"خطة تدريبية مصممة خصيصاً لتحسين: {focus_str_ar}. "
            f"تركز على نقاط الضعف المكتشفة في تحليلاتك السابقة."
        )
        
        description_en = (
            f"A training plan designed specifically to improve: {focus_str_en}. "
            f"Focuses on weaknesses identified in your previous analyses."
        )
        
        return description_ar, description_en
