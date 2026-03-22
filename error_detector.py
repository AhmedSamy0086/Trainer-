"""
Error Detection Module
Detects tennis technique errors based on pose analysis
"""

import logging
from typing import Dict, List

from config import settings

logger = logging.getLogger(__name__)


class ErrorDetector:
    """
    Detects errors in tennis technique
    
    Analyzes angles and body positions to identify:
    - Critical errors (major technique flaws)
    - Warnings (areas for improvement)
    - Info (minor suggestions)
    """
    
    def __init__(self):
        """Initialize error detector"""
        self.ideal_angles = settings.IDEAL_ANGLES
        self.thresholds = settings.ERROR_THRESHOLDS
        logger.info("ErrorDetector initialized")
    
    def detect_errors(
        self,
        angle_statistics: Dict[str, Dict],
        video_type: str,
        body_alignment: Dict = None
    ) -> List[Dict]:
        """
        Detect technique errors from angle statistics
        
        Args:
            angle_statistics: Statistics for each joint angle
            video_type: Type of tennis technique (serve, forehand, etc.)
            body_alignment: Body alignment metrics
            
        Returns:
            List of detected errors with details
        """
        errors = []
        
        # Get ideal angles for this technique
        ideal_angles = self.ideal_angles.get(video_type, self.ideal_angles["serve"])
        
        # Check each joint angle
        for joint_name, stats in angle_statistics.items():
            if joint_name not in ideal_angles:
                continue
            
            ideal = ideal_angles[joint_name]
            avg_angle = stats["avg_angle"]
            
            # Compare to ideal
            comparison = self._compare_angle(avg_angle, ideal, joint_name)
            
            if comparison["severity"] != "good":
                error = self._create_error(
                    joint_name=joint_name,
                    measured=avg_angle,
                    ideal=ideal,
                    comparison=comparison,
                    video_type=video_type
                )
                errors.append(error)
        
        # Check body alignment
        if body_alignment:
            alignment_errors = self._check_alignment(body_alignment, video_type)
            errors.extend(alignment_errors)
        
        # Sort by severity
        severity_order = {"critical": 0, "warning": 1, "info": 2}
        errors.sort(key=lambda e: severity_order.get(e["errorType"], 3))
        
        return errors
    
    def _compare_angle(
        self,
        measured: float,
        ideal: Dict,
        joint_name: str
    ) -> Dict:
        """Compare measured angle to ideal range"""
        ideal_value = ideal.get("ideal", (ideal["min"] + ideal["max"]) / 2)
        deviation = measured - ideal_value
        abs_deviation = abs(deviation)
        
        # Determine severity
        if ideal["min"] <= measured <= ideal["max"]:
            severity = "good"
        elif abs_deviation <= self.thresholds["info"]:
            severity = "info"
        elif abs_deviation <= self.thresholds["warning"]:
            severity = "warning"
        else:
            severity = "critical"
        
        return {
            "measured": measured,
            "ideal": ideal_value,
            "deviation": deviation,
            "abs_deviation": abs_deviation,
            "severity": severity,
        }
    
    def _create_error(
        self,
        joint_name: str,
        measured: float,
        ideal: Dict,
        comparison: Dict,
        video_type: str
    ) -> Dict:
        """Create error dictionary with bilingual messages"""
        
        # Generate error code
        error_code = f"ERR_{joint_name.upper()}"
        
        # Determine error type
        error_type = comparison["severity"]
        
        # Generate messages
        title_ar, title_en = self._get_error_title(joint_name, video_type)
        description_ar, description_en = self._get_error_description(
            joint_name, comparison, video_type
        )
        suggestion_ar, suggestion_en = self._get_suggestion(joint_name, video_type)
        
        return {
            "errorCode": error_code,
            "errorType": error_type,
            "titleAr": title_ar,
            "titleEn": title_en,
            "descriptionAr": description_ar,
            "descriptionEn": description_en,
            "measuredAngle": round(measured, 1),
            "idealAngle": round(ideal.get("ideal", (ideal["min"] + ideal["max"]) / 2), 1),
            "deviation": round(comparison["deviation"], 1),
            "suggestionAr": suggestion_ar,
            "suggestionEn": suggestion_en,
        }
    
    def _get_error_title(self, joint_name: str, video_type: str) -> tuple:
        """Get error title in Arabic and English"""
        
        titles = {
            "right_shoulder": (
                "مشكلة في دوران الكتف الأيمن",
                "Right Shoulder Rotation Issue"
            ),
            "left_shoulder": (
                "مشكلة في دوران الكتف الأيسر",
                "Left Shoulder Rotation Issue"
            ),
            "right_elbow": (
                "مشكلة في زاوية المرفق الأيمن",
                "Right Elbow Angle Issue"
            ),
            "left_elbow": (
                "مشكلة في زاوية المرفق الأيسر",
                "Left Elbow Angle Issue"
            ),
            "right_hip": (
                "مشكلة في دوران الورك الأيمن",
                "Right Hip Rotation Issue"
            ),
            "left_hip": (
                "مشكلة في دوران الورك الأيسر",
                "Left Hip Rotation Issue"
            ),
            "right_knee": (
                "مشكلة في ثني الركبة اليمنى",
                "Right Knee Flexion Issue"
            ),
            "left_knee": (
                "مشكلة في ثني الركبة اليسرى",
                "Left Knee Flexion Issue"
            ),
            "spine": (
                "مشكلة في وضعية العمود الفقري",
                "Spine Posture Issue"
            ),
            "right_wrist": (
                "مشكلة في معصم اليد اليمنى",
                "Right Wrist Position Issue"
            ),
            "left_wrist": (
                "مشكلة في معصم اليد اليسرى",
                "Left Wrist Position Issue"
            ),
        }
        
        return titles.get(joint_name, (
            f"مشكلة في {joint_name}",
            f"{joint_name.replace('_', ' ').title()} Issue"
        ))
    
    def _get_error_description(
        self, 
        joint_name: str, 
        comparison: Dict, 
        video_type: str
    ) -> tuple:
        """Get error description in Arabic and English"""
        
        measured = round(comparison["measured"], 1)
        ideal = round(comparison["ideal"], 1)
        deviation = round(comparison["deviation"], 1)
        
        direction_ar = "أكبر" if deviation > 0 else "أصغر"
        direction_en = "larger" if deviation > 0 else "smaller"
        
        description_ar = (
            f"زاوية {joint_name.replace('_', ' ')} "
            f"({measured}°) {direction_ar} من المثالي ({ideal}°). "
            f"الانحراف: {abs(deviation)}°"
        )
        
        description_en = (
            f"Your {joint_name.replace('_', ' ')} angle "
            f"({measured}°) is {direction_en} than ideal ({ideal}°). "
            f"Deviation: {abs(deviation)}°"
        )
        
        return description_ar, description_en
    
    def _get_suggestion(self, joint_name: str, video_type: str) -> tuple:
        """Get improvement suggestion in Arabic and English"""
        
        suggestions = {
            "right_shoulder": (
                "حاول زيادة دوران كتفك الأيمن أثناء الضربة. تدرب على تمارين تمدد الكتف.",
                "Try to increase your right shoulder rotation during the stroke. Practice shoulder stretching exercises."
            ),
            "left_shoulder": (
                "حافظ على استقرار كتفك الأيسر. تجنب رفعه أثناء الضربة.",
                "Keep your left shoulder stable. Avoid lifting it during the stroke."
            ),
            "right_elbow": (
                "حافظ على زاوية مرفقك الأيمن عند 150 درجة تقريباً. لا تقم بفرد الذراع بالكامل.",
                "Keep your right elbow angle around 150 degrees. Don't fully extend your arm."
            ),
            "left_elbow": (
                "حافظ على ثبات المرفق الأيسر. استخدمه لتوازن الجسم.",
                "Keep your left elbow stable. Use it for body balance."
            ),
            "right_hip": (
                "استخدم دوران الورك الأيمن لتوليد المزيد من القوة. تدرب على تمارين الورك.",
                "Use your right hip rotation to generate more power. Practice hip rotation exercises."
            ),
            "left_hip": (
                "حافظ على استقرار الورك الأيسر كمحور للدوران.",
                "Keep your left hip stable as a pivot point for rotation."
            ),
            "right_knee": (
                "ثني الركبة اليمنى بشكل أكبر للحصول على توازن أفضل وقوة أكبر.",
                "Bend your right knee more for better balance and power."
            ),
            "left_knee": (
                "حافظ على ثبات الركبة اليسرى. استخدمها كقاعدة ثابتة.",
                "Keep your left knee stable. Use it as a solid base."
            ),
            "spine": (
                "حافظ على استقامة ظهرك. تجنب الانحناء الأمامي أو الخلفي الزائد.",
                "Keep your back straight. Avoid excessive forward or backward bending."
            ),
            "right_wrist": (
                "حافظ على ثبات معصم اليد اليمنى عند الضربة. تجنب الانحناء الزائد.",
                "Keep your right wrist firm at impact. Avoid excessive bending."
            ),
            "left_wrist": (
                "استخدم معصم اليد اليسرى للتحكم في اتجاه المضرب.",
                "Use your left wrist to control the racket direction."
            ),
        }
        
        return suggestions.get(joint_name, (
            "ركز على تحسين وضعية هذا المفصل.",
            "Focus on improving this joint's position."
        ))
    
    def _check_alignment(
        self,
        body_alignment: Dict,
        video_type: str
    ) -> List[Dict]:
        """Check body alignment for errors"""
        errors = []
        
        if body_alignment.get("shoulder_level") is False:
            errors.append({
                "errorCode": "ERR_SHOULDER_LEVEL",
                "errorType": "warning",
                "titleAr": "عدم استواء الكتفين",
                "titleEn": "Uneven Shoulders",
                "descriptionAr": "كتفاك غير مستويين. حاول الحفاظ على استواء الكتفين.",
                "descriptionEn": "Your shoulders are not level. Try to keep them even.",
                "suggestionAr": "تدرب على الوقوف بشكل مستقيم مع استواء الكتفين.",
                "suggestionEn": "Practice standing straight with even shoulders.",
            })
        
        if body_alignment.get("hip_level") is False:
            errors.append({
                "errorCode": "ERR_HIP_LEVEL",
                "errorType": "warning",
                "titleAr": "عدم استواء الوركين",
                "titleEn": "Uneven Hips",
                "descriptionAr": "وركاك غير مستويين. هذا يؤثر على التوازن.",
                "descriptionEn": "Your hips are not level. This affects your balance.",
                "suggestionAr": "ركز على توزيع وزنك بالتساوي على كلا القدمين.",
                "suggestionEn": "Focus on distributing your weight evenly on both feet.",
            })
        
        if body_alignment.get("spine_vertical") is False:
            errors.append({
                "errorCode": "ERR_SPINE_POSTURE",
                "errorType": "warning",
                "titleAr": "وضعية العمود الفقري",
                "titleEn": "Spine Posture",
                "descriptionAr": "عمودك الفقري غير مستقيم. حاول الحفاظ على استقامة الظهر.",
                "descriptionEn": "Your spine is not vertical. Try to keep your back straight.",
                "suggestionAr": "تدرب على الوقوف بظهر مستقيم. شد عضلات البطن للحفاظ على الوضعية.",
                "suggestionEn": "Practice standing with a straight back. Engage your core muscles.",
            })
        
        return errors
    
    def calculate_overall_score(
        self,
        errors: List[Dict],
        angle_statistics: Dict[str, Dict]
    ) -> Dict[str, float]:
        """
        Calculate overall technique scores
        
        Args:
            errors: List of detected errors
            angle_statistics: Angle statistics
            
        Returns:
            Dictionary with form, timing, balance, power scores
        """
        # Count errors by severity
        critical_count = sum(1 for e in errors if e["errorType"] == "critical")
        warning_count = sum(1 for e in errors if e["errorType"] == "warning")
        info_count = sum(1 for e in errors if e["errorType"] == "info")
        
        # Base score
        base_score = 100
        base_score -= critical_count * 10
        base_score -= warning_count * 5
        base_score -= info_count * 2
        
        # Ensure minimum score
        base_score = max(base_score, 0)
        
        # Calculate individual component scores
        form_score = self._calculate_form_score(errors, angle_statistics)
        timing_score = self._calculate_timing_score(angle_statistics)
        balance_score = self._calculate_balance_score(errors)
        power_score = self._calculate_power_score(errors, angle_statistics)
        
        # Calculate weighted overall score
        weights = settings.SCORE_WEIGHTS
        overall = (
            form_score * weights["form"] +
            timing_score * weights["timing"] +
            balance_score * weights["balance"] +
            power_score * weights["power"]
        )
        
        return {
            "overall": round(overall),
            "form": round(form_score),
            "timing": round(timing_score),
            "balance": round(balance_score),
            "power": round(power_score),
        }
    
    def _calculate_form_score(
        self,
        errors: List[Dict],
        angle_statistics: Dict
    ) -> float:
        """Calculate form score based on joint angles"""
        score = 100
        
        # Deduct for form-related errors
        form_joints = ["shoulder", "elbow", "wrist"]
        for error in errors:
            if any(joint in error["errorCode"].lower() for joint in form_joints):
                if error["errorType"] == "critical":
                    score -= 15
                elif error["errorType"] == "warning":
                    score -= 8
                else:
                    score -= 3
        
        return max(score, 0)
    
    def _calculate_timing_score(self, angle_statistics: Dict) -> float:
        """Calculate timing score based on angle consistency"""
        if not angle_statistics:
            return 70
        
        # Check consistency (lower std deviation = better timing)
        consistencies = []
        for stats in angle_statistics.values():
            if "std_deviation" in stats:
                # Normalize std deviation (lower is better)
                consistency = max(0, 100 - stats["std_deviation"] * 2)
                consistencies.append(consistency)
        
        if consistencies:
            return sum(consistencies) / len(consistencies)
        
        return 70
    
    def _calculate_balance_score(self, errors: List[Dict]) -> float:
        """Calculate balance score based on posture errors"""
        score = 100
        
        # Deduct for balance-related errors
        balance_errors = ["HIP", "KNEE", "SPINE"]
        for error in errors:
            if any(be in error["errorCode"] for be in balance_errors):
                if error["errorType"] == "critical":
                    score -= 12
                elif error["errorType"] == "warning":
                    score -= 6
                else:
                    score -= 2
        
        return max(score, 0)
    
    def _calculate_power_score(
        self,
        errors: List[Dict],
        angle_statistics: Dict
    ) -> float:
        """Calculate power score based on hip and shoulder rotation"""
        score = 100
        
        # Deduct for power-related errors
        power_joints = ["HIP", "SHOULDER"]
        for error in errors:
            if any(joint in error["errorCode"] for joint in power_joints):
                if error["errorType"] == "critical":
                    score -= 15
                elif error["errorType"] == "warning":
                    score -= 8
                else:
                    score -= 3
        
        return max(score, 0)
