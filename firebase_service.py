"""
Firebase Service for AI Microservice
Handles communication with Firebase (Firestore, Storage)
"""

import logging
from typing import Dict, Optional

import firebase_admin
from firebase_admin import credentials, firestore, storage
import requests

from config import settings

logger = logging.getLogger(__name__)


class FirebaseService:
    """
    Firebase service for AI Microservice
    
    - Initializes Firebase Admin SDK
    - Sends analysis results to Firestore
    - Uploads reports to Storage
    """
    
    def __init__(self):
        """Initialize Firebase Admin SDK"""
        try:
            # Check if already initialized
            firebase_admin.get_app()
            logger.info("Firebase already initialized")
        except ValueError:
            # Initialize with service account
            cred = credentials.Certificate(settings.FIREBASE_CREDENTIALS_PATH)
            firebase_admin.initialize_app(cred, {
                'storageBucket': f'{settings.FIREBASE_PROJECT_ID}.appspot.com'
            })
            logger.info("Firebase initialized successfully")
        
        self.db = firestore.client()
        self.bucket = storage.bucket()
    
    async def send_analysis_results(
        self,
        analysis_id: str,
        results: Dict
    ) -> bool:
        """
        Send analysis results to Firebase
        
        Args:
            analysis_id: Analysis document ID
            results: Analysis results dictionary
            
        Returns:
            True if successful
        """
        try:
            # Prepare data for Firestore
            firestore_data = {
                "aiStatus": "completed",
                "aiCompletedAt": firestore.SERVER_TIMESTAMP,
                "aiErrorMessage": None,
                "poseData": results["pose_data"],
                "angleMeasurements": results["angle_measurements"],
                "detectedErrors": results["detected_errors"],
                "scores": results["scores"],
                "comparisonResult": results.get("comparison_result"),
                "updatedAt": firestore.SERVER_TIMESTAMP,
            }
            
            # Update document
            self.db.collection("video_analysis").document(analysis_id).update(
                firestore_data
            )
            
            logger.info(f"Analysis results sent for {analysis_id}")
            
            # Notify via HTTP endpoint
            await self._notify_completion(analysis_id, results)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to send analysis results: {e}")
            raise
    
    async def send_analysis_failure(
        self,
        analysis_id: str,
        error_message: str
    ) -> bool:
        """
        Send analysis failure status to Firebase
        
        Args:
            analysis_id: Analysis document ID
            error_message: Error message
            
        Returns:
            True if successful
        """
        try:
            self.db.collection("video_analysis").document(analysis_id).update({
                "aiStatus": "failed",
                "aiErrorMessage": error_message,
                "aiCompletedAt": firestore.SERVER_TIMESTAMP,
                "updatedAt": firestore.SERVER_TIMESTAMP,
            })
            
            logger.info(f"Analysis failure sent for {analysis_id}")
            
            # Notify via HTTP endpoint
            await self._notify_failure(analysis_id, error_message)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to send analysis failure: {e}")
            raise
    
    async def get_analysis_status(self, analysis_id: str) -> Dict:
        """
        Get analysis status from Firestore
        
        Args:
            analysis_id: Analysis document ID
            
        Returns:
            Analysis status dictionary
        """
        try:
            doc = self.db.collection("video_analysis").document(analysis_id).get()
            
            if not doc.exists:
                return {"status": "not_found"}
            
            return {
                "status": doc.to_dict().get("aiStatus", "unknown"),
                "data": doc.to_dict(),
            }
            
        except Exception as e:
            logger.error(f"Failed to get analysis status: {e}")
            raise
    
    async def _notify_completion(self, analysis_id: str, results: Dict):
        """Notify Firebase Functions of completion"""
        try:
            # This would call the Firebase Function endpoint
            # For now, just log
            logger.info(f"Notifying completion for {analysis_id}")
            
            # Example HTTP call (would need actual endpoint)
            # url = f"https://us-central1-{settings.FIREBASE_PROJECT_ID}.cloudfunctions.net/receiveAiResults"
            # headers = {"Authorization": f"Bearer {settings.AI_SERVICE_API_KEY}"}
            # payload = {
            #     "analysis_id": analysis_id,
            #     "status": "completed",
            #     **results
            # }
            # response = requests.post(url, json=payload, headers=headers)
            # response.raise_for_status()
            
        except Exception as e:
            logger.warning(f"Failed to notify completion: {e}")
    
    async def _notify_failure(self, analysis_id: str, error_message: str):
        """Notify Firebase Functions of failure"""
        try:
            logger.info(f"Notifying failure for {analysis_id}")
            
        except Exception as e:
            logger.warning(f"Failed to notify failure: {e}")
    
    def upload_report(
        self,
        analysis_id: str,
        report_data: Dict,
        user_id: str
    ) -> str:
        """
        Upload analysis report to Firebase Storage
        
        Args:
            analysis_id: Analysis ID
            report_data: Report data dictionary
            user_id: User ID
            
        Returns:
            Download URL
        """
        try:
            # Convert to JSON
            import json
            json_data = json.dumps(report_data, indent=2, ensure_ascii=False)
            
            # Create blob
            blob_path = f"ai_reports/{user_id}/{analysis_id}/report.json"
            blob = self.bucket.blob(blob_path)
            
            # Upload
            blob.upload_from_string(
                json_data,
                content_type="application/json"
            )
            
            # Get URL
            url = blob.generate_signed_url(
                version="v4",
                expiration=3600 * 24 * 7,  # 7 days
                method="GET"
            )
            
            logger.info(f"Report uploaded: {blob_path}")
            
            return url
            
        except Exception as e:
            logger.error(f"Failed to upload report: {e}")
            raise
    
    def get_reference_video(self, technique_type: str) -> Optional[str]:
        """
        Get reference video URL for technique type
        
        Args:
            technique_type: Type of technique
            
        Returns:
            Video URL or None
        """
        try:
            # Query Firestore for reference video
            docs = self.db.collection("reference_videos").where(
                "techniqueType", "==", technique_type
            ).limit(1).get()
            
            if docs:
                return docs[0].to_dict().get("videoUrl")
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get reference video: {e}")
            return None
