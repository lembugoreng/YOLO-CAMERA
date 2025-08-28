"""
Person Detection Module using YOLOv8
Handles real-time person detection in video frames
"""

import cv2
import numpy as np
from ultralytics import YOLO
import logging
from typing import List, Tuple, Optional
import time

from config import (
    YOLO_MODEL, YOLO_CONFIDENCE_THRESHOLD, YOLO_IOU_THRESHOLD,
    PERSON_CLASS_ID, MIN_PERSON_HEIGHT, PERSON_CROP_SIZE
)

logger = logging.getLogger(__name__)


class PersonDetector:
    """YOLOv8-based person detector for real-time video processing"""
    
    def __init__(self, model_path: str = None, device: str = "cpu"):
        """
        Initialize the person detector
        
        Args:
            model_path: Path to YOLO model file
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.device = device
        self.model_path = model_path or YOLO_MODEL
        self.model = None
        self.last_detection_time = 0
        self.fps_counter = 0
        self.fps = 0
        
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO model"""
        try:
            logger.info(f"Loading YOLO model: {self.model_path}")
            self.model = YOLO(self.model_path)
            logger.info(f"YOLO model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
    
    def detect_persons(self, frame: np.ndarray) -> List[dict]:
        """
        Detect persons in a single frame
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of detection dictionaries with bbox, confidence, and crop
        """
        if self.model is None:
            logger.error("Model not loaded")
            return []
        
        try:
            # Run YOLO inference
            results = self.model(
                frame,
                conf=YOLO_CONFIDENCE_THRESHOLD,
                iou=YOLO_IOU_THRESHOLD,
                classes=[PERSON_CLASS_ID],  # Only detect persons
                verbose=False
            )
            
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        
                        # Convert to integers
                        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                        
                        # Check minimum height requirement
                        person_height = y2 - y1
                        if person_height < MIN_PERSON_HEIGHT:
                            continue
                        
                        # Create person crop
                        person_crop = self._create_person_crop(frame, x1, y1, x2, y2)
                        
                        if person_crop is not None:
                            detection = {
                                'bbox': (x1, y1, x2, y2),
                                'confidence': confidence,
                                'crop': person_crop,
                                'height': person_height,
                                'timestamp': time.time()
                            }
                            detections.append(detection)
            
            # Update FPS
            self._update_fps()
            
            return detections
            
        except Exception as e:
            logger.error(f"Error during person detection: {e}")
            return []
    
    def _create_person_crop(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[np.ndarray]:
        """
        Create a cropped and resized image of the detected person
        
        Args:
            frame: Input frame
            x1, y1, x2, y2: Bounding box coordinates
            
        Returns:
            Resized person crop or None if cropping fails
        """
        try:
            # Ensure coordinates are within frame bounds
            h, w = frame.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            # Crop the person
            person_crop = frame[y1:y2, x1:x2]
            
            if person_crop.size == 0:
                return None
            
            # Resize to standard ReID input size
            resized_crop = cv2.resize(person_crop, PERSON_CROP_SIZE)
            
            return resized_crop
            
        except Exception as e:
            logger.error(f"Error creating person crop: {e}")
            return None
    
    def _update_fps(self):
        """Update FPS calculation"""
        current_time = time.time()
        self.fps_counter += 1
        
        if current_time - self.last_detection_time >= 1.0:
            self.fps = self.fps_counter
            self.fps_counter = 0
            self.last_detection_time = current_time
    
    def get_fps(self) -> float:
        """Get current FPS"""
        return self.fps
    
    def draw_detections(self, frame: np.ndarray, detections: List[dict], 
                       draw_boxes: bool = True, draw_labels: bool = True) -> np.ndarray:
        """
        Draw detection results on the frame
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            draw_boxes: Whether to draw bounding boxes
            draw_labels: Whether to draw confidence labels
            
        Returns:
            Frame with detections drawn
        """
        output_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            
            if draw_boxes:
                # Draw bounding box
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            if draw_labels:
                # Draw confidence score
                label = f"Person: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                
                # Draw label background
                cv2.rectangle(output_frame, 
                            (x1, y1 - label_size[1] - 10),
                            (x1 + label_size[0], y1),
                            (0, 255, 0), -1)
                
                # Draw label text
                cv2.putText(output_frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return output_frame
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        if hasattr(self, 'model') and self.model is not None:
            del self.model
