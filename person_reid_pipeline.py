"""
Person Re-Identification Pipeline
Main orchestration module that combines detection, ReID, and gallery management
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import threading
from collections import deque

from person_detector import PersonDetector
from person_reid import PersonReID, EmbeddingMatcher
from person_gallery import PersonGallery
from video_capture import VideoCapture, VideoWriter
from config import (
    SIMILARITY_THRESHOLD, COSINE_SIMILARITY_THRESHOLD,
    DISPLAY_BOUNDING_BOXES, DISPLAY_PERSON_IDS, DISPLAY_CONFIDENCE_SCORES,
    DISPLAY_FPS, BOUNDING_BOX_COLOR, TEXT_COLOR, TEXT_THICKNESS, BOX_THICKNESS
)

logger = logging.getLogger(__name__)


class PersonReIDPipeline:
    """Main pipeline for real-time person re-identification"""
    
    def __init__(self, config: Dict = None):
        """
        Initialize the ReID pipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Initialize components
        self.detector = None
        self.reid_model = None
        self.gallery = None
        self.video_capture = None
        self.video_writer = None
        
        # Pipeline state
        self.is_running = False
        self.is_paused = False
        self.current_frame = None
        
        # Tracking and matching
        self.active_tracks = {}  # track_id -> track_info
        self.next_track_id = 1
        self.track_buffer = deque(maxlen=30)  # Recent tracks for matching
        
        # Statistics
        self.total_frames = 0
        self.total_detections = 0
        self.total_matches = 0
        self.pipeline_fps = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        
        # Threading
        self.processing_thread = None
        self.display_thread = None
        self.processing_lock = threading.Lock()
        
        # Initialize pipeline
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        """Initialize all pipeline components"""
        try:
            logger.info("Initializing Person ReID Pipeline...")
            
            # Initialize person detector
            self.detector = PersonDetector()
            logger.info("Person detector initialized")
            
            # Initialize ReID model
            self.reid_model = PersonReID()
            logger.info("ReID model initialized")
            
            # Initialize person gallery
            self.gallery = PersonGallery()
            logger.info("Person gallery initialized")
            
            logger.info("Pipeline initialization completed")
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            raise
    
    def start_video_capture(self, source: str = None, camera_index: int = None,
                           save_output: bool = False, output_path: str = None):
        """
        Start video capture and processing
        
        Args:
            source: RTSP URL or video file path
            camera_index: Webcam index
            save_output: Whether to save output video
            output_path: Path for output video
        """
        try:
            # Initialize video capture
            self.video_capture = VideoCapture(source=source, camera_index=camera_index)
            
            # Initialize video writer if saving output
            if save_output and output_path:
                frame_width, frame_height = self.video_capture.get_frame_size()
                self.video_writer = VideoWriter(output_path, frame_width, frame_height)
            
            # Start processing
            self.is_running = True
            self._start_processing()
            
            logger.info("Video capture started")
            
        except Exception as e:
            logger.error(f"Failed to start video capture: {e}")
            raise
    
    def _start_processing(self):
        """Start the main processing loop"""
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        
        self.display_thread = threading.Thread(target=self._display_loop, daemon=True)
        self.display_thread.start()
        
        logger.info("Processing threads started")
    
    def _processing_loop(self):
        """Main processing loop"""
        while self.is_running:
            try:
                if self.is_paused:
                    time.sleep(0.01)
                    continue
                
                # Read frame
                ret, frame = self.video_capture.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue
                
                # Process frame
                with self.processing_lock:
                    self.current_frame = frame.copy()
                    self._process_frame(frame)
                
                # Update FPS
                self._update_fps()
                
                # Small delay to control processing rate
                time.sleep(0.001)
                
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                time.sleep(0.1)
    
    def _process_frame(self, frame: np.ndarray):
        """Process a single frame through the pipeline"""
        try:
            # 1. Detect persons
            detections = self.detector.detect_persons(frame)
            self.total_detections += len(detections)
            
            if not detections:
                return
            
            # 2. Generate embeddings for detected persons
            person_crops = [det['crop'] for det in detections]
            embeddings = self.reid_model.generate_embeddings_batch(person_crops)
            
            # 3. Match with gallery and assign IDs
            self._match_and_track_persons(detections, embeddings, frame)
            
            # 4. Update tracking information
            self._update_tracking(detections)
            
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
    
    def _match_and_track_persons(self, detections: List[Dict], 
                                embeddings: List[np.ndarray], frame: np.ndarray):
        """Match detected persons with gallery and assign IDs"""
        for i, (detection, embedding) in enumerate(zip(detections, embeddings)):
            if embedding is None:
                continue
            
            # Try to find match in gallery
            person_id, similarity = self.gallery.find_person(embedding, COSINE_SIMILARITY_THRESHOLD)
            
            if person_id is not None:
                # Person found in gallery
                self.total_matches += 1
                detection['person_id'] = person_id
                detection['similarity'] = similarity
                detection['is_known'] = True
                
                # Update gallery with new detection
                self.gallery.update_person(person_id, embedding, detection['crop'])
                
            else:
                # New person - add to gallery
                person_id = self.gallery.add_person(
                    embedding, 
                    detection['crop'],
                    metadata={'first_detection': datetime.now().isoformat()}
                )
                
                detection['person_id'] = person_id
                detection['similarity'] = 0.0
                detection['is_known'] = False
            
            # Add to tracking
            self._add_to_tracking(detection, person_id)
    
    def _add_to_tracking(self, detection: Dict, person_id: int):
        """Add detection to tracking system"""
        track_info = {
            'person_id': person_id,
            'bbox': detection['bbox'],
            'confidence': detection['confidence'],
            'timestamp': time.time(),
            'is_known': detection.get('is_known', False)
        }
        
        self.track_buffer.append(track_info)
        
        # Update active tracks
        if person_id not in self.active_tracks:
            self.active_tracks[person_id] = {
                'first_seen': time.time(),
                'last_seen': time.time(),
                'detection_count': 0,
                'tracks': []
            }
        
        self.active_tracks[person_id]['last_seen'] = time.time()
        self.active_tracks[person_id]['detection_count'] += 1
        self.active_tracks[person_id]['tracks'].append(track_info)
    
    def _update_tracking(self, detections: List[Dict]):
        """Update tracking information and clean up old tracks"""
        current_time = time.time()
        
        # Remove old tracks (not seen for 5 seconds)
        old_tracks = []
        for person_id, track_info in self.active_tracks.items():
            if current_time - track_info['last_seen'] > 5.0:
                old_tracks.append(person_id)
        
        for person_id in old_tracks:
            del self.active_tracks[person_id]
    
    def _display_loop(self):
        """Display loop for showing processed frames"""
        while self.is_running:
            try:
                if self.is_paused or self.current_frame is None:
                    time.sleep(0.01)
                    continue
                
                # Get current frame with processing lock
                with self.processing_lock:
                    display_frame = self.current_frame.copy()
                
                # Draw detections and IDs
                display_frame = self._draw_pipeline_output(display_frame)
                
                # Save frame if writer is available
                if self.video_writer:
                    self.video_writer.write_frame(display_frame)
                
                # Display frame
                cv2.imshow('Person ReID Pipeline', display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.stop()
                elif key == ord('p'):
                    self.toggle_pause()
                elif key == ord('s'):
                    self._save_current_frame()
                
                # Small delay
                time.sleep(0.01)
                
            except Exception as e:
                logger.error(f"Error in display loop: {e}")
                time.sleep(0.1)
    
    def _draw_pipeline_output(self, frame: np.ndarray) -> np.ndarray:
        """Draw pipeline output on the frame"""
        try:
            # Get current detections from tracking buffer
            current_detections = list(self.track_buffer)[-10:]  # Last 10 detections
            
            for track_info in current_detections:
                bbox = track_info['bbox']
                person_id = track_info['person_id']
                confidence = track_info['confidence']
                is_known = track_info['is_known']
                
                x1, y1, x2, y2 = bbox
                
                # Draw bounding box
                if DISPLAY_BOUNDING_BOXES:
                    color = (0, 255, 0) if is_known else (0, 0, 255)  # Green for known, red for unknown
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)
                
                # Draw person ID and confidence
                if DISPLAY_PERSON_IDS:
                    label = f"ID: {person_id}"
                    if DISPLAY_CONFIDENCE_SCORES:
                        label += f" ({confidence:.2f})"
                    
                    # Draw label background
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_THICKNESS)[0]
                    cv2.rectangle(frame, 
                                (x1, y1 - label_size[1] - 10),
                                (x1 + label_size[0], y1),
                                color, -1)
                    
                    # Draw label text
                    cv2.putText(frame, label, (x1, y1 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, TEXT_THICKNESS)
            
            # Draw FPS
            if DISPLAY_FPS:
                fps_text = f"FPS: {self.pipeline_fps:.1f}"
                cv2.putText(frame, fps_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Draw statistics
            stats_text = f"Detections: {self.total_detections} | Matches: {self.total_matches} | Gallery: {len(self.gallery)}"
            cv2.putText(frame, stats_text, (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing pipeline output: {e}")
            return frame
    
    def _update_fps(self):
        """Update pipeline FPS"""
        self.total_frames += 1
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.pipeline_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def _save_current_frame(self):
        """Save current frame as image"""
        if self.current_frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"frame_{timestamp}.jpg"
            cv2.imwrite(filename, self.current_frame)
            logger.info(f"Saved frame as {filename}")
    
    def toggle_pause(self):
        """Toggle pipeline pause state"""
        self.is_paused = not self.is_paused
        status = "paused" if self.is_paused else "resumed"
        logger.info(f"Pipeline {status}")
    
    def get_statistics(self) -> Dict:
        """Get pipeline statistics"""
        return {
            'total_frames': self.total_frames,
            'total_detections': self.total_detections,
            'total_matches': self.total_matches,
            'pipeline_fps': self.pipeline_fps,
            'active_tracks': len(self.active_tracks),
            'gallery_size': len(self.gallery),
            'detector_fps': self.detector.get_fps() if self.detector else 0,
            'capture_fps': self.video_capture.get_fps() if self.video_capture else 0
        }
    
    def get_gallery_info(self) -> Dict:
        """Get gallery information"""
        if self.gallery:
            return self.gallery.get_gallery_stats()
        return {}
    
    def stop(self):
        """Stop the pipeline"""
        logger.info("Stopping Person ReID Pipeline...")
        
        self.is_running = False
        
        # Wait for threads to finish
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2.0)
        
        if self.display_thread and self.display_thread.is_alive():
            self.display_thread.join(timeout=2.0)
        
        # Release resources
        if self.video_capture:
            self.video_capture.release()
        
        if self.video_writer:
            self.video_writer.release()
        
        # Close OpenCV windows
        cv2.destroyAllWindows()
        
        logger.info("Pipeline stopped")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.stop()
