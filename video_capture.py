"""
Video Capture Module
Handles video input from webcam or RTSP streams
"""

import cv2
import numpy as np
import logging
import time
from typing import Optional, Tuple, Generator
from threading import Thread, Lock
import queue

from config import (
    CAMERA_INDEX, RTSP_URL, FRAME_WIDTH, FRAME_HEIGHT, FPS
)

logger = logging.getLogger(__name__)


class VideoCapture:
    """Video capture class for webcam and RTSP streams"""
    
    def __init__(self, source: str = None, camera_index: int = None, 
                 frame_width: int = None, frame_height: int = None, fps: int = None):
        """
        Initialize video capture
        
        Args:
            source: RTSP URL or video file path
            camera_index: Webcam index (if source is None)
            frame_width: Target frame width
            frame_height: Target frame height
            fps: Target frame rate
        """
        self.source = source or RTSP_URL
        self.camera_index = camera_index or CAMERA_INDEX
        self.frame_width = frame_width or FRAME_WIDTH
        self.frame_height = frame_height or FRAME_HEIGHT
        self.target_fps = fps or FPS
        
        # Video capture object
        self.cap = None
        self.is_rtsp = False
        
        # Frame buffer for smooth playback
        self.frame_buffer = queue.Queue(maxsize=10)
        self.buffer_lock = Lock()
        
        # Threading
        self.capture_thread = None
        self.is_capturing = False
        self.last_frame_time = 0
        
        # Statistics
        self.frame_count = 0
        self.actual_fps = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        
        # Initialize capture
        self._initialize_capture()
    
    def _initialize_capture(self):
        """Initialize the video capture"""
        try:
            if self.source:
                # RTSP stream or video file
                self.cap = cv2.VideoCapture(self.source)
                self.is_rtsp = self.source.startswith(('rtsp://', 'http://', 'https://'))
                
                if self.is_rtsp:
                    # Set RTSP buffer size for lower latency
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    logger.info(f"Initialized RTSP capture from {self.source}")
                else:
                    logger.info(f"Initialized video capture from {self.source}")
            else:
                # Webcam
                self.cap = cv2.VideoCapture(self.camera_index)
                logger.info(f"Initialized webcam capture (index: {self.camera_index})")
            
            if not self.cap.isOpened():
                raise RuntimeError("Failed to open video source")
            
            # Set capture properties
            self._set_capture_properties()
            
            # Start capture thread for RTSP streams
            if self.is_rtsp:
                self._start_capture_thread()
            
        except Exception as e:
            logger.error(f"Failed to initialize video capture: {e}")
            raise
    
    def _set_capture_properties(self):
        """Set video capture properties"""
        try:
            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            
            # Set frame rate
            self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            
            # Set buffer size for lower latency
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # For webcams, try to set autofocus
            if not self.source:
                self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            
            logger.debug("Video capture properties set")
            
        except Exception as e:
            logger.warning(f"Could not set all capture properties: {e}")
    
    def _start_capture_thread(self):
        """Start background thread for RTSP capture"""
        self.is_capturing = True
        self.capture_thread = Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        logger.info("Started RTSP capture thread")
    
    def _capture_loop(self):
        """Background capture loop for RTSP streams"""
        while self.is_capturing:
            try:
                ret, frame = self.cap.read()
                if ret:
                    # Resize frame if needed
                    if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
                        frame = cv2.resize(frame, (self.frame_width, self.frame_height))
                    
                    # Add to buffer (remove old frame if buffer is full)
                    with self.buffer_lock:
                        if self.frame_buffer.full():
                            try:
                                self.frame_buffer.get_nowait()
                            except queue.Empty:
                                pass
                        self.frame_buffer.put(frame)
                    
                    # Update FPS
                    self._update_fps()
                    
                else:
                    # Frame read failed, wait a bit
                    time.sleep(0.01)
                    
            except Exception as e:
                logger.error(f"Error in capture loop: {e}")
                time.sleep(0.1)
    
    def _update_fps(self):
        """Update FPS calculation"""
        self.frame_count += 1
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.actual_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the video source
        
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            return False, None
        
        try:
            if self.is_rtsp:
                # Get frame from buffer
                with self.buffer_lock:
                    if not self.frame_buffer.empty():
                        frame = self.frame_buffer.get()
                        self._update_fps()
                        return True, frame
                    else:
                        return False, None
            else:
                # Direct capture for webcam
                ret, frame = self.cap.read()
                if ret:
                    # Resize frame if needed
                    if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
                        frame = cv2.resize(frame, (self.frame_width, self.frame_height))
                    
                    self._update_fps()
                
                return ret, frame
                
        except Exception as e:
            logger.error(f"Error reading frame: {e}")
            return False, None
    
    def get_frame(self) -> Optional[np.ndarray]:
        """
        Get a single frame (convenience method)
        
        Returns:
            Frame as numpy array or None if failed
        """
        ret, frame = self.read()
        return frame if ret else None
    
    def get_fps(self) -> float:
        """Get current actual FPS"""
        return self.actual_fps
    
    def get_frame_count(self) -> int:
        """Get total frame count"""
        return self.frame_count
    
    def get_frame_size(self) -> Tuple[int, int]:
        """Get current frame size"""
        if self.cap is not None:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return width, height
        return self.frame_width, self.frame_height
    
    def is_opened(self) -> bool:
        """Check if video capture is open"""
        return self.cap is not None and self.cap.isOpened()
    
    def release(self):
        """Release video capture resources"""
        self.is_capturing = False
        
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        logger.info("Video capture released")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.release()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.release()


class VideoWriter:
    """Video writer for saving output videos"""
    
    def __init__(self, output_path: str, frame_width: int, frame_height: int, fps: int = 30):
        """
        Initialize video writer
        
        Args:
            output_path: Path to output video file
            frame_width: Frame width
            frame_height: Frame height
            fps: Frame rate
        """
        self.output_path = output_path
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        
        # Video writer
        self.writer = None
        self.frame_count = 0
        
        # Initialize writer
        self._initialize_writer()
    
    def _initialize_writer(self):
        """Initialize the video writer"""
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                self.output_path,
                fourcc,
                self.fps,
                (self.frame_width, self.frame_height)
            )
            
            if not self.writer.isOpened():
                raise RuntimeError("Failed to open video writer")
            
            logger.info(f"Initialized video writer: {self.output_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize video writer: {e}")
            raise
    
    def write_frame(self, frame: np.ndarray) -> bool:
        """
        Write a frame to the video
        
        Args:
            frame: Frame to write
            
        Returns:
            True if successful, False otherwise
        """
        if self.writer is None:
            return False
        
        try:
            # Resize frame if needed
            if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
                frame = cv2.resize(frame, (self.frame_width, self.frame_height))
            
            self.writer.write(frame)
            self.frame_count += 1
            return True
            
        except Exception as e:
            logger.error(f"Error writing frame: {e}")
            return False
    
    def release(self):
        """Release video writer resources"""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        
        logger.info(f"Video writer released. Wrote {self.frame_count} frames to {self.output_path}")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.release()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.release()
