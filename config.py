"""
Configuration file for Person Re-Identification System
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"
GALLERY_DIR = PROJECT_ROOT / "gallery"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for dir_path in [MODELS_DIR, GALLERY_DIR, OUTPUT_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

# YOLO Configuration
YOLO_MODEL = "yolov8n.pt"  # or yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
YOLO_CONFIDENCE_THRESHOLD = 0.5
YOLO_IOU_THRESHOLD = 0.45
PERSON_CLASS_ID = 0  # COCO dataset person class

# ReID Configuration
REID_MODEL = "osnet_x1_0_market1501"  # Pre-trained OSNet model on Market-1501
REID_EMBEDDING_DIM = 512
REID_DEVICE = "cuda"  # Will be set dynamically based on availability

# Person Detection and Cropping
PERSON_CROP_SIZE = (128, 256)  # (width, height)
MIN_PERSON_HEIGHT = 80  # Minimum height to consider for ReID

# Matching Configuration
SIMILARITY_THRESHOLD = 0.8
COSINE_SIMILARITY_THRESHOLD = 0.8
EUCLIDEAN_DISTANCE_THRESHOLD = 1.5

# Video Configuration
CAMERA_INDEX = 0  # Default webcam
RTSP_URL = None  # Set to RTSP stream URL if using IP camera
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS = 30

# Display Configuration
DISPLAY_BOUNDING_BOXES = True
DISPLAY_PERSON_IDS = True
DISPLAY_CONFIDENCE_SCORES = True
DISPLAY_FPS = True
BOUNDING_BOX_COLOR = (0, 255, 0)  # Green
TEXT_COLOR = (255, 255, 255)  # White
TEXT_THICKNESS = 2
BOX_THICKNESS = 2

# Gallery Management
MAX_GALLERY_SIZE = 1000
GALLERY_UPDATE_INTERVAL = 30  # seconds
EMBEDDING_SAVE_FORMAT = "npy"  # or "pkl"

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Performance Configuration
ENABLE_TRACKING = True  # Use tracking to reduce computation
TRACKING_BUFFER_SIZE = 30  # frames
BATCH_PROCESSING = True  # Process multiple crops at once
MAX_BATCH_SIZE = 8
