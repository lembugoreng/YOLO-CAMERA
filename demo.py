#!/usr/bin/env python3
"""
Demo script for Person Re-Identification System
Shows the complete pipeline in action
"""

import cv2
import numpy as np
import time
import logging
from pathlib import Path

# Add current directory to path for imports
import sys
sys.path.append(str(Path(__file__).parent))

from person_reid_pipeline import PersonReIDPipeline
from config import LOG_LEVEL, LOG_FORMAT


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


def run_demo():
    """Run the complete ReID pipeline demo"""
    print("🚀 Person Re-Identification System Demo")
    print("=" * 50)
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    print("\n📋 System Overview:")
    print("📷 Camera Feed → 🎯 YOLO Detection → 🔲 Person Cropping → 🧠 ReID → 🔍 Gallery Matching → 🖥️ UI Display")
    
    print("\n⚙️  Initializing system...")
    
    try:
        # Initialize pipeline
        pipeline = PersonReIDPipeline()
        print("✅ Pipeline initialized successfully!")
        
        print("\n🎥 Starting video capture...")
        print("💡 Controls:")
        print("   - Press 'q' to quit")
        print("   - Press 'p' to pause/resume")
        print("   - Press 's' to save current frame")
        
        # Start with webcam
        pipeline.start_video_capture(camera_index=0)
        
        print("\n🎯 System is now running!")
        print("   - YOLOv8 will detect persons in real-time")
        print("   - OSNet will generate 512-dimensional embeddings")
        print("   - Gallery will match and assign unique IDs")
        print("   - UI will show: 'Person_23 (90% match)'")
        
        # Keep main thread alive
        while pipeline.is_running:
            time.sleep(1)
            
            # Print statistics every 10 seconds
            if pipeline.total_frames % 300 == 0:  # Assuming 30 FPS
                stats = pipeline.get_statistics()
                print(f"\n📊 Statistics: {stats}")
        
    except KeyboardInterrupt:
        print("\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        logger.error(f"Demo error: {e}")
    finally:
        if 'pipeline' in locals():
            pipeline.stop()
        print("\n👋 Demo completed")


def show_system_info():
    """Display system information and requirements"""
    print("🔍 System Information")
    print("=" * 30)
    
    # Check Python version
    import sys
    print(f"🐍 Python Version: {sys.version}")
    
    # Check CUDA availability
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        print(f"🚀 CUDA Available: {'✅ Yes' if cuda_available else '❌ No'}")
        if cuda_available:
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("🚀 CUDA Available: ❌ PyTorch not installed")
    
    # Check key dependencies
    dependencies = [
        ('opencv-python', 'cv2'),
        ('ultralytics', 'ultralytics'),
        ('torch', 'torch'),
        ('torchreid', 'torchreid'),
        ('numpy', 'numpy')
    ]
    
    print("\n📦 Dependencies:")
    for package, import_name in dependencies:
        try:
            __import__(import_name)
            print(f"   {package}: ✅ Installed")
        except ImportError:
            print(f"   {package}: ❌ Not installed")
    
    print("\n💡 To install missing dependencies:")
    print("   pip install -r requirements.txt")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Person ReID System Demo')
    parser.add_argument('--info', action='store_true',
                       help='Show system information only')
    
    args = parser.parse_args()
    
    if args.info:
        show_system_info()
    else:
        run_demo()
