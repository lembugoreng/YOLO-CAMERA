#!/usr/bin/env python3
"""
Main Application for Person Re-Identification System
Demonstrates the complete pipeline with webcam or RTSP input
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from person_reid_pipeline import PersonReIDPipeline
from config import LOG_LEVEL, LOG_FORMAT


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('person_reid.log')
        ]
    )


def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(description='Person Re-Identification System')
    parser.add_argument('--source', type=str, default=None,
                       help='RTSP URL or video file path (default: webcam)')
    parser.add_argument('--camera', type=int, default=0,
                       help='Webcam index (default: 0)')
    parser.add_argument('--save-output', action='store_true',
                       help='Save output video')
    parser.add_argument('--output-path', type=str, default='output.mp4',
                       help='Output video path (default: output.mp4)')
    parser.add_argument('--demo-mode', action='store_true',
                       help='Run in demo mode with sample images')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("Starting Person Re-Identification System...")
        
        if args.demo_mode:
            run_demo_mode()
        else:
            run_live_mode(args)
            
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.error(f"Application error: {e}")
        sys.exit(1)


def run_live_mode(args):
    """Run the system in live video mode"""
    logger = logging.getLogger(__name__)
    
    # Initialize pipeline
    pipeline = PersonReIDPipeline()
    
    try:
        logger.info("Initializing live video capture...")
        
        # Start video capture
        pipeline.start_video_capture(
            source=args.source,
            camera_index=args.camera,
            save_output=args.save_output,
            output_path=args.output_path
        )
        
        logger.info("Pipeline started successfully!")
        logger.info("Controls:")
        logger.info("  'q' - Quit")
        logger.info("  'p' - Pause/Resume")
        logger.info("  's' - Save current frame")
        
        # Keep main thread alive
        while pipeline.is_running:
            time.sleep(1)
            
            # Print statistics every 10 seconds
            if pipeline.total_frames % 300 == 0:  # Assuming 30 FPS
                stats = pipeline.get_statistics()
                logger.info(f"Statistics: {stats}")
        
    except Exception as e:
        logger.error(f"Error in live mode: {e}")
        raise
    finally:
        pipeline.stop()


def run_demo_mode():
    """Run the system in demo mode with sample images"""
    logger = logging.getLogger(__name__)
    
    logger.info("Running in demo mode...")
    logger.info("This mode demonstrates the system with sample images")
    
    # TODO: Implement demo mode with sample images
    # This would be useful for testing without a webcam
    
    logger.info("Demo mode not yet implemented")
    logger.info("Please run with --source <video_file> or use webcam")


if __name__ == "__main__":
    main()
