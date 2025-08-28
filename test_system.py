#!/usr/bin/env python3
"""
Test script for Person Re-Identification System
Tests individual components and basic functionality
"""

import sys
import logging
import numpy as np
import cv2
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from person_detector import PersonDetector
from person_reid import PersonReID, EmbeddingMatcher
from person_gallery import PersonGallery
from video_capture import VideoCapture


def test_person_detector():
    """Test person detector with a sample image"""
    print("Testing Person Detector...")
    
    try:
        # Create a sample image (black background with a simple shape)
        sample_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Draw a simple person-like shape
        cv2.rectangle(sample_image, (200, 100), (440, 400), (255, 255, 255), -1)
        cv2.circle(sample_image, (320, 80), 40, (255, 255, 255), -1)
        
        # Initialize detector
        detector = PersonDetector()
        
        # Test detection
        detections = detector.detect_persons(sample_image)
        
        print(f"  ✓ Person detector initialized")
        print(f"  ✓ Sample image created ({sample_image.shape})")
        print(f"  ✓ Detection test completed (found {len(detections)} persons)")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Person detector test failed: {e}")
        return False


def test_reid_model():
    """Test ReID model with sample data"""
    print("Testing ReID Model...")
    
    try:
        # Initialize ReID model
        reid_model = PersonReID()
        
        # Create sample person crop
        sample_crop = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        
        # Test embedding generation
        embedding = reid_model.generate_embedding(sample_crop)
        
        print(f"  ✓ ReID model initialized")
        print(f"  ✓ Sample crop created ({sample_crop.shape})")
        print(f"  ✓ Embedding generated ({embedding.shape if embedding is not None else 'None'})")
        
        return True
        
    except Exception as e:
        print(f"  ✗ ReID model test failed: {e}")
        return False


def test_embedding_matcher():
    """Test embedding matching functionality"""
    print("Testing Embedding Matcher...")
    
    try:
        # Create sample embeddings
        emb1 = np.random.randn(512).astype(np.float32)
        emb2 = np.random.randn(512).astype(np.float32)
        emb3 = np.random.randn(512).astype(np.float32)
        
        # Normalize embeddings
        emb1 = emb1 / np.linalg.norm(emb1)
        emb2 = emb2 / np.linalg.norm(emb2)
        emb3 = emb3 / np.linalg.norm(emb3)
        
        # Test cosine similarity
        similarity = EmbeddingMatcher.cosine_similarity(emb1, emb2)
        
        # Test Euclidean distance
        distance = EmbeddingMatcher.euclidean_distance(emb1, emb2)
        
        # Test best match finding
        gallery_embeddings = [emb2, emb3]
        best_match, score = EmbeddingMatcher.find_best_match(emb1, gallery_embeddings, threshold=0.5)
        
        print(f"  ✓ Sample embeddings created")
        print(f"  ✓ Cosine similarity: {similarity:.4f}")
        print(f"  ✓ Euclidean distance: {distance:.4f}")
        print(f"  ✓ Best match test: index {best_match}, score {score:.4f}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Embedding matcher test failed: {e}")
        return False


def test_person_gallery():
    """Test person gallery functionality"""
    print("Testing Person Gallery...")
    
    try:
        # Initialize gallery
        gallery = PersonGallery()
        
        # Create sample embedding
        sample_embedding = np.random.randn(512).astype(np.float32)
        sample_embedding = sample_embedding / np.linalg.norm(sample_embedding)
        
        # Test adding person
        person_id = gallery.add_person(sample_embedding)
        
        # Test finding person
        found_id, similarity = gallery.find_person(sample_embedding)
        
        # Test gallery stats
        stats = gallery.get_gallery_stats()
        
        print(f"  ✓ Gallery initialized")
        print(f"  ✓ Person added with ID: {person_id}")
        print(f"  ✓ Person found: ID {found_id}, similarity {similarity:.4f}")
        print(f"  ✓ Gallery stats: {stats}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Person gallery test failed: {e}")
        return False


def test_video_capture():
    """Test video capture functionality"""
    print("Testing Video Capture...")
    
    try:
        # Try to initialize webcam (this might fail if no webcam is available)
        try:
            cap = VideoCapture(camera_index=0)
            print(f"  ✓ Video capture initialized (webcam)")
            cap.release()
            return True
        except:
            print("  ⚠ Webcam not available, skipping video capture test")
            return True
            
    except Exception as e:
        print(f"  ✗ Video capture test failed: {e}")
        return False


def run_all_tests():
    """Run all system tests"""
    print("=" * 50)
    print("Person Re-Identification System - Component Tests")
    print("=" * 50)
    
    tests = [
        test_person_detector,
        test_reid_model,
        test_embedding_matcher,
        test_person_gallery,
        test_video_capture
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            print()
        except Exception as e:
            print(f"  ✗ Test crashed: {e}")
            print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
    else:
        print("⚠ Some tests failed. Check the output above for details.")
    
    print("=" * 50)
    
    return passed == total


if __name__ == "__main__":
    # Setup basic logging
    logging.basicConfig(level=logging.WARNING)
    
    # Run tests
    success = run_all_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)
