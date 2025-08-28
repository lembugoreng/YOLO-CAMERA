#!/usr/bin/env python3
"""
Training script for fine-tuning ReID model with custom data
Collects person crops from YOLO detections and trains the model
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import logging
from pathlib import Path
import json
from datetime import datetime

# Add current directory to path for imports
import sys
sys.path.append(str(Path(__file__).parent))

from person_detector import PersonDetector
from person_reid import PersonReID
from config import PERSON_CROP_SIZE, REID_EMBEDDING_DIM

logger = logging.getLogger(__name__)


class PersonCropDataset(Dataset):
    """Dataset for person crops collected from YOLO detections"""
    
    def __init__(self, data_dir, transform=None):
        """
        Initialize dataset
        
        Args:
            data_dir: Directory containing person crops organized by person ID
            transform: Image transformations
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.person_ids = []
        
        # Scan data directory for person crops
        self._load_samples()
    
    def _load_samples(self):
        """Load all samples from the data directory"""
        person_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        
        for person_dir in person_dirs:
            person_id = int(person_dir.name)
            crop_files = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.png"))
            
            for crop_file in crop_files:
                self.samples.append(str(crop_file))
                self.person_ids.append(person_id)
        
        logger.info(f"Loaded {len(self.samples)} samples for {len(set(self.person_ids))} persons")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.samples[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to standard size
        image = cv2.resize(image, PERSON_CROP_SIZE)
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        person_id = self.person_ids[idx]
        return image, person_id


def collect_training_data(video_source, output_dir, min_detections=10):
    """
    Collect training data from video source using YOLO detection
    
    Args:
        video_source: Video file path or camera index
        output_dir: Directory to save person crops
        min_detections: Minimum detections per person to save
    """
    logger.info(f"Collecting training data from {video_source}")
    
    # Initialize detector
    detector = PersonDetector()
    
    # Initialize video capture
    if isinstance(video_source, str) and os.path.exists(video_source):
        cap = cv2.VideoCapture(video_source)
    else:
        cap = cv2.VideoCapture(int(video_source))
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Track detected persons
    person_tracks = {}  # person_id -> [crops, bboxes]
    next_person_id = 1
    
    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if frame_count % 30 != 0:  # Process every 30th frame
                continue
            
            # Detect persons
            detections = detector.detect_persons(frame)
            
            for detection in detections:
                crop = detection['crop']
                bbox = detection['bbox']
                confidence = detection['confidence']
                
                # Simple tracking: assign new ID if no match found
                person_id = None
                for pid, track_data in person_tracks.items():
                    crops, bboxes = track_data
                    # Check if this detection is close to existing tracks
                    for existing_bbox in bboxes:
                        if _bbox_overlap(bbox, existing_bbox) > 0.3:
                            person_id = pid
                            break
                    if person_id:
                        break
                
                if person_id is None:
                    person_id = next_person_id
                    next_person_id += 1
                    person_tracks[person_id] = [[], []]
                
                # Add to tracking
                person_tracks[person_id][0].append(crop)
                person_tracks[person_id][1].append(bbox)
                
                # Save crop if we have enough detections
                if len(person_tracks[person_id][0]) >= min_detections:
                    person_dir = output_path / str(person_id)
                    person_dir.mkdir(exist_ok=True)
                    
                    crop_filename = f"crop_{len(person_tracks[person_id][0]):03d}.jpg"
                    crop_path = person_dir / crop_filename
                    cv2.imwrite(str(crop_path), crop)
            
            # Display progress
            if frame_count % 300 == 0:
                logger.info(f"Processed {frame_count} frames, tracking {len(person_tracks)} persons")
    
    except KeyboardInterrupt:
        logger.info("Data collection interrupted by user")
    finally:
        cap.release()
    
    # Save metadata
    metadata = {
        'total_persons': len(person_tracks),
        'collection_date': datetime.now().isoformat(),
        'video_source': str(video_source),
        'person_details': {}
    }
    
    for person_id, (crops, bboxes) in person_tracks.items():
        metadata['person_details'][str(person_id)] = {
            'total_crops': len(crops),
            'bboxes': bboxes
        }
    
    with open(output_path / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Training data collection completed. Saved {len(person_tracks)} persons to {output_dir}")


def _bbox_overlap(bbox1, bbox2):
    """Calculate IoU between two bounding boxes"""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def train_model(data_dir, output_model_path, epochs=50, batch_size=32, learning_rate=0.001):
    """
    Train/fine-tune the ReID model with collected data
    
    Args:
        data_dir: Directory containing training data
        output_model_path: Path to save trained model
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate for optimization
    """
    logger.info(f"Starting model training with data from {data_dir}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load dataset
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = PersonCropDataset(data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    
    # Initialize model
    reid_model = PersonReID()
    model = reid_model.model.to(device)
    
    # Setup training
    num_classes = len(set(dataset.person_ids))
    logger.info(f"Training for {num_classes} person classes")
    
    # Add classification head if not present
    if not hasattr(model, 'classifier'):
        model.classifier = nn.Linear(REID_EMBEDDING_DIM, num_classes)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            if hasattr(model, 'classifier'):
                features = model.featuremaps(images)
                features = torch.mean(features, dim=[2, 3])
                outputs = model.classifier(features)
            else:
                outputs = model(images)
            
            # Calculate loss
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        # Epoch summary
        accuracy = 100.0 * correct / total
        avg_loss = total_loss / len(dataloader)
        logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
        
        scheduler.step()
    
    # Save trained model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epochs': epochs,
        'num_classes': num_classes,
        'training_date': datetime.now().isoformat()
    }, output_model_path)
    
    logger.info(f"Training completed. Model saved to {output_model_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ReID model with custom data')
    parser.add_argument('--mode', choices=['collect', 'train'], required=True,
                       help='Mode: collect training data or train model')
    parser.add_argument('--source', type=str, default='0',
                       help='Video source (file path or camera index)')
    parser.add_argument('--data-dir', type=str, default='training_data',
                       help='Directory for training data')
    parser.add_argument('--model-path', type=str, default='trained_reid_model.pth',
                       help='Path to save trained model')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    if args.mode == 'collect':
        collect_training_data(args.source, args.data_dir)
    elif args.mode == 'train':
        train_model(args.data_dir, args.model_path, epochs=args.epochs)
