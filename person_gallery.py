"""
Person Gallery Management Module
Manages a database of known person embeddings and IDs
"""

import numpy as np
import json
import os
import pickle
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import time
from pathlib import Path

from config import (
    GALLERY_DIR, MAX_GALLERY_SIZE, EMBEDDING_SAVE_FORMAT,
    COSINE_SIMILARITY_THRESHOLD, EUCLIDEAN_DISTANCE_THRESHOLD
)

logger = logging.getLogger(__name__)


class PersonGallery:
    """Manages a gallery of known person embeddings and metadata"""
    
    def __init__(self, gallery_path: str = None, max_size: int = None):
        """
        Initialize the person gallery
        
        Args:
            gallery_path: Path to store gallery data
            max_size: Maximum number of persons in gallery
        """
        self.gallery_path = Path(gallery_path or GALLERY_DIR)
        self.max_size = max_size or MAX_GALLERY_SIZE
        
        # Gallery data structure
        self.persons = {}  # person_id -> PersonInfo
        self.embeddings = []  # List of embedding vectors
        self.next_person_id = 1
        
        # Statistics
        self.total_detections = 0
        self.total_matches = 0
        self.last_update = time.time()
        
        # Load existing gallery if available
        self._load_gallery()
    
    def _load_gallery(self):
        """Load existing gallery from disk"""
        try:
            gallery_file = self.gallery_path / "gallery.pkl"
            metadata_file = self.gallery_path / "metadata.json"
            
            if gallery_file.exists() and metadata_file.exists():
                logger.info("Loading existing gallery...")
                
                # Load embeddings
                with open(gallery_file, 'rb') as f:
                    self.embeddings = pickle.load(f)
                
                # Load metadata
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    self.persons = metadata.get('persons', {})
                    self.next_person_id = metadata.get('next_person_id', 1)
                    self.total_detections = metadata.get('total_detections', 0)
                    self.total_matches = metadata.get('total_matches', 0)
                
                logger.info(f"Loaded gallery with {len(self.persons)} persons")
                
        except Exception as e:
            logger.warning(f"Could not load existing gallery: {e}")
            logger.info("Starting with empty gallery")
    
    def _save_gallery(self):
        """Save gallery to disk"""
        try:
            self.gallery_path.mkdir(exist_ok=True)
            
            # Save embeddings
            gallery_file = self.gallery_path / "gallery.pkl"
            with open(gallery_file, 'wb') as f:
                pickle.dump(self.embeddings, f)
            
            # Save metadata
            metadata_file = self.gallery_path / "metadata.json"
            metadata = {
                'persons': self.persons,
                'next_person_id': self.next_person_id,
                'total_detections': self.total_detections,
                'total_matches': self.total_matches,
                'last_updated': datetime.now().isoformat()
            }
            
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
                
            logger.debug("Gallery saved successfully")
            
        except Exception as e:
            logger.error(f"Failed to save gallery: {e}")
    
    def add_person(self, embedding: np.ndarray, crop: np.ndarray = None, 
                   metadata: Dict = None) -> int:
        """
        Add a new person to the gallery
        
        Args:
            embedding: Person embedding vector
            crop: Person crop image (optional)
            metadata: Additional metadata (optional)
            
        Returns:
            Assigned person ID
        """
        if embedding is None:
            logger.error("Cannot add person with None embedding")
            return -1
        
        # Check if gallery is full
        if len(self.persons) >= self.max_size:
            logger.warning("Gallery is full, removing oldest person")
            self._remove_oldest_person()
        
        # Generate new person ID
        person_id = self.next_person_id
        self.next_person_id += 1
        
        # Create person info
        person_info = PersonInfo(
            person_id=person_id,
            embedding=embedding,
            crop=crop,
            metadata=metadata or {},
            first_seen=datetime.now(),
            last_seen=datetime.now()
        )
        
        # Add to gallery
        self.persons[person_id] = person_info
        self.embeddings.append(embedding)
        
        # Save gallery
        self._save_gallery()
        
        logger.info(f"Added new person with ID {person_id}")
        return person_id
    
    def update_person(self, person_id: int, embedding: np.ndarray = None, 
                     crop: np.ndarray = None, metadata: Dict = None):
        """
        Update an existing person in the gallery
        
        Args:
            person_id: ID of person to update
            embedding: New embedding vector (optional)
            crop: New crop image (optional)
            metadata: New metadata (optional)
        """
        if person_id not in self.persons:
            logger.warning(f"Person ID {person_id} not found in gallery")
            return
        
        person_info = self.persons[person_id]
        
        # Update fields
        if embedding is not None:
            # Update embedding in the list
            person_idx = list(self.persons.keys()).index(person_id)
            self.embeddings[person_idx] = embedding
            person_info.embedding = embedding
        
        if crop is not None:
            person_info.crop = crop
        
        if metadata is not None:
            person_info.metadata.update(metadata)
        
        # Update last seen time
        person_info.last_seen = datetime.now()
        person_info.detection_count += 1
        
        # Save gallery
        self._save_gallery()
        
        logger.debug(f"Updated person {person_id}")
    
    def find_person(self, query_embedding: np.ndarray, 
                   threshold: float = None) -> Tuple[Optional[int], float]:
        """
        Find a person in the gallery based on embedding similarity
        
        Args:
            query_embedding: Query embedding to match
            threshold: Similarity threshold (uses default if None)
            
        Returns:
            Tuple of (person_id, similarity_score) or (None, 0.0) if no match
        """
        if not self.embeddings:
            return None, 0.0
        
        threshold = threshold or COSINE_SIMILARITY_THRESHOLD
        
        # Find best match using cosine similarity
        best_score = -1.0
        best_person_id = None
        
        for person_id, person_info in self.persons.items():
            if person_info.embedding is None:
                continue
            
            # Calculate cosine similarity
            similarity = self._cosine_similarity(query_embedding, person_info.embedding)
            
            if similarity > best_score and similarity >= threshold:
                best_score = similarity
                best_person_id = person_id
        
        if best_person_id is not None:
            self.total_matches += 1
            # Update last seen time
            self.persons[best_person_id].last_seen = datetime.now()
            self.persons[best_person_id].detection_count += 1
        
        return best_person_id, best_score
    
    def _cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        try:
            emb1_norm = emb1 / (np.linalg.norm(emb1) + 1e-8)
            emb2_norm = emb2 / (np.linalg.norm(emb2) + 1e-8)
            
            similarity = np.dot(emb1_norm, emb2_norm)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    def _remove_oldest_person(self):
        """Remove the oldest person from the gallery"""
        if not self.persons:
            return
        
        # Find oldest person based on last seen time
        oldest_person_id = min(
            self.persons.keys(),
            key=lambda pid: self.persons[pid].last_seen
        )
        
        # Remove from persons dict
        removed_person = self.persons.pop(oldest_person_id)
        
        # Remove from embeddings list
        try:
            person_idx = list(self.persons.keys()).index(oldest_person_id)
            self.embeddings.pop(person_idx)
        except ValueError:
            # If not found, remove the first embedding
            if self.embeddings:
                self.embeddings.pop(0)
        
        logger.info(f"Removed oldest person {oldest_person_id} from gallery")
    
    def get_person_info(self, person_id: int) -> Optional['PersonInfo']:
        """Get information about a specific person"""
        return self.persons.get(person_id)
    
    def get_all_persons(self) -> Dict[int, 'PersonInfo']:
        """Get all persons in the gallery"""
        return self.persons.copy()
    
    def get_gallery_stats(self) -> Dict:
        """Get gallery statistics"""
        return {
            'total_persons': len(self.persons),
            'total_detections': self.total_detections,
            'total_matches': self.total_matches,
            'max_size': self.max_size,
            'last_update': self.last_update,
            'next_person_id': self.next_person_id
        }
    
    def clear_gallery(self):
        """Clear all persons from the gallery"""
        self.persons.clear()
        self.embeddings.clear()
        self.next_person_id = 1
        self.total_detections = 0
        self.total_matches = 0
        self._save_gallery()
        logger.info("Gallery cleared")
    
    def __len__(self) -> int:
        """Return number of persons in gallery"""
        return len(self.persons)


class PersonInfo:
    """Information about a person in the gallery"""
    
    def __init__(self, person_id: int, embedding: np.ndarray, 
                 crop: np.ndarray = None, metadata: Dict = None,
                 first_seen: datetime = None, last_seen: datetime = None):
        """
        Initialize person information
        
        Args:
            person_id: Unique identifier for the person
            embedding: Person embedding vector
            crop: Person crop image
            metadata: Additional metadata
            first_seen: When person was first detected
            last_seen: When person was last detected
        """
        self.person_id = person_id
        self.embedding = embedding
        self.crop = crop
        self.metadata = metadata or {}
        self.first_seen = first_seen or datetime.now()
        self.last_seen = last_seen or datetime.now()
        self.detection_count = 1
        
        # Tracking information
        self.tracks = []  # List of detection timestamps and locations
        self.avg_confidence = 0.0
    
    def add_detection(self, timestamp: datetime, bbox: Tuple[int, int, int, int] = None,
                     confidence: float = 0.0):
        """Add a new detection for this person"""
        self.last_seen = timestamp
        self.detection_count += 1
        
        if bbox:
            self.tracks.append({
                'timestamp': timestamp,
                'bbox': bbox,
                'confidence': confidence
            })
        
        # Update average confidence
        if confidence > 0:
            total_conf = self.avg_confidence * (self.detection_count - 1) + confidence
            self.avg_confidence = total_conf / self.detection_count
    
    def get_detection_frequency(self) -> float:
        """Get detection frequency (detections per minute)"""
        if len(self.tracks) < 2:
            return 0.0
        
        time_span = (self.last_seen - self.first_seen).total_seconds() / 60.0
        if time_span > 0:
            return self.detection_count / time_span
        return 0.0
    
    def to_dict(self) -> Dict:
        """Convert person info to dictionary"""
        return {
            'person_id': self.person_id,
            'first_seen': self.first_seen.isoformat(),
            'last_seen': self.last_seen.isoformat(),
            'detection_count': self.detection_count,
            'avg_confidence': self.avg_confidence,
            'detection_frequency': self.get_detection_frequency(),
            'metadata': self.metadata
        }
