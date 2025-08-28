"""
Person Re-Identification Module
Generates embedding vectors for person crops using pre-trained models
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import logging
from typing import List, Optional, Tuple
import time
import os

from config import (
    REID_MODEL, REID_EMBEDDING_DIM, REID_DEVICE, PERSON_CROP_SIZE
)

logger = logging.getLogger(__name__)


class PersonReID:
    """Person Re-Identification model for generating embedding vectors"""
    
    def __init__(self, model_name: str = None, device: str = None):
        """
        Initialize the ReID model
        
        Args:
            model_name: Name of the ReID model to use
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.model_name = model_name or REID_MODEL
        self.device = device or REID_DEVICE
        
        # Set device dynamically based on availability
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
            logger.warning("CUDA not available, falling back to CPU")
        
        self.model = None
        self.transform = None
        self.embedding_dim = REID_EMBEDDING_DIM
        
        self._load_model()
        self._setup_transforms()
    
    def _load_model(self):
        """Load the ReID model"""
        try:
            logger.info(f"Loading ReID model: {self.model_name} on {self.device}")
            
            # Load the real OSNet model
            self.model = self._load_osnet_model()
            
            if self.model is not None:
                self.model.to(self.device)
                self.model.eval()
                logger.info(f"OSNet ReID model loaded successfully on {self.device}")
            else:
                logger.warning("OSNet model failed to load, using placeholder for development")
                self.model = self._create_placeholder_model()
                
        except Exception as e:
            logger.error(f"Failed to load ReID model: {e}")
            # Create a placeholder model for development
            self.model = self._create_placeholder_model()
            logger.info("Using placeholder ReID model")
    
    def _load_osnet_model(self):
        """
        Load OSNet model using torchreid
        """
        try:
            import torchreid
            
            # Build the model with pre-trained weights
            model = torchreid.models.build_model(
                name=self.model_name,
                num_classes=751,  # Market-1501 dataset classes
                loss='softmax',
                pretrained=True,
                use_gpu=(self.device == 'cuda')
            )
            
            logger.info(f"OSNet model loaded successfully: {self.model_name}")
            return model
            
        except ImportError:
            logger.error("torchreid not installed. Install with: pip install torchreid")
            return None
        except Exception as e:
            logger.error(f"Failed to load OSNet model: {e}")
            return None
    
    def _create_placeholder_model(self):
        """Create a placeholder model for development/testing"""
        class PlaceholderReID(nn.Module):
            def __init__(self, embedding_dim=512):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, 3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                    nn.Linear(64, embedding_dim)
                )
            
            def forward(self, x):
                return self.features(x)
        
        return PlaceholderReID(self.embedding_dim)
    
    def _setup_transforms(self):
        """Setup image transformations for the ReID model"""
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(PERSON_CROP_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def generate_embedding(self, person_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate embedding vector for a person crop
        
        Args:
            person_crop: Person crop image as numpy array
            
        Returns:
            Embedding vector as numpy array or None if failed
        """
        if self.model is None:
            logger.error("ReID model not loaded")
            return None
        
        try:
            # Preprocess the image
            processed_image = self._preprocess_image(person_crop)
            
            if processed_image is None:
                return None
            
            # Generate embedding
            with torch.no_grad():
                if hasattr(self.model, 'classifier'):
                    # OSNet model - extract features before classifier
                    features = self.model.featuremaps(processed_image)
                    # Global average pooling
                    embedding = torch.mean(features, dim=[2, 3])  # Average over spatial dimensions
                else:
                    # Placeholder model or other architecture
                    embedding = self.model(processed_image)
                
                embedding = embedding.cpu().numpy().flatten()
                
                # Normalize embedding to unit length
                embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
                
                return embedding
                
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None
    
    def generate_embeddings_batch(self, person_crops: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        """
        Generate embeddings for multiple person crops in batch
        
        Args:
            person_crops: List of person crop images
            
        Returns:
            List of embedding vectors
        """
        if not person_crops:
            return []
        
        embeddings = []
        
        for crop in person_crops:
            embedding = self.generate_embedding(crop)
            embeddings.append(embedding)
        
        return embeddings
    
    def _preprocess_image(self, image: np.ndarray) -> Optional[torch.Tensor]:
        """
        Preprocess image for the ReID model
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image as torch tensor
        """
        try:
            # Ensure image is in RGB format
            if len(image.shape) == 3 and image.shape[2] == 3:
                # BGR to RGB conversion (OpenCV uses BGR)
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            # Apply transformations
            processed = self.transform(image_rgb)
            
            # Add batch dimension
            processed = processed.unsqueeze(0)
            
            # Move to device
            processed = processed.to(self.device)
            
            return processed
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            return None
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors"""
        return self.embedding_dim
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        if hasattr(self, 'model') and self.model is not None:
            del self.model


class EmbeddingMatcher:
    """Utility class for comparing embedding vectors"""
    
    @staticmethod
    def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score between 0 and 1
        """
        try:
            # Ensure embeddings are 1D
            emb1 = embedding1.flatten()
            emb2 = embedding2.flatten()
            
            # Calculate cosine similarity
            dot_product = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    @staticmethod
    def euclidean_distance(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Euclidean distance (lower is more similar)
        """
        try:
            # Ensure embeddings are 1D
            emb1 = embedding1.flatten()
            emb2 = embedding2.flatten()
            
            # Calculate Euclidean distance
            distance = np.linalg.norm(emb1 - emb2)
            return float(distance)
            
        except Exception as e:
            logger.error(f"Error calculating Euclidean distance: {e}")
            return float('inf')
    
    @staticmethod
    def find_best_match(query_embedding: np.ndarray, gallery_embeddings: List[np.ndarray],
                       threshold: float = 0.8, use_cosine: bool = True) -> Tuple[int, float]:
        """
        Find the best matching embedding in the gallery
        
        Args:
            query_embedding: Query embedding to match
            gallery_embeddings: List of gallery embeddings
            threshold: Similarity threshold for matching
            use_cosine: Whether to use cosine similarity (True) or Euclidean distance (False)
            
        Returns:
            Tuple of (best_match_index, similarity_score) or (-1, 0.0) if no match
        """
        if not gallery_embeddings:
            return -1, 0.0
        
        best_score = -1.0 if use_cosine else float('inf')
        best_index = -1
        
        for i, gallery_embedding in enumerate(gallery_embeddings):
            if gallery_embedding is None:
                continue
            
            if use_cosine:
                score = EmbeddingMatcher.cosine_similarity(query_embedding, gallery_embedding)
                if score > best_score and score >= threshold:
                    best_score = score
                    best_index = i
            else:
                distance = EmbeddingMatcher.euclidean_distance(query_embedding, gallery_embedding)
                if distance < best_score and distance <= threshold:
                    best_score = distance
                    best_index = i
        
        if best_index == -1:
            return -1, 0.0
        
        return best_index, best_score
