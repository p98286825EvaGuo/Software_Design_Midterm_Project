"""
Refinement strategies for label post-processing using Strategy Design Pattern.
"""
import cv2
import numpy as np
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple


class RefinementStrategy(ABC):
    """Abstract base class for label refinement strategies."""
    
    @abstractmethod
    def refine(self, image: np.ndarray, label: np.ndarray, **kwargs) -> dict:
        """
        Refine the label based on the image.
        
        Args:
            image: Input grayscale image
            label: Input label/mask image
            **kwargs: Additional parameters for the strategy
            
        Returns:
            Dictionary containing refined label and additional outputs
        """
        pass
    
    @abstractmethod
    def get_output_subdirectories(self) -> list:
        """
        Return list of subdirectory names this strategy needs.
        
        Returns:
            List of directory names (e.g., ['masks', 'visualizations'])
        """
        pass


class ThresholdRefinementStrategy(RefinementStrategy):
    """Refinement strategy using Otsu thresholding."""
    
    # Constants for image processing
    GAUSSIAN_KERNEL_SIZE = (3, 3)
    GAUSSIAN_SIGMA = 0
    
    def refine(self, image: np.ndarray, label: np.ndarray, **kwargs) -> dict:
        """
        Apply Otsu threshold to refine the label.
        
        Args:
            image: Input grayscale image
            label: Input label/mask image
            **kwargs: Not used for this strategy
            
        Returns:
            Dictionary with 'refined_label' key
        """
        refined_label = self._apply_otsu_threshold(image, label)
        return {'refined_label': refined_label}
    
    def _apply_otsu_threshold(self, image: np.ndarray, label: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian blur and Otsu threshold, then mask the label.
        
        Args:
            image: Input grayscale image
            label: Input label/mask image
            
        Returns:
            Refined label with background removed
        """
        blur = cv2.GaussianBlur(image, self.GAUSSIAN_KERNEL_SIZE, self.GAUSSIAN_SIGMA)
        _, binary_image = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        refined_label = label.copy()
        refined_label[binary_image == 0] = 0
        return refined_label
    
    def get_output_subdirectories(self) -> list:
        """Returns subdirectories needed for threshold strategy."""
        return ['masks']


class ConnectedComponentRefinementStrategy(RefinementStrategy):
    """Refinement strategy using connected component analysis."""
    
    # Constants for image processing
    BILATERAL_FILTER_D = 3
    BILATERAL_FILTER_SIGMA_COLOR = 10
    BILATERAL_FILTER_SIGMA_SPACE = 10
    CLAHE_CLIP_LIMIT = 1.5
    CLAHE_TILE_GRID_SIZE = (8, 8)
    CONNECTIVITY = 8
    
    def refine(self, image: np.ndarray, label: np.ndarray, **kwargs) -> dict:
        """
        Apply connected component analysis to refine the label.
        
        Args:
            image: Input grayscale image
            label: Input label/mask image
            **kwargs: Should contain 'min_area' parameter
            
        Returns:
            Dictionary with 'refined_label', 'binary_image', and 'connected_visualization'
        """
        min_area = kwargs.get('min_area', 50)
        
        # Preprocess image
        binary_image = self._preprocess_image(image)
        
        # Apply mask to label
        masked_label = self._apply_binary_mask(label, binary_image)
        
        # Perform connected component analysis
        refined_label, visualization = self._analyze_connected_components(
            masked_label, min_area
        )
        
        return {
            'refined_label': refined_label,
            'binary_image': binary_image,
            'connected_visualization': visualization
        }
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply bilateral filter, CLAHE, and Otsu threshold.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Binary image after preprocessing
        """
        # Apply bilateral filter for edge-preserving smoothing
        blur = cv2.bilateralFilter(
            image,
            self.BILATERAL_FILTER_D,
            self.BILATERAL_FILTER_SIGMA_COLOR,
            self.BILATERAL_FILTER_SIGMA_SPACE
        )
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(
            clipLimit=self.CLAHE_CLIP_LIMIT,
            tileGridSize=self.CLAHE_TILE_GRID_SIZE
        )
        blur = clahe.apply(blur)
        
        # Apply Otsu threshold
        _, binary_image = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        return binary_image
    
    def _apply_binary_mask(self, label: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """
        Apply binary mask to label.
        
        Args:
            label: Input label image
            binary_mask: Binary mask to apply
            
        Returns:
            Masked label
        """
        masked_label = label.copy()
        masked_label[binary_mask == 0] = 0
        return masked_label
    
    def _analyze_connected_components(
        self, label: np.ndarray, min_area: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Analyze connected components and filter by area.
        
        Args:
            label: Input label image
            min_area: Minimum area threshold for components
            
        Returns:
            Tuple of (refined_label, color_visualization)
        """
        # Perform connected component analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            label, connectivity=self.CONNECTIVITY
        )
        
        # Extract areas
        areas = stats[:, cv2.CC_STAT_AREA]
        
        # Create output images
        refined_label = label.copy()
        color_visualization = np.zeros(
            (labels.shape[0], labels.shape[1], 3), dtype=np.uint8
        )
        
        # Process each connected component (skip background at index 0)
        for i in range(1, num_labels):
            # Assign random color for visualization
            color = [np.random.randint(0, 255) for _ in range(3)]
            color_visualization[labels == i] = color
            
            # Remove small components
            if areas[i] < min_area:
                refined_label[labels == i] = 0
        
        return refined_label, color_visualization
    
    def get_output_subdirectories(self) -> list:
        """Returns subdirectories needed for connected component strategy."""
        return ['masks', 'threshold', 'connected']


class StrategyFactory:
    """Factory class to create refinement strategies."""
    
    _strategies = {
        'threshold': ThresholdRefinementStrategy,
        'connectedComponent': ConnectedComponentRefinementStrategy,
    }
    
    @classmethod
    def create_strategy(cls, method: str) -> RefinementStrategy:
        """
        Create a refinement strategy based on method name.
        
        Args:
            method: Name of the refinement method
            
        Returns:
            Instance of the corresponding strategy
            
        Raises:
            ValueError: If method is not recognized
        """
        strategy_class = cls._strategies.get(method)
        if strategy_class is None:
            available = ', '.join(cls._strategies.keys())
            raise ValueError(
                f"Unknown refinement method: '{method}'. "
                f"Available methods: {available}"
            )
        return strategy_class()
    
    @classmethod
    def get_available_methods(cls) -> list:
        """Return list of available refinement methods."""
        return list(cls._strategies.keys())
