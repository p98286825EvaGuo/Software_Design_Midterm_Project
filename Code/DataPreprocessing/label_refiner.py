"""
Refactored label refinement module using Strategy Design Pattern.

This module provides a cleaner, more maintainable implementation of the 
label refinement functionality from the original reLabel class.
"""
import cv2
import numpy as np
import os
from pathlib import Path
from typing import Dict, Optional
import tools.tools as tools
from refinement_strategies import StrategyFactory, RefinementStrategy


class LabelRefiner:
    """
    A class for refining medical image labels using various processing strategies.
    
    This class handles the post-processing of OCTA (Optical Coherence Tomography 
    Angiography) image labels, particularly for choroidal capillary layers.
    """
    
    # Constants
    IMAGE_SIZE = (304, 304)
    DEFAULT_MIN_AREA = 50
    DEFAULT_LAYERS = {"4": "CC"}
    
    def __init__(self, base_path: str, layers: Optional[Dict[str, str]] = None):
        """
        Initialize the LabelRefiner.
        
        Args:
            base_path: Base directory path containing the data
            layers: Dictionary mapping layer IDs to layer names (e.g., {"4": "CC"})
        """
        self.base_path = Path(base_path)
        self.layers = layers if layers is not None else self.DEFAULT_LAYERS
    
    def refine_labels(
        self,
        output_name: str,
        method: str = 'threshold',
        min_area: int = DEFAULT_MIN_AREA
    ) -> None:
        """
        Refine labels for all layers using the specified method.
        
        Args:
            output_name: Name for the output directory
            method: Refinement method ('threshold' or 'connectedComponent')
            min_area: Minimum area threshold for connected components
        """
        # Create strategy instance
        strategy = StrategyFactory.create_strategy(method)
        
        # Process each layer
        for layer_id, layer_name in self.layers.items():
            print(f"Processing layer: {layer_name} (ID: {layer_id})")
            self._process_layer(output_name, layer_name, strategy, min_area)
    
    def _process_layer(
        self,
        output_name: str,
        layer_name: str,
        strategy: RefinementStrategy,
        min_area: int
    ) -> None:
        """
        Process a single layer with the given strategy.
        
        Args:
            output_name: Name for the output directory
            layer_name: Name of the layer to process
            strategy: Refinement strategy to apply
            min_area: Minimum area threshold for connected components
        """
        # Setup directories
        input_dir, output_dirs = self._setup_directories(
            output_name, layer_name, strategy
        )
        
        # Check if input directory exists
        if not input_dir.exists():
            print(f"Warning: Input directory does not exist: {input_dir}")
            return
        
        # Process all images in the input directory
        image_files = list(input_dir.iterdir())
        print(f"Found {len(image_files)} images to process")
        
        for image_path in image_files:
            if image_path.is_file():
                self._process_single_image(
                    image_path, output_dirs, strategy, min_area
                )
    
    def _setup_directories(
        self,
        output_name: str,
        layer_name: str,
        strategy: RefinementStrategy
    ) -> tuple:
        """
        Setup input and output directories for processing.
        
        Args:
            output_name: Name for the output directory
            layer_name: Name of the layer
            strategy: Refinement strategy (determines required subdirectories)
            
        Returns:
            Tuple of (input_dir, output_dirs_dict)
        """
        # Input directory
        input_dir = self.base_path / layer_name / 'images'
        
        # Output base directory
        output_base = self.base_path / f"{output_name}_{layer_name}"
        
        # Create output directory structure based on strategy requirements
        output_dirs = {
            'images': output_base / 'images',
        }
        
        # Add strategy-specific directories
        for subdir in strategy.get_output_subdirectories():
            output_dirs[subdir] = output_base / subdir
        
        # Also create the legacy output_dir structure for backward compatibility
        # legacy_path format: output_name_layer_name (e.g., "test_output_CC")
        legacy_path = f"{output_name}_{layer_name}" if output_name else layer_name
        legacy_dir = self.base_path / legacy_path
        output_dirs['legacy_masks'] = legacy_dir / 'masks'
        output_dirs['legacy_images'] = legacy_dir / 'images'
        
        # Create all directories
        for dir_path in output_dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"input_dir: {input_dir}")
        print(f"output_dir: {output_base}")
        
        return input_dir, output_dirs
    
    def _process_single_image(
        self,
        image_path: Path,
        output_dirs: Dict[str, Path],
        strategy: RefinementStrategy,
        min_area: int
    ) -> None:
        """
        Process a single image and its corresponding label.
        
        Args:
            image_path: Path to the image file
            output_dirs: Dictionary of output directory paths
            strategy: Refinement strategy to apply
            min_area: Minimum area threshold for connected components
        """
        image_name = image_path.name
        
        # Load and preprocess image
        image = self._load_and_resize_image(str(image_path))
        if image is None:
            print(f"Warning: Could not load image: {image_name}")
            return
        
        # Load corresponding label
        label_path = str(image_path).replace('images', 'masks')
        label = self._load_and_resize_image(label_path)
        if label is None:
            print(f"Warning: Could not load label: {label_path}")
            return
        
        # Apply refinement strategy
        results = strategy.refine(image, label, min_area=min_area)
        
        # Save results
        self._save_results(image_name, image, results, output_dirs)
    
    def _load_and_resize_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Load an image and resize it to the standard size.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Resized grayscale image or None if loading failed
        """
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        return cv2.resize(image, self.IMAGE_SIZE)
    
    def _save_results(
        self,
        image_name: str,
        image: np.ndarray,
        results: Dict[str, np.ndarray],
        output_dirs: Dict[str, Path]
    ) -> None:
        """
        Save processing results to appropriate directories.
        
        Args:
            image_name: Name of the image file
            image: Original image
            results: Dictionary of result images from strategy
            output_dirs: Dictionary of output directory paths
        """
        # Save original image
        cv2.imwrite(str(output_dirs['images'] / image_name), image)
        
        # Save refined label
        if 'refined_label' in results:
            # Save to both locations for backward compatibility
            cv2.imwrite(str(output_dirs['masks'] / image_name), results['refined_label'])
            cv2.imwrite(str(output_dirs['legacy_masks'] / image_name), results['refined_label'])
        
        # Save binary threshold image if available
        if 'binary_image' in results:
            cv2.imwrite(str(output_dirs['threshold'] / image_name), results['binary_image'])
        
        # Save connected component visualization if available
        if 'connected_visualization' in results:
            cv2.imwrite(str(output_dirs['connected'] / image_name), results['connected_visualization'])


def main():
    """Main function for testing and demonstration."""
    date = '20250520'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_" + date
    PATH_BASE = PATH + "/" + disease + "_" + date
    
    # Create LabelRefiner instance
    refiner = LabelRefiner(PATH_BASE)
    
    # Test with different min_area values
    min_area = 0
    output_name = FILE + f'_connectedComponent_{min_area}'
    refiner.refine_labels(output_name, method='connectedComponent', min_area=min_area)
    
    # Uncomment to test other configurations
    # min_area = 50
    # output_name = FILE + f'_connectedComponent_{min_area}'
    # refiner.refine_labels(output_name, method='connectedComponent', min_area=min_area)
    
    # Test threshold method
    # refiner.refine_labels(FILE + '_threshold', method='threshold')


if __name__ == "__main__":
    main()
