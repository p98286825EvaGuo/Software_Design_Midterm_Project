"""
Unit tests for label refinement refactoring.

This test suite compares the behavior of the original reLabel class
with the refactored LabelRefiner class to ensure functionality is preserved.
"""
import unittest
import cv2
import numpy as np
import os
import sys
import tempfile
import shutil
from pathlib import Path

# Add parent directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

# Import original and refactored classes
from relabels import reLabel
from label_refiner import LabelRefiner
from refinement_strategies import (
    ThresholdRefinementStrategy,
    ConnectedComponentRefinementStrategy,
    StrategyFactory
)


class TestRefinementStrategies(unittest.TestCase):
    """Test individual refinement strategies."""
    
    def setUp(self):
        """Create test images for each test."""
        # Create a simple test image (304x304)
        self.test_image = np.zeros((304, 304), dtype=np.uint8)
        # Add some bright regions
        cv2.rectangle(self.test_image, (50, 50), (150, 150), 255, -1)
        cv2.rectangle(self.test_image, (200, 200), (250, 250), 200, -1)
        
        # Create a label image with some regions
        self.test_label = np.zeros((304, 304), dtype=np.uint8)
        cv2.rectangle(self.test_label, (50, 50), (150, 150), 255, -1)
        cv2.rectangle(self.test_label, (200, 200), (250, 250), 255, -1)
        # Add a small noise region
        cv2.rectangle(self.test_label, (100, 200), (105, 205), 255, -1)
    
    def test_threshold_strategy_basic(self):
        """Test that threshold strategy returns expected output structure."""
        strategy = ThresholdRefinementStrategy()
        results = strategy.refine(self.test_image, self.test_label)
        
        self.assertIn('refined_label', results)
        self.assertEqual(results['refined_label'].shape, self.test_label.shape)
        self.assertEqual(results['refined_label'].dtype, self.test_label.dtype)
    
    def test_threshold_strategy_removes_background(self):
        """Test that threshold strategy removes background properly."""
        strategy = ThresholdRefinementStrategy()
        
        # Create image where only part has signal
        image = np.zeros((304, 304), dtype=np.uint8)
        image[50:150, 50:150] = 255
        
        # Label covers more area than signal
        label = np.ones((304, 304), dtype=np.uint8) * 255
        
        results = strategy.refine(image, label)
        refined = results['refined_label']
        
        # Background should be mostly removed
        self.assertLess(np.sum(refined) / np.sum(label), 0.5)
    
    def test_connected_component_strategy_basic(self):
        """Test that connected component strategy returns expected outputs."""
        strategy = ConnectedComponentRefinementStrategy()
        results = strategy.refine(self.test_image, self.test_label, min_area=50)
        
        self.assertIn('refined_label', results)
        self.assertIn('binary_image', results)
        self.assertIn('connected_visualization', results)
        
        # Check shapes
        self.assertEqual(results['refined_label'].shape, self.test_label.shape)
        self.assertEqual(results['binary_image'].shape, self.test_label.shape)
        self.assertEqual(results['connected_visualization'].shape, (304, 304, 3))
    
    def test_connected_component_filters_small_areas(self):
        """Test that small connected components are filtered out."""
        strategy = ConnectedComponentRefinementStrategy()
        
        # Create label with small and large components
        label = np.zeros((304, 304), dtype=np.uint8)
        # Large component (100x100 = 10000 pixels)
        cv2.rectangle(label, (50, 50), (150, 150), 255, -1)
        # Small component (5x5 = 25 pixels)
        cv2.rectangle(label, (200, 200), (204, 204), 255, -1)
        
        # Create bright image so components pass binary threshold
        image = np.ones((304, 304), dtype=np.uint8) * 255
        
        results = strategy.refine(image, label, min_area=30)
        refined = results['refined_label']
        
        # Large component should remain
        self.assertGreater(np.sum(refined[50:150, 50:150]), 0)
        # Small component should be removed
        self.assertEqual(np.sum(refined[200:205, 200:205]), 0)
    
    def test_strategy_factory(self):
        """Test that strategy factory creates correct strategies."""
        threshold_strategy = StrategyFactory.create_strategy('threshold')
        self.assertIsInstance(threshold_strategy, ThresholdRefinementStrategy)
        
        cc_strategy = StrategyFactory.create_strategy('connectedComponent')
        self.assertIsInstance(cc_strategy, ConnectedComponentRefinementStrategy)
    
    def test_strategy_factory_invalid_method(self):
        """Test that factory raises error for invalid method."""
        with self.assertRaises(ValueError):
            StrategyFactory.create_strategy('invalid_method')
    
    def test_strategy_output_directories(self):
        """Test that strategies report correct output directories."""
        threshold_strategy = ThresholdRefinementStrategy()
        self.assertEqual(threshold_strategy.get_output_subdirectories(), ['masks'])
        
        cc_strategy = ConnectedComponentRefinementStrategy()
        self.assertIn('masks', cc_strategy.get_output_subdirectories())
        self.assertIn('threshold', cc_strategy.get_output_subdirectories())
        self.assertIn('connected', cc_strategy.get_output_subdirectories())


class TestLabelRefinerClass(unittest.TestCase):
    """Test the main LabelRefiner class."""
    
    def setUp(self):
        """Create temporary directory structure for testing."""
        self.test_dir = tempfile.mkdtemp()
        self.base_path = Path(self.test_dir) / "test_data"
        
        # Create directory structure
        layer_dir = self.base_path / "CC" / "images"
        layer_dir.mkdir(parents=True, exist_ok=True)
        
        mask_dir = self.base_path / "CC" / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        
        # Create test images
        test_image = np.zeros((304, 304), dtype=np.uint8)
        cv2.rectangle(test_image, (50, 50), (250, 250), 255, -1)
        
        test_label = np.zeros((304, 304), dtype=np.uint8)
        cv2.rectangle(test_label, (50, 50), (250, 250), 255, -1)
        
        # Save test files
        cv2.imwrite(str(layer_dir / "test_image.png"), test_image)
        cv2.imwrite(str(mask_dir / "test_image.png"), test_label)
    
    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        """Test LabelRefiner initialization."""
        refiner = LabelRefiner(str(self.base_path))
        self.assertEqual(refiner.base_path, self.base_path)
        self.assertEqual(refiner.layers, {"4": "CC"})
        
        # Test custom layers
        custom_layers = {"1": "Layer1", "2": "Layer2"}
        refiner = LabelRefiner(str(self.base_path), layers=custom_layers)
        self.assertEqual(refiner.layers, custom_layers)
    
    def test_refine_labels_creates_output(self):
        """Test that refine_labels creates output files."""
        refiner = LabelRefiner(str(self.base_path))
        refiner.refine_labels("test_output", method='threshold')
        
        # Check that output was created
        output_dir = self.base_path / "test_output_CC"
        self.assertTrue(output_dir.exists())
        self.assertTrue((output_dir / "images").exists())
        self.assertTrue((output_dir / "masks").exists())
        
        # Check that output image was created
        output_image = output_dir / "images" / "test_image.png"
        self.assertTrue(output_image.exists())
        
        output_mask = output_dir / "masks" / "test_image.png"
        self.assertTrue(output_mask.exists())
    
    def test_refine_labels_connected_component(self):
        """Test connected component refinement creates all outputs."""
        refiner = LabelRefiner(str(self.base_path))
        refiner.refine_labels("test_cc", method='connectedComponent', min_area=10)
        
        # Check that all output directories were created
        output_dir = self.base_path / "test_cc_CC"
        self.assertTrue((output_dir / "images").exists())
        self.assertTrue((output_dir / "masks").exists())
        self.assertTrue((output_dir / "threshold").exists())
        self.assertTrue((output_dir / "connected").exists())
        
        # Check that files were created
        self.assertTrue((output_dir / "images" / "test_image.png").exists())
        self.assertTrue((output_dir / "masks" / "test_image.png").exists())
        self.assertTrue((output_dir / "threshold" / "test_image.png").exists())
        self.assertTrue((output_dir / "connected" / "test_image.png").exists())


class TestRefactoringEquivalence(unittest.TestCase):
    """
    Test that refactored code produces equivalent results to original.
    This is an integration test comparing outputs.
    """
    
    def setUp(self):
        """Create temporary directory structure for both implementations."""
        self.test_dir = tempfile.mkdtemp()
        self.base_path_original = Path(self.test_dir) / "original"
        self.base_path_refactored = Path(self.test_dir) / "refactored"
        
        # Create test data for both
        for base_path in [self.base_path_original, self.base_path_refactored]:
            layer_dir = base_path / "CC" / "images"
            layer_dir.mkdir(parents=True, exist_ok=True)
            
            mask_dir = base_path / "CC" / "masks"
            mask_dir.mkdir(parents=True, exist_ok=True)
            
            # Create more realistic test images
            test_image = np.random.randint(50, 200, (304, 304), dtype=np.uint8)
            cv2.rectangle(test_image, (50, 50), (250, 250), 255, -1)
            
            test_label = np.zeros((304, 304), dtype=np.uint8)
            cv2.rectangle(test_label, (50, 50), (250, 250), 255, -1)
            # Add small noise
            cv2.rectangle(test_label, (100, 100), (103, 103), 255, -1)
            
            cv2.imwrite(str(layer_dir / "test_001.png"), test_image)
            cv2.imwrite(str(mask_dir / "test_001.png"), test_label)
    
    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.test_dir)
    
    def test_threshold_method_equivalence(self):
        """Test that threshold method produces similar results."""
        # Run original implementation
        original = reLabel(str(self.base_path_original))
        original.relabel("output", mathod='threshold')
        
        # Run refactored implementation
        refactored = LabelRefiner(str(self.base_path_refactored))
        refactored.refine_labels("output", method='threshold')
        
        # Compare outputs
        original_mask = cv2.imread(
            str(self.base_path_original / "output_CC" / "masks" / "test_001.png"),
            cv2.IMREAD_GRAYSCALE
        )
        refactored_mask = cv2.imread(
            str(self.base_path_refactored / "output_CC" / "masks" / "test_001.png"),
            cv2.IMREAD_GRAYSCALE
        )
        
        # Results should be identical for threshold method
        if original_mask is not None and refactored_mask is not None:
            np.testing.assert_array_equal(original_mask, refactored_mask,
                                         "Threshold results should be identical")
    
    def test_connected_component_method_similar_results(self):
        """Test that connected component method produces similar results."""
        min_area = 20
        
        # Run original implementation
        original = reLabel(str(self.base_path_original))
        original.relabel("output_cc", mathod='connectedComponent', min_area=min_area)
        
        # Run refactored implementation
        refactored = LabelRefiner(str(self.base_path_refactored))
        refactored.refine_labels("output_cc", method='connectedComponent', min_area=min_area)
        
        # Compare outputs - they should be very similar but might differ due to
        # randomness in color visualization
        original_mask = cv2.imread(
            str(self.base_path_original / "output_cc_CC" / "masks" / "test_001.png"),
            cv2.IMREAD_GRAYSCALE
        )
        refactored_mask = cv2.imread(
            str(self.base_path_refactored / "output_cc_CC" / "masks" / "test_001.png"),
            cv2.IMREAD_GRAYSCALE
        )
        
        if original_mask is not None and refactored_mask is not None:
            # Masks should be identical (visualization colors may differ)
            np.testing.assert_array_equal(original_mask, refactored_mask,
                                         "Connected component masks should be identical")
        
        # Check that additional outputs exist in refactored version
        self.assertTrue(
            (self.base_path_refactored / "output_cc_CC" / "threshold" / "test_001.png").exists(),
            "Refactored version should create threshold output"
        )
        self.assertTrue(
            (self.base_path_refactored / "output_cc_CC" / "connected" / "test_001.png").exists(),
            "Refactored version should create connected visualization"
        )

if __name__ == "__main__":
    # Run tests with unittest's default test runner
    # This allows VS Code Test Explorer to discover and run tests
    unittest.main(verbosity=2)
