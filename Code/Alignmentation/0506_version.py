import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from tools import get_patient_data
import pandas as pd
import math

### 變成不用反轉像素，相對要修改找中央凹的評分函數，目前表現不好 ->待改

def extract_roi(image, center, size):
    """Extract ROI with specified center"""
    h, w = image.shape[:2]
    x1 = max(0, center[0] - size//2)
    y1 = max(0, center[1] - size//2)
    x2 = min(w, center[0] + size//2)
    y2 = min(h, center[1] + size//2)
    
    # Padding if exceeds boundaries
    roi = np.zeros((size, size), dtype=image.dtype)
    roi_x1 = max(0, size//2 - center[0])
    roi_y1 = max(0, size//2 - center[1])
    roi_x2 = roi_x1 + (x2 - x1)
    roi_y2 = roi_y1 + (y2 - y1)
    
    roi[roi_y1:roi_y2, roi_x1:roi_x2] = image[y1:y2, x1:x2]
    return roi

def pointMatch_direct(pre_img, post_img, pre_center, method=cv2.TM_CCOEFF_NORMED):
    """
    使用模板匹配進行影像對位
    
    參數:
        pre_img: 治療前影像
        post_img: 治療後影像
        pre_center: 治療前影像的中心點
        method: 模板匹配方法
        
    返回:
        shift_x, shift_y: 位移量
    """
    h, w = pre_img.shape
    
    # 使用中心點周圍的區域作為模板
    template_size = min(w, h) // 2  # 使用一半的影像大小作為模板
    x_start = max(0, pre_center[0] - template_size // 2)
    y_start = max(0, pre_center[1] - template_size // 2)
    x_end = min(w, x_start + template_size)
    y_end = min(h, y_start + template_size)
    
    template = pre_img[y_start:y_end, x_start:x_end]
    template_h, template_w = template.shape
    
    # 確保模板大小合理
    if template_w < 10 or template_h < 10:
        return 0, 0
    
    # 在治療後影像中搜尋模板
    res = cv2.matchTemplate(post_img, template, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    
    # 根據匹配方法確定最佳位置
    if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
        top_left = min_loc
    else:
        top_left = max_loc
    
    # 計算中心點的位移
    matched_center = (top_left[0] + template_w // 2, top_left[1] + template_h // 2)
    template_center = (x_start + template_w // 2, y_start + template_h // 2)
    
    shift_x = matched_center[0] - template_center[0]
    shift_y = matched_center[1] - template_center[1]
    
    return shift_x, shift_y

def process_scp_with_visualization(pre_img_path, post_img_path, output_dir):
    """
    Process SCP images and generate visualization results for each step
    """
    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    method_used = None  # 新增紀錄方法變數

    try:
        # Read images
        pre_img = cv2.imread(pre_img_path, cv2.IMREAD_GRAYSCALE)
        post_img = cv2.imread(post_img_path, cv2.IMREAD_GRAYSCALE)
        
        # Check if images are correctly loaded
        if pre_img is None or post_img is None:
            print("Error: Cannot read images. Please check if paths are correct.")
            return None
        
        # Save original images
        cv2.imwrite(os.path.join(output_dir, '01_original_pre.png'), pre_img)
        cv2.imwrite(os.path.join(output_dir, '01_original_post.png'), post_img)
        
        # Step 1: CLAHE enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        pre_clahe = clahe.apply(pre_img)
        post_clahe = clahe.apply(post_img)
        cv2.imwrite(os.path.join(output_dir, '02_clahe_pre.png'), pre_clahe)
        cv2.imwrite(os.path.join(output_dir, '02_clahe_post.png'), post_clahe)
        
        # Step 2: Binary threshold for vessel detection
        _, pre_binary = cv2.threshold(pre_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, post_binary = cv2.threshold(post_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cv2.imwrite(os.path.join(output_dir, '03_binary_pre.png'), pre_binary)
        cv2.imwrite(os.path.join(output_dir, '03_binary_post.png'), post_binary)
        
        # Step 3.5: Remove small vessel noise (before finding fovea)
        def remove_small_vessel_noise(binary_img, min_area=5):
            """Remove small vessel noise"""
            # Find connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_img, connectivity=8)
            
            # Create output image (all black)
            filtered_img = np.zeros_like(binary_img)
            
            # Process from label 1 (label 0 is background)
            for i in range(1, num_labels):
                # Get area of current connected component
                area = stats[i, cv2.CC_STAT_AREA]
                
                # Keep region if area >= threshold
                if area >= min_area:
                    filtered_img[labels == i] = 255
            
            return filtered_img
        
        # Remove small vessel noise first
        pre_binary_filtered = remove_small_vessel_noise(pre_binary, min_area=5)
        post_binary_filtered = remove_small_vessel_noise(post_binary, min_area=5)
        
        # Save filtered binary images
        cv2.imwrite(os.path.join(output_dir, '03_binary_filtered_pre.png'), pre_binary_filtered)
        cv2.imwrite(os.path.join(output_dir, '03_binary_filtered_post.png'), post_binary_filtered)
        
        # Step 3: Multi-scale vessel density map (for fovea detection)
        kernel_sizes = [30, 50, 70]  # Multiple scales
        # Calculate density using filtered binary images
        pre_inverted = cv2.bitwise_not(pre_binary_filtered)
        post_inverted = cv2.bitwise_not(post_binary_filtered)
        
        # Calculate and merge multi-scale density maps
        pre_density_maps = []
        post_density_maps = []
        
        for kernel_size in kernel_sizes:
            pre_density_single = cv2.boxFilter(pre_inverted.astype(np.float32), -1, (kernel_size, kernel_size))
            post_density_single = cv2.boxFilter(post_inverted.astype(np.float32), -1, (kernel_size, kernel_size))
            
            # Normalization
            pre_density_single = cv2.normalize(pre_density_single, None, 0, 1, cv2.NORM_MINMAX)
            post_density_single = cv2.normalize(post_density_single, None, 0, 1, cv2.NORM_MINMAX)
            
            pre_density_maps.append(pre_density_single)
            post_density_maps.append(post_density_single)
            
            # Save density map for each scale
            density_vis = (pre_density_single * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(output_dir, f'04_density_map_pre_kernel{kernel_size}.png'), density_vis)
        
        # Merge multi-scale density maps
        pre_density = np.mean(pre_density_maps, axis=0)
        post_density = np.mean(post_density_maps, axis=0)
        
        # Normalize density maps for visualization
        pre_density_vis = cv2.normalize(pre_density, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        post_density_vis = cv2.normalize(post_density, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, '04_density_map_pre.png'), pre_density_vis)
        cv2.imwrite(os.path.join(output_dir, '04_density_map_post.png'), post_density_vis)
        
        # Step 4: Find fovea location (improved method)
        def improved_fovea_detection(image, binary_filtered, density_map):
            """
            Corrected fovea detection - find the HIGHEST density region
            After inversion, fovea appears as white regions in both binary and density map
            """
            h, w = image.shape
            center_x, center_y = w // 2, h // 2
            
            # Step 1: Binary_filtered is NOT inverted in our process
            # It contains vessels as white (255) and dark regions as black (0)
            # We need to find dark regions, so we'll invert it
            inverted_binary = cv2.bitwise_not(binary_filtered)
            
            # Step 2: Find contours (dark regions are now white)
            contours, _ = cv2.findContours(inverted_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            best_contour = None
            best_score = -1
            
            # Step 3: Evaluate each contour
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Size constraint for fovea
                if 1000 < area < 200000:
                    # Get minimum enclosing circle
                    (cx, cy), radius = cv2.minEnclosingCircle(contour)
                    cx, cy = int(cx), int(cy)
                    
                    # Position constraint - must be in central region
                    if abs(cx - center_x) < w * 0.4 and abs(cy - center_y) < h * 0.4:
                        # Calculate circularity
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area / (perimeter * perimeter)
                        else:
                            circularity = 0
                        
                        # Position score
                        distance_from_center = np.sqrt((cx - center_x)**2 + (cy - center_y)**2)
                        max_distance = np.sqrt(center_x**2 + center_y**2)
                        position_score = 1 - (distance_from_center / max_distance)
                        
                        # Get average density - should be HIGH for fovea
                        mask = np.zeros_like(image)
                        cv2.drawContours(mask, [contour], -1, 255, -1)
                        mean_density = cv2.mean(density_map, mask=mask)[0]
                        
                        # Score - higher density is better
                        density_score = mean_density / density_map.max()
                        
                        # Size score - prefer medium sizes
                        optimal_size = 15000
                        size_score = 1 - abs(area - optimal_size) / optimal_size
                        
                        # Combined score
                        score = (density_score * 0.7 + 
                                circularity * 0.025 + 
                                position_score * 0.25 + 
                                size_score * 0.025)
                        
                        if score > best_score:
                            best_score = score
                            best_contour = contour
            
            # Step 4: Process best contour
            if best_contour is not None:
                (cx, cy), radius = cv2.minEnclosingCircle(best_contour)
                cx, cy = int(cx), int(cy)
                radius = int(radius)
                
                # Refine center to local MAXIMUM of density map
                search_radius = max(10, radius // 3)
                x1 = max(0, cx - search_radius)
                y1 = max(0, cy - search_radius)
                x2 = min(w, cx + search_radius)
                y2 = min(h, cy + search_radius)
                
                roi_density = density_map[y1:y2, x1:x2]
                if roi_density.size > 0:
                    # Find MAXIMUM density (fovea has high density after inversion)
                    max_pos = np.unravel_index(np.argmax(roi_density), roi_density.shape)
                    final_center = (x1 + max_pos[1], y1 + max_pos[0])
                else:
                    final_center = (cx, cy)
                
                return final_center, (cx, cy), 0, radius
            
            # Fallback: find global maximum of density map
            max_density_pos = np.unravel_index(np.argmax(density_map), density_map.shape)
            fallback_center = (max_density_pos[1], max_density_pos[0])
            
            return fallback_center, fallback_center, 0, 40

        # Simplified visualization to verify our understanding
        def visualize_fovea_detection_debug(image, binary_filtered, density_map, detected_results, output_path):
            """Show the key steps to verify our logic"""
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            
            # 1. Original image
            axes[0, 0].imshow(image, cmap='gray')
            axes[0, 0].set_title('1. Original (dark=fovea)')
            axes[0, 0].axis('off')
            
            # 2. Binary filtered (not inverted)
            axes[0, 1].imshow(binary_filtered, cmap='gray')
            axes[0, 1].set_title('2. Binary (vessels=white)')
            axes[0, 1].axis('off')
            
            # 3. Density map (shows inverted density)
            im_density = axes[0, 2].imshow(density_map, cmap='jet')
            axes[0, 2].set_title('3. Density (high=fovea)')
            axes[0, 2].axis('off')
            plt.colorbar(im_density, ax=axes[0, 2], fraction=0.046, pad=0.04)
            
            # 4. Show detected fovea on original
            final_fovea, dark_center, _, radius = detected_results
            fovea_on_original = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            cv2.circle(fovea_on_original, final_fovea, radius, (0, 255, 0), 2)
            cv2.circle(fovea_on_original, final_fovea, 5, (0, 0, 255), -1)
            
            axes[1, 0].imshow(cv2.cvtColor(fovea_on_original, cv2.COLOR_BGR2RGB))
            axes[1, 0].set_title('4. Detected on Original')
            axes[1, 0].axis('off')
            
            # 5. Show detected fovea on density map
            fovea_on_density = cv2.cvtColor((density_map * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.circle(fovea_on_density, final_fovea, radius, (0, 255, 0), 2)
            cv2.circle(fovea_on_density, final_fovea, 5, (0, 0, 255), -1)
            
            axes[1, 1].imshow(cv2.cvtColor(fovea_on_density, cv2.COLOR_BGR2RGB))
            axes[1, 1].set_title('5. Detected on Density')
            axes[1, 1].axis('off')
            
            # 6. Zoomed view
            zoom_size = 50
            x1 = max(0, final_fovea[0] - zoom_size)
            y1 = max(0, final_fovea[1] - zoom_size)
            x2 = min(w, final_fovea[0] + zoom_size)
            y2 = min(h, final_fovea[1] + zoom_size)
            
            zoomed_orig = image[y1:y2, x1:x2]
            zoomed_density = density_map[y1:y2, x1:x2]
            
            axes[1, 2].imshow(zoomed_orig, cmap='gray')
            axes[1, 2].set_title(f'6. Zoom: {final_fovea}')
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()

        h, w = pre_img.shape
        # Use improved fovea detection instead of the original method
        pre_fovea, pre_dark_center, pre_largest_label, pre_fovea_radius = improved_fovea_detection(pre_img, pre_binary_filtered, pre_density)
        post_fovea, post_dark_center, post_largest_label, post_fovea_radius = improved_fovea_detection(post_img, post_binary_filtered, post_density)
        visualize_fovea_detection_debug(pre_img, pre_binary_filtered, pre_density, 
                                    (pre_fovea, pre_dark_center, pre_largest_label, pre_fovea_radius),
                                    os.path.join(output_dir, 'fovea_detection_debug_pre.png'))
        # Create comparison visualization between methods
        comparison_vis = cv2.cvtColor(pre_img, cv2.COLOR_GRAY2BGR)
        
        # Draw detected fovea with original method (for comparison)
        original_center = np.unravel_index(np.argmin(pre_density), pre_density.shape)[::-1]
        cv2.circle(comparison_vis, original_center, 10, (0, 0, 255), 2)  # Red: original method
        cv2.putText(comparison_vis, "Original Method", (original_center[0]-50, original_center[1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Draw improved detected fovea
        cv2.circle(comparison_vis, pre_fovea, 10, (0, 255, 0), 2)  # Green: improved method
        cv2.circle(comparison_vis, pre_fovea, pre_fovea_radius, (0, 255, 0), 1)  # Green circle outline
        cv2.putText(comparison_vis, "Improved Method", (pre_fovea[0]-50, pre_fovea[1]+pre_fovea_radius+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imwrite(os.path.join(output_dir, 'fovea_detection_comparison.png'), comparison_vis)
        
        # Create comparison plot: show before/after noise removal
        comparison_fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original binary
        axes[0, 0].imshow(pre_binary, cmap='gray')
        axes[0, 0].set_title('Original Binary')
        axes[0, 0].axis('off')
        
        # Filtered binary
        axes[0, 1].imshow(pre_binary_filtered, cmap='gray')
        axes[0, 1].set_title('After Noise Removal')
        axes[0, 1].axis('off')
        
        # Annotated result
        fovea_comparison = cv2.cvtColor(pre_img, cv2.COLOR_GRAY2BGR)
        cv2.circle(fovea_comparison, pre_dark_center, 10, (255, 0, 255), 2)  # Magenta
        cv2.circle(fovea_comparison, pre_fovea, 8, (0, 0, 255), 2)  # Red
        axes[0, 2].imshow(cv2.cvtColor(fovea_comparison, cv2.COLOR_BGR2RGB))
        axes[0, 2].set_title('Detection Result')
        axes[0, 2].axis('off')
        
        # Same visualization for post-treatment image
        axes[1, 0].imshow(post_binary, cmap='gray')
        axes[1, 0].set_title('Original Binary')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(post_binary_filtered, cmap='gray')
        axes[1, 1].set_title('After Noise Removal')
        axes[1, 1].axis('off')
        
        fovea_comparison_post = cv2.cvtColor(post_img, cv2.COLOR_GRAY2BGR)
        cv2.circle(fovea_comparison_post, post_dark_center, 10, (255, 0, 255), 2)
        cv2.circle(fovea_comparison_post, post_fovea, 8, (0, 0, 255), 2)
        axes[1, 2].imshow(cv2.cvtColor(fovea_comparison_post, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title('Detection Result')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '03_noise_removal_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        # Visualize largest dark area (using filtered images)
        pre_largest_mask = (cv2.connectedComponents(cv2.bitwise_not(pre_binary_filtered))[1] == pre_largest_label).astype(np.uint8) * 255
        post_largest_mask = (cv2.connectedComponents(cv2.bitwise_not(post_binary_filtered))[1] == post_largest_label).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(output_dir, '04_largest_dark_area_pre.png'), pre_largest_mask)
        cv2.imwrite(os.path.join(output_dir, '04_largest_dark_area_post.png'), post_largest_mask)
        
        # Annotate fovea on images
        pre_with_fovea = cv2.cvtColor(pre_img, cv2.COLOR_GRAY2BGR)
        post_with_fovea = cv2.cvtColor(post_img, cv2.COLOR_GRAY2BGR)
        
        # Mark largest dark area center (magenta)
        cv2.circle(pre_with_fovea, pre_dark_center, 10, (255, 0, 255), 2)
        cv2.circle(post_with_fovea, post_dark_center, 10, (255, 0, 255), 2)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_pre_1.png'), pre_with_fovea)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_post_1.png'), post_with_fovea)


        
        # Show search radius
        cv2.circle(pre_with_fovea, pre_dark_center, 30, (255, 255, 0), 1)  # Cyan search range
        cv2.circle(post_with_fovea, post_dark_center, 30, (255, 255, 0), 1)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_pre_2.png'), pre_with_fovea)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_post_2.png'), post_with_fovea)

        # Mark final fovea location (red)
        # cv2.circle(pre_with_fovea, pre_fovea, 8, (0, 0, 255), 2)  
        cv2.circle(pre_with_fovea, pre_fovea, 2, (0, 255, 0), -1)  
        # cv2.circle(post_with_fovea, post_fovea, 8, (0, 0, 255), 2)
        cv2.circle(post_with_fovea, post_fovea, 2, (0, 255, 0), -1)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_pre_3.png'), pre_with_fovea)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_post_3.png'), post_with_fovea)

        
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_pre.png'), pre_with_fovea)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_post.png'), post_with_fovea)
        
        # Create detailed fovea detection explanation diagram
        fovea_explanation = cv2.cvtColor(pre_img, cv2.COLOR_GRAY2BGR)
        cv2.circle(fovea_explanation, pre_dark_center, 10, (255, 0, 255), -1)  # Magenta fill
        cv2.putText(fovea_explanation, "Largest Dark Area", (pre_dark_center[0]+15, pre_dark_center[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        cv2.circle(fovea_explanation, pre_fovea, 8, (0, 0, 255), -1)  # Red fill
        cv2.putText(fovea_explanation, "Final Fovea", (pre_fovea[0]+15, pre_fovea[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.circle(fovea_explanation, pre_dark_center, 30, (255, 255, 0), 1)  # Search radius
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_explanation.png'), fovea_explanation)
        
        # Step 5: Vessel enhancement (Top-hat filtering)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        pre_tophat = cv2.morphologyEx(pre_clahe, cv2.MORPH_TOPHAT, kernel)
        post_tophat = cv2.morphologyEx(post_clahe, cv2.MORPH_TOPHAT, kernel)
        cv2.imwrite(os.path.join(output_dir, '06_tophat_pre.png'), pre_tophat)
        cv2.imwrite(os.path.join(output_dir, '06_tophat_post.png'), post_tophat)
        
        # Step 6: Combine CLAHE and Top-hat enhancement
        pre_enhanced = cv2.addWeighted(pre_clahe, 0.7, pre_tophat, 0.3, 0)
        post_enhanced = cv2.addWeighted(post_clahe, 0.7, post_tophat, 0.3, 0)
        cv2.imwrite(os.path.join(output_dir, '07_enhanced_pre.png'), pre_enhanced)
        cv2.imwrite(os.path.join(output_dir, '07_enhanced_post.png'), post_enhanced)
        
        # Step 7: Create regional masks
        h, w = pre_img.shape
        
        # Central region mask (annular)
        central_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(central_mask, pre_fovea, 100, 255, -1)  # Outer circle
        cv2.circle(central_mask, pre_fovea, 30, 0, -1)     # Inner circle (remove fovea center)
        
        # Peripheral region mask
        peripheral_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(peripheral_mask, pre_fovea, 120, 0, -1)
        peripheral_mask = cv2.bitwise_not(peripheral_mask)
        
        # Visualize region division
        region_vis = np.zeros((h, w, 3), dtype=np.uint8)
        region_vis[central_mask > 0] = [0, 255, 0]     # Green: central ring
        region_vis[peripheral_mask > 0] = [255, 0, 0]  # Blue: peripheral
        cv2.circle(region_vis, pre_fovea, 30, (0, 0, 255), -1)  # Red: fovea center
        cv2.imwrite(os.path.join(output_dir, '08_region_masks.png'), region_vis)
        
        # Step 8: SIFT feature detection
        sift = cv2.SIFT_create()
        
        # Central region features
        kp1_central, des1_central = sift.detectAndCompute(pre_enhanced, central_mask)
        kp2_central, des2_central = sift.detectAndCompute(post_enhanced, central_mask)
        
        # Peripheral region features
        kp1_peripheral, des1_peripheral = sift.detectAndCompute(pre_enhanced, peripheral_mask)
        kp2_peripheral, des2_peripheral = sift.detectAndCompute(post_enhanced, peripheral_mask)
        
        # Visualize feature points
        pre_sift_central = cv2.drawKeypoints(pre_enhanced, kp1_central, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        post_sift_central = cv2.drawKeypoints(post_enhanced, kp2_central, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        cv2.imwrite(os.path.join(output_dir, '09_sift_central_pre.png'), pre_sift_central)
        cv2.imwrite(os.path.join(output_dir, '09_sift_central_post.png'), post_sift_central)
        
        pre_sift_peripheral = cv2.drawKeypoints(pre_enhanced, kp1_peripheral, None, (255, 0, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        post_sift_peripheral = cv2.drawKeypoints(post_enhanced, kp2_peripheral, None, (255, 0, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        cv2.imwrite(os.path.join(output_dir, '09_sift_peripheral_pre.png'), pre_sift_peripheral)
        cv2.imwrite(os.path.join(output_dir, '09_sift_peripheral_post.png'), post_sift_peripheral)
        
        # Step 9: Feature matching
        bf = cv2.BFMatcher()

        # 中央區域匹配（加上相對位置差距篩選）
        matches_central = []
        if des1_central is not None and des2_central is not None:
            raw_matches = bf.knnMatch(des1_central, des2_central, k=2)
            for m in raw_matches:
                if len(m) == 2 and m[0].distance < 0.7 * m[1].distance:
                    pt1 = kp1_central[m[0].queryIdx].pt
                    pt2 = kp2_central[m[0].trainIdx].pt
                    dist = np.linalg.norm(np.array(pt1) - np.array(pt2))
                    scale1 = kp1_central[m[0].queryIdx].size
                    scale2 = kp2_central[m[0].trainIdx].size
                    if dist < 50 and 0.5 < (scale2 / scale1) < 2.0:
                        matches_central.append(m[0])

        # 周邊區域匹配（加上相對位置差距篩選）
        matches_peripheral = []
        if des1_peripheral is not None and des2_peripheral is not None:
            raw_matches = bf.knnMatch(des1_peripheral, des2_peripheral, k=2)
            for m in raw_matches:
                if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:
                    pt1 = kp1_peripheral[m[0].queryIdx].pt
                    pt2 = kp2_peripheral[m[0].trainIdx].pt
                    dist = np.linalg.norm(np.array(pt1) - np.array(pt2))
                    scale1 = kp1_peripheral[m[0].queryIdx].size
                    scale2 = kp2_peripheral[m[0].trainIdx].size
                    if dist < 50 and 0.5 < (scale2 / scale1) < 2.0:
                        matches_peripheral.append(m[0])
        
        # 視覺化匹配結果
        match_central_img = cv2.drawMatches(pre_enhanced, kp1_central, post_enhanced, kp2_central, 
                                           matches_central, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        match_peripheral_img = cv2.drawMatches(pre_enhanced, kp1_peripheral, post_enhanced, kp2_peripheral, 
                                              matches_peripheral, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(output_dir, '10_matches_central.png'), match_central_img)
        cv2.imwrite(os.path.join(output_dir, '10_matches_peripheral.png'), match_peripheral_img)

        # 定義檢查 H 矩陣是否在合理範圍內的函數
        def check_H_range(H):
            """檢查H是否在範圍內"""
            if H is not None:
                translation = (H[0, 2], H[1, 2])
                rotation_rad = math.atan2(H[1, 0], H[0, 0])
                rotation_angle = np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi
                scale_x = np.linalg.norm(H[:, 0])
                scale_y = np.linalg.norm(H[:, 1])
                
                # 檢查平移範圍
                if translation[0] > 304 // 4 or translation[0] < -304 // 4 or translation[1] > 304 // 4 or translation[1] < -304 // 4:
                    print('平移超出範圍:', translation)
                    return False
                
                # 檢查旋轉角度範圍
                if rotation_angle > 15 or rotation_angle < -15:
                    print('旋轉角度超出範圍:', rotation_angle)
                    return False
                
                # 檢查縮放比例範圍
                if scale_x > 1.25 or scale_x < 0.75 or scale_y > 1.25 or scale_y < 0.75:
                    print('縮放比例超出範圍:', scale_x, scale_y)
                    return False
                
                return True
            else:
                return False
            

        # 步驟 10: 計算變換矩陣 - 更智能的選擇變換方法
        pts1 = []
        pts2 = []

        # 添加 fovea 位置（加權兩倍）
        pts1.extend([pre_fovea] * 2)
        pts2.extend([post_fovea] * 2)

        # 添加匹配特徵點
        for match in matches_central:
            pts1.append(kp1_central[match.queryIdx].pt)
            pts2.append(kp2_central[match.trainIdx].pt)

        for match in matches_peripheral:
            pts1.append(kp1_peripheral[match.queryIdx].pt)
            pts2.append(kp2_peripheral[match.trainIdx].pt)

        # 根據點數選擇合適的變換方法
        if len(pts1) >= 6:
            pts1 = np.float32(pts1)
            pts2 = np.float32(pts2)
            
            # 先嘗試使用 RANSAC 計算 Homography
            H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
            
            # 檢查 H 矩陣是否有效且在合理範圍內
            if H is not None and H.shape == (3, 3) and check_H_range(H):
                method_used = 'FeatureMatching'
                print(f"使用 FeatureMatching 方法，有 {len(pts1)} 個匹配點")
            else:
                print("特徵匹配變換超出合理範圍，嘗試剛性仿射變換")
                # Homography 不合理，嘗試剛性仿射變換
                H_partial, partial_mask = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
                
                if H_partial is not None and H_partial.shape == (2, 3):
                    # 將 2x3 矩陣轉換為 3x3 矩陣
                    H = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
                    
                    # 檢查 RigidAffine 變換是否在合理範圍內
                    if check_H_range(H):
                        method_used = 'RigidAffine'
                        print(f"使用 RigidAffine 方法，有 {len(pts1)} 個匹配點")
                    else:
                        print("剛性仿射變換超出合理範圍，使用簡單平移")
                        # 剛性變換不合理，使用簡單平移
                        dx = pre_fovea[0] - post_fovea[0]
                        dy = pre_fovea[1] - post_fovea[1]
                        H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
                        method_used = 'Translate'
                        print(f"使用 Translate 方法（剛性變換超出範圍），有 {len(pts1)} 個匹配點")
                else:
                    # 剛性變換失敗，使用簡單平移
                    dx = pre_fovea[0] - post_fovea[0]
                    dy = pre_fovea[1] - post_fovea[1]
                    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
                    method_used = 'Translate'
                    print(f"使用 Translate 方法（剛性變換失敗），有 {len(pts1)} 個匹配點")
        elif len(pts1) >= 3:
            pts1 = np.float32(pts1)
            pts2 = np.float32(pts2)
            
            # 點數不足 4 個，直接嘗試剛性變換
            H_partial, partial_mask = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.LMEDS)
            
            if H_partial is not None and H_partial.shape == (2, 3):
                H = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
                
                # 檢查 RigidAffine 變換是否在合理範圍內
                if check_H_range(H):
                    method_used = 'RigidAffine'
                    print(f"使用 RigidAffine 方法（點數少），有 {len(pts1)} 個匹配點")
                else:
                    print("剛性仿射變換超出合理範圍，使用簡單平移")
                    # 剛性變換不合理，使用簡單平移
                    dx = pre_fovea[0] - post_fovea[0]
                    dy = pre_fovea[1] - post_fovea[1]
                    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
                    method_used = 'Translate'
                    print(f"使用 Translate 方法（剛性變換超出範圍），有 {len(pts1)} 個匹配點")
            else:
                # 剛性變換失敗，使用簡單平移
                dx = pre_fovea[0] - post_fovea[0]
                dy = pre_fovea[1] - post_fovea[1]
                H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
                method_used = 'Translate'
                print(f"使用 Translate 方法（剛性變換失敗），有 {len(pts1)} 個匹配點")
        else:
            # 匹配點太少，只能使用簡單平移
            dx = pre_fovea[0] - post_fovea[0]
            dy = pre_fovea[1] - post_fovea[1]
            H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
            method_used = 'Translate'
            print(f"使用 Translate 方法（匹配點太少），有 {len(pts1)} 個匹配點")
        
        # 確保 H 矩陣有效
        if H is None:
            print("警告: 計算的變換矩陣為 None，使用平移代替")
            dx = pre_fovea[0] - post_fovea[0]
            dy = pre_fovea[1] - post_fovea[1]
            H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
            method_used = 'Translate'
        
        if H.shape != (3, 3):
            print(f"警告: 變換矩陣形狀錯誤 {H.shape}，使用平移代替")
            dx = pre_fovea[0] - post_fovea[0]
            dy = pre_fovea[1] - post_fovea[1]
            H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
            method_used = 'Translate'
        
        # 確保 H 的數據類型正確
        if H.dtype != np.float32 and H.dtype != np.float64:
            H = H.astype(np.float32)
        
        # 初始化變換參數
        translation = (0.0, 0.0)
        rotation_angle = 0.0
        scale_x = 1.0
        scale_y = 1.0
        
        # 在此處添加: 若為Translate且平移超過30像素，嘗試使用模板匹配
        if method_used == 'Translate':
            translation_x = H[0, 2]
            translation_y = H[1, 2]
            translation = (translation_x, translation_y)
            
            # 檢查平移量是否超過閾值（30像素）
            if abs(translation_x) > 30 or abs(translation_y) > 30:
                print(f"Translate方法平移量過大 ({translation_x:.2f}, {translation_y:.2f})，嘗試使用模板匹配...")
                
                # 使用模板匹配
                try:
                    # 使用pointMatch_direct函數進行模板匹配
                    shift_x, shift_y = pointMatch_direct(pre_img, post_img, (w//2, h//2), method=cv2.TM_CCOEFF_NORMED)
                    
                    # 檢查模板匹配結果是否合理
                    if abs(shift_x) <= 30 and abs(shift_y) <= 30:
                        print(f"模板匹配成功，新平移量: ({shift_x:.2f}, {shift_y:.2f})")
                        # 更新變換矩陣
                        H = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float32)
                        method_used = 'TemplateMatch'  # 更新方法名稱
                        translation = (shift_x, shift_y)
                    else:
                        print(f"模板匹配結果也超出合理範圍 ({shift_x:.2f}, {shift_y:.2f})，不進行對位")
                        H = np.eye(3, dtype=np.float32)  # 使用單位矩陣（不進行對位）
                        method_used = 'NoMatch'  # 標記為無匹配
                        translation = (0.0, 0.0)
                except Exception as e:
                    print(f"模板匹配過程中發生錯誤: {str(e)}")
                    print("使用單位矩陣（不進行對位）")
                    H = np.eye(3, dtype=np.float32)
                    method_used = 'NoMatch'
                    translation = (0.0, 0.0)
        
        # 計算變換參數（用於記錄）
        if H is not None:
            translation = (float(H[0, 2]), float(H[1, 2]))
            rotation_angle = float(np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi)
            scale_x = float(np.linalg.norm(H[:, 0]))
            scale_y = float(np.linalg.norm(H[:, 1]))
        
        print(f"最終使用的方法: {method_used}")
        print(f"變換矩陣參數:")
        print(f"  平移: {translation}")
        print(f"  旋轉角度: {rotation_angle:.2f}°")
        print(f"  縮放比例: X={scale_x:.2f}, Y={scale_y:.2f}")
        
        # 應用對位
        h, w = pre_img.shape
        aligned_post = cv2.warpPerspective(post_img, H, (w, h))
        cv2.imwrite(os.path.join(output_dir, '11_aligned_post.png'), aligned_post)
        
        # Step 11: Visualize alignment effect
        # Overlay display
        overlay = cv2.addWeighted(pre_img, 0.5, aligned_post, 0.5, 0)
        cv2.imwrite(os.path.join(output_dir, '12_alignment_overlay.png'), overlay)
        
        # Initialize aligned_fovea first
        aligned_fovea = None
        aligned_dark_center = None
        
        # Step 12: Verify fovea alignment (using improved detection method)
        # Find fovea in aligned image
        aligned_clahe = clahe.apply(aligned_post)
        _, aligned_binary = cv2.threshold(aligned_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        aligned_inverted = cv2.bitwise_not(aligned_binary)
        
        # Calculate multi-scale density map for aligned image
        aligned_density_maps = []
        for kernel_size in kernel_sizes:
            aligned_density_single = cv2.boxFilter(aligned_inverted.astype(np.float32), -1, (kernel_size, kernel_size))
            aligned_density_single = cv2.normalize(aligned_density_single, None, 0, 1, cv2.NORM_MINMAX)
            aligned_density_maps.append(aligned_density_single)
        
        aligned_density = np.mean(aligned_density_maps, axis=0)
        
        # Find fovea in aligned image using improved method
        aligned_fovea, aligned_dark_center, _, aligned_fovea_radius = improved_fovea_detection(aligned_post, aligned_binary, aligned_density)
        
        # Add detailed diagnostic information
        diagnostic_img = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
        # Mark pre-treatment fovea
        cv2.circle(diagnostic_img, pre_fovea, 10, (0, 0, 255), 2)
        cv2.putText(diagnostic_img, "Pre", (pre_fovea[0]-20, pre_fovea[1]-15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Mark aligned fovea
        if aligned_fovea is not None:
            cv2.circle(diagnostic_img, aligned_fovea, 10, (0, 255, 0), 2)
            cv2.putText(diagnostic_img, "Post", (aligned_fovea[0]-20, aligned_fovea[1]+25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Connection line
            cv2.line(diagnostic_img, pre_fovea, aligned_fovea, (255, 255, 0), 1)
            
            # Show distance
            distance = np.linalg.norm(np.array(pre_fovea) - np.array(aligned_fovea))
            cv2.putText(diagnostic_img, f"Distance: {distance:.1f}px", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imwrite(os.path.join(output_dir, '12_diagnostic_overlay.png'), diagnostic_img)
        
        # Draw both fovea locations
        fovea_verification = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
        cv2.circle(fovea_verification, pre_fovea, 10, (0, 0, 255), 2)  # Red: pre-treatment fovea
        cv2.circle(fovea_verification, aligned_fovea, 10, (0, 255, 0), 2)  # Green: aligned fovea
        cv2.putText(fovea_verification, f"Distance: {np.linalg.norm(np.array(pre_fovea) - np.array(aligned_fovea)):.1f} pixels", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, '15_fovea_verification.png'), fovea_verification)
        
        # Difference image
        diff = cv2.absdiff(pre_img, aligned_post)
        cv2.imwrite(os.path.join(output_dir, '13_alignment_difference.png'), diff)
        
        # Color-coded comparison
        color_comparison = np.zeros((h, w, 3), dtype=np.uint8)
        color_comparison[..., 0] = pre_img  # Red channel: pre-treatment
        color_comparison[..., 1] = aligned_post  # Green channel: post-treatment (aligned)
        color_comparison[..., 2] = 0  # Blue channel: empty
        cv2.imwrite(os.path.join(output_dir, '14_color_comparison.png'), color_comparison)
        
        try:
            # Add density contour plots
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
            
            # Pre-treatment density contour
            cs1 = ax1.contour(pre_density, levels=10, cmap='viridis')
            ax1.clabel(cs1, inline=1, fontsize=8)
            ax1.plot(pre_fovea[0], pre_fovea[1], 'r*', markersize=10)
            ax1.set_title('Pre-treatment Density Contour')
            
            # Post-treatment density contour
            cs2 = ax2.contour(post_density, levels=10, cmap='viridis')
            ax2.clabel(cs2, inline=1, fontsize=8)
            ax2.plot(post_fovea[0], post_fovea[1], 'r*', markersize=10)
            ax2.set_title('Post-treatment Density Contour')
            
            # Aligned fovea verification
            cs3 = ax3.contour(aligned_density, levels=10, cmap='viridis')
            ax3.clabel(cs3, inline=1, fontsize=8)
            ax3.plot(aligned_fovea[0], aligned_fovea[1], 'g*', markersize=10)
            ax3.plot(pre_fovea[0], pre_fovea[1], 'r*', markersize=10)
            ax3.set_title('Aligned Fovea Verification')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, '16_density_contours.png'), dpi=150, bbox_inches='tight')
            plt.close()
            
            # Create fovea region comparison plot
            roi_size = 80
            pre_roi = extract_roi(pre_img, pre_fovea, roi_size)
            post_roi = extract_roi(post_img, post_fovea, roi_size)
            aligned_roi = extract_roi(aligned_post, aligned_fovea, roi_size)
            
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
            ax1.imshow(pre_roi, cmap='gray')
            ax1.set_title('Pre-treatment Fovea Region')
            ax1.axis('off')
            
            ax2.imshow(post_roi, cmap='gray')
            ax2.set_title('Post-treatment Fovea Region')
            ax2.axis('off')
            
            ax3.imshow(aligned_roi, cmap='gray')
            ax3.set_title('Aligned Fovea Region')
            ax3.axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, '17_fovea_region_comparison.png'), dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Warning: Error occurred while generating visualization charts: {str(e)}")
            print("But other processing results have been successfully saved")
        
        print(f"\nProcessing complete! All step outputs saved to {output_dir}")
        print(f"Pre-treatment fovea location: {pre_fovea}")
        print(f"Post-treatment fovea location: {post_fovea}")
        print(f"Aligned fovea location: {aligned_fovea}")
        
        if aligned_fovea is not None:
            distance = np.linalg.norm(np.array(pre_fovea) - np.array(aligned_fovea))
            print(f"Fovea alignment error: {distance:.2f} pixels")
            print(f"Largest dark region center: Pre-treatment={pre_dark_center}, Post-treatment={post_dark_center}")
        
        return H, pre_fovea, post_fovea, aligned_fovea, pre_dark_center, post_dark_center, method_used, translation, rotation_angle, (scale_x, scale_y)
    
    except Exception as e:
        import traceback
        print(f"處理影像時發生錯誤: {str(e)}")
        traceback.print_exc()
        return None

def compute_metrics_excluding_black_regions(img1, img2, mask=None):
    if mask is None:
        mask = np.ones_like(img2, dtype=np.uint8)

    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    img1_masked = img1[mask > 0]
    img2_masked = img2[mask > 0]

    if len(img1_masked) < 100:
        return None

    mse = np.mean((img1_masked - img2_masked) ** 2)
    psnr_value = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
    ssim_value = ssim(img1, img2, data_range=255, mask=mask)

    img1_norm = (img1_masked - np.mean(img1_masked)) / (np.std(img1_masked) + 1e-10)
    img2_norm = (img2_masked - np.mean(img2_masked)) / (np.std(img2_masked) + 1e-10)
    ncc = np.mean(img1_norm * img2_norm)

    return {
        'MSE': mse,
        'PSNR': psnr_value,
        'SSIM': ssim_value,
        'NCC': ncc,
        'valid_pixels': len(img1_masked),
        'total_pixels': img1.size
    }

def visualize_mask_and_regions(img1, img2, mask, metrics, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(img1, cmap='gray')
    axes[0, 0].set_title('Pre-treatment Image')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(img2, cmap='gray')
    axes[0, 1].set_title('Post-treatment Image')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(mask, cmap='viridis')
    axes[0, 2].set_title('Valid Region Mask')
    axes[0, 2].axis('off')

    masked1 = img1.copy()
    masked1[mask == 0] = 0
    axes[1, 0].imshow(masked1, cmap='gray')
    axes[1, 0].set_title('Masked Pre-treatment')
    axes[1, 0].axis('off')

    masked2 = img2.copy()
    masked2[mask == 0] = 0
    axes[1, 1].imshow(masked2, cmap='gray')
    axes[1, 1].set_title('Masked Post-treatment')
    axes[1, 1].axis('off')

    vp = metrics['valid_pixels']
    tp = metrics['total_pixels']
    percent = int(vp / tp * 100)
    info = (f"MSE: {metrics['MSE']:.2f}\n"
            f"PSNR: {metrics['PSNR']:.2f} dB\n"
            f"SSIM: {metrics['SSIM']:.4f}\n"
            f"NCC: {metrics['NCC']:.4f}\n"
            f"Valid Pixels: {vp}/{tp} ({percent}%)")

    axes[1, 2].text(0.1, 0.5, info, fontsize=12, transform=axes[1, 2].transAxes,
                    bbox=dict(boxstyle="round,pad=1", facecolor="lightblue"))
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Also save MSE difference image and histogram
    diff_img = cv2.absdiff(img1, img2)
    plt.imsave(output_path.replace(".png", "_diff.png"), diff_img, cmap='gray')

    plt.figure(figsize=(6, 4))
    plt.hist((img1[mask > 0] - img2[mask > 0]).flatten(), bins=50, color='gray')
    plt.title('Pixel-wise Difference Histogram')
    plt.xlabel('Difference (Pre - Post)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(output_path.replace(".png", "_hist.png"), dpi=150)
    plt.close()

def create_comparison_plot(original_metrics, aligned_metrics, output_path):
    names = ['MSE', 'PSNR', 'SSIM', 'NCC']
    ori_vals = [original_metrics[n] for n in names]
    ali_vals = [aligned_metrics[n] for n in names]

    ori_vals[0] = -np.log10(ori_vals[0] + 1e-10)
    ali_vals[0] = -np.log10(ali_vals[0] + 1e-10)

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, ori_vals, width, label='Original')
    bars2 = ax.bar(x + width / 2, ali_vals, width, label='Aligned')
    ax.set_ylabel('Metric Value')
    ax.set_title('Comparison of Image Alignment Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()

    for bar, val in zip(bars1, ori_vals):
        h = bar.get_height()
        label = f"{10**(-val):.2f}" if bar in bars1[:1] else f"{val:.3f}"
        ax.annotate(label, (bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom')

    for bar, val in zip(bars2, ali_vals):
        h = bar.get_height()
        label = f"{10**(-val):.2f}" if bar in bars2[:1] else f"{val:.3f}"
        ax.annotate(label, (bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def calculate_alignment_metrics(pre_img_path, post_img_path, aligned_post_img_path=None, H=None, output_dir="alignment_metrics"):
    """
    Calculate image similarity metrics after alignment, using only valid regions after transformation

    Args:
    pre_img_path: Pre-treatment image path
    post_img_path: Post-treatment image path
    aligned_post_img_path: H-transformed image path (if available)
    H: post_img → pre_img alignment matrix
    output_dir: Output directory
    """
    import os
    import cv2
    import numpy as np

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Read images
    pre_img = cv2.imread(pre_img_path, cv2.IMREAD_GRAYSCALE)
    post_img = cv2.imread(post_img_path, cv2.IMREAD_GRAYSCALE)
    aligned_post = cv2.imread(aligned_post_img_path, cv2.IMREAD_GRAYSCALE) if aligned_post_img_path else post_img.copy()

    # Ensure image sizes match
    if pre_img.shape != aligned_post.shape:
        aligned_post = cv2.resize(aligned_post, (pre_img.shape[1], pre_img.shape[0]))

    # For original metrics: use complete images without mask
    if pre_img.shape != post_img.shape:
        post_img_resized = cv2.resize(post_img, (pre_img.shape[1], pre_img.shape[0]))
    else:
        post_img_resized = post_img

    # Calculate original metrics (without mask)
    mse = np.mean((pre_img - post_img_resized) ** 2)
    psnr_value = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
    ssim_value = ssim(pre_img, post_img_resized, data_range=255)

    pre_img_norm = (pre_img - np.mean(pre_img)) / (np.std(pre_img) + 1e-10)
    post_img_norm = (post_img_resized - np.mean(post_img_resized)) / (np.std(post_img_resized) + 1e-10)
    ncc = np.mean(pre_img_norm * post_img_norm)

    original_metrics = {
        'MSE': mse,
        'PSNR': psnr_value,
        'SSIM': ssim_value,
        'NCC': ncc,
        'valid_pixels': pre_img.size,
        'total_pixels': pre_img.size
    }

    # === For aligned metrics: use mask to exclude black regions ===
    # Treat all post-treatment original image as valid regions
    original_mask = np.ones_like(post_img, dtype=np.uint8)

    # Default mask as all 1s (if H not available)
    aligned_mask = np.ones_like(pre_img, dtype=np.uint8)

    # If H is provided, warp original mask through H to get valid region after alignment
                # 確保 H 是合法的 3x3 float32 或 float64 矩陣
    if H is None or H.shape != (3, 3):
        raise ValueError("Invalid transformation matrix H")
    if H.dtype != np.float32 and H.dtype != np.float64:
        H = H.astype(np.float32)
        warped_mask = cv2.warpPerspective(original_mask, H, (pre_img.shape[1], pre_img.shape[0]))
        aligned_mask = (warped_mask > 0).astype(np.uint8)

    # Calculate aligned metrics with mask
    aligned_metrics = compute_metrics_excluding_black_regions(pre_img, aligned_post, aligned_mask)

    # === Step 3: Visualization and output ===
    if original_metrics:
        visualize_mask_and_regions(pre_img, post_img_resized, np.ones_like(post_img_resized),
                                   original_metrics,
                                   os.path.join(output_dir, 'original_metrics_visualization.png'))

    if aligned_metrics:
        visualize_mask_and_regions(pre_img, aligned_post, aligned_mask,
                                   aligned_metrics,
                                   os.path.join(output_dir, 'aligned_metrics_visualization.png'))

    if original_metrics and aligned_metrics:
        create_comparison_plot(original_metrics, aligned_metrics,
                               os.path.join(output_dir, 'metrics_comparison.png'))

    # === Step 4: Generate report ===
    with open(os.path.join(output_dir, 'alignment_metrics_report.txt'), 'w', encoding='utf-8') as f:
        f.write("=== Image Alignment Evaluation Report ===\n\n")

        f.write("Original Image (Unaligned) Metrics:\n")
        if original_metrics:
            for key, value in original_metrics.items():
                f.write(f"  {key}: {value}\n")
        else:
            f.write("  Cannot calculate (may not have enough valid pixels)\n")

        f.write("\nAligned Image Metrics:\n")
        if aligned_metrics:
            for key, value in aligned_metrics.items():
                f.write(f"  {key}: {value}\n")
        else:
            f.write("  Cannot calculate (may not have enough valid pixels)\n")

        if original_metrics and aligned_metrics:
            f.write("\nImprovement Analysis:\n")
            f.write(f"  MSE Improvement: {original_metrics['MSE'] - aligned_metrics['MSE']:.2f}\n")
            f.write(f"  PSNR Improvement: {aligned_metrics['PSNR'] - original_metrics['PSNR']:.2f} dB\n")
            f.write(f"  SSIM Improvement: {aligned_metrics['SSIM'] - original_metrics['SSIM']:.4f}\n")
            f.write(f"  NCC Improvement: {aligned_metrics['NCC'] - original_metrics['NCC']:.4f}\n")

    return original_metrics, aligned_metrics


def align_and_fill_cc_images(img_path, patient_id, position, clinic_0, clinic_3, H, method_used):
    """
    對齊並填補治療後的CC層影像。
    將對位後的影像和填補後的影像儲存到指定路徑。
    
    參數:
        img_path (str): 輸入影像的根目錄路徑
        patient_id (str): 病人ID
        position (str): 影像位置
        clinic_0 (str): 治療前的診次
        clinic_3 (str): 治療後的診次
        H (numpy.ndarray): 轉換矩陣
        method_used (str): 使用的方法 ('FeatureMatching', 'RigidAffine', 'Translate')
    
    輸出:
        None: 將對齊後和填補後的影像儲存到指定路徑
    """
    try:
        # 創建輸出目錄
        sift_output_dir = os.path.join(img_path, "ground_truth", "SIFT")
        sift_detail_output_dir = os.path.join(img_path, "ground_truth", "SIFT_detail")
        os.makedirs(sift_output_dir, exist_ok=True)
        os.makedirs(sift_detail_output_dir, exist_ok=True)

        # 讀取治療後CC層影像
        post_img = cv2.imread(
            os.path.join(img_path, "have_label_dataset_postCC", "images", f"{patient_id}_{position}_{clinic_3}.png"),
            cv2.IMREAD_GRAYSCALE
        )
        if post_img is None:
            print(f"錯誤: 無法讀取治療後影像 {patient_id}_{position}_{clinic_3}.png")
            return

        original_zeros = (post_img == 0)
        # 確保 H 矩陣格式正確
        if H is None or H.shape != (3, 3):
            print(f"錯誤: 無效的轉換矩陣 H")
            return False
            
        # 轉換矩陣型別
        if H.dtype != np.float32 and H.dtype != np.float64:
            H = H.astype(np.float32)

        print(f"應用變換方法: {method_used}")
        if method_used == 'RigidAffine':
            # 對於剛性變換，使用 warpAffine 並只取 H 的前兩行
            post_aligned_img = cv2.warpAffine(post_img, H[:2], (post_img.shape[1], post_img.shape[0]))
            warped_original_zeros = cv2.warpAffine(original_zeros.astype(np.uint8), H[:2], (post_img.shape[1], post_img.shape[0])).astype(bool)
        else:
            # 對於其他方法（FeatureMatching 或 Translate），使用透視變換
            post_aligned_img = cv2.warpPerspective(post_img, H, (post_img.shape[1], post_img.shape[0]))
            warped_original_zeros = cv2.warpPerspective(original_zeros.astype(np.uint8), H, (post_img.shape[1], post_img.shape[0])).astype(bool)

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}_Aligned.png"), post_aligned_img)

        pre_img = cv2.imread(
            os.path.join(img_path, "have_label_dataset_preCC", "images", f"{patient_id}_{position}_{clinic_0}.png"),
            cv2.IMREAD_GRAYSCALE
        )
        if pre_img is None:
            print(f"錯誤: 無法讀取治療前影像 {patient_id}_{position}_{clinic_0}.png")
            return

        filled_cc = post_aligned_img.copy()
        fill_mask = (filled_cc == 0) & ~warped_original_zeros
        filled_cc[fill_mask] = pre_img[fill_mask]

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}_CC.png"), filled_cc)

        post_and_img = cv2.imread(
            os.path.join(img_path, "have_label_dataset_postCC", "and_images", f"{patient_id}_{position}_{clinic_3}.png"),
            cv2.IMREAD_GRAYSCALE
        )
        if post_and_img is None:
            print(f"錯誤: 無法讀取治療後and影像 {patient_id}_{position}_{clinic_3}.png")
            return

        if method_used == 'RigidAffine':
            post_and_aligned_img = cv2.warpAffine(post_and_img, H[:2], (post_and_img.shape[1], post_and_img.shape[0]))
        else:
            post_and_aligned_img = cv2.warpPerspective(post_and_img, H, (post_and_img.shape[1], post_and_img.shape[0]))

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}_and_Aligned.png"), post_and_aligned_img)

        pre_and_img = cv2.imread(
            os.path.join(img_path, "have_label_dataset_preCC", "and_images", f"{patient_id}_{position}_{clinic_0}.png"),
            cv2.IMREAD_GRAYSCALE
        )
        if pre_and_img is None:
            print(f"錯誤: 無法讀取治療前and影像 {patient_id}_{position}_{clinic_0}.png")
            return False

        filled_and = post_and_aligned_img.copy()
        filled_and[fill_mask] = pre_and_img[fill_mask]

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}.png"), filled_and)
        cv2.imwrite(os.path.join(sift_output_dir, f"{patient_id}_{position}_{clinic_3}.png"), filled_and)

        print(f"已處理完成: {patient_id}_{position}_{clinic_3}")
        return True
    
    except Exception as e:
        print(f"錯誤: 處理 CC 影像時發生異常: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def process_all_patients(csv_path, output_base_dir="scp_processing_visualization", enable_fill_cc=True):
    """處理所有病患的對位和CC層填補"""
    
    # 讀取病患資料
    patient_list, position_list, clinic_0_list, clinic_3_list = get_patient_data(csv_path)
    
    # 確保基礎輸出目錄存在
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    # 準備儲存結果的列表
    results = []
    
    # 參數設定
    data_date = '20250504'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_"+ data_date
    img_path = PATH + FILE + "/"
    
    # 處理每位病患
    for i in range(len(patient_list)):
        patient_id = patient_list[i]
        position = position_list[i]
        clinic_0 = clinic_0_list[i]
        clinic_3 = clinic_3_list[i]
        
        print(f"\n處理病患: {patient_id}_{position} ({i+1}/{len(patient_list)})")
        
        # 建立病患專屬輸出目錄
        patient_output_dir = os.path.join(output_base_dir, f"{patient_id}_{position}")
        if not os.path.exists(patient_output_dir):
            os.makedirs(patient_output_dir)
        
        # 讀取影像
        pre_SCP_path = os.path.join(img_path, "ALL/1", patient_id + "_"+ position + "_" + clinic_0 + ".png")
        post_SCP_path = os.path.join(img_path, "ALL/1", patient_id + "_"+ position + "_" + clinic_3 + ".png")
        
        pre_SCP_img = cv2.imread(pre_SCP_path, cv2.IMREAD_GRAYSCALE)
        if pre_SCP_img is None:
            print(f"  找不到治療前影像: {pre_SCP_path}")
            continue
            
        post_SCP_img = cv2.imread(post_SCP_path, cv2.IMREAD_GRAYSCALE)
        if post_SCP_img is None:
            print(f"  找不到治療後影像: {post_SCP_path}")
            continue
        
        # 處理對位
        try:
            result = process_scp_with_visualization(
                pre_SCP_path, 
                post_SCP_path, 
                patient_output_dir
            )
            
            if result is not None:
                H, pre_fovea, post_fovea, aligned_fovea, pre_dark_center, post_dark_center, method_used, translation, rotation_angle, scale = result
                # 檢查 H 矩陣和 fovea 位置的合理性
                if H is None or H.shape != (3, 3):
                    print(f"  對位失敗: 無效的轉換矩陣")
                    continue
                
                if aligned_fovea is None:
                    print(f"  對位失敗: 找不到對位後的 fovea 位置")
                    continue

                print(f"  使用的對位方法: {method_used}")

                # 計算評估指標
                aligned_post_path = os.path.join(patient_output_dir, '11_aligned_post.png')
                
                original_metrics, aligned_metrics = calculate_alignment_metrics(
                    pre_SCP_path,
                    post_SCP_path,
                    aligned_post_img_path=aligned_post_path,
                    H=H,
                    output_dir=os.path.join(patient_output_dir, "alignment_evaluation")
                )
                
                # 計算 Fovea alignment error
                if aligned_fovea is not None:
                    fovea_alignment_error = np.linalg.norm(np.array(pre_fovea) - np.array(aligned_fovea))
                else:
                    fovea_alignment_error = None
                
                # 收集結果
                patient_result = {
                    'PatientID': patient_id,
                    'Position': position,
                    'PreDate': clinic_0,
                    'PostDate': clinic_3,
                    'Method': method_used,  # 記錄使用的對位方法
                    'Translation': f"({translation[0]:.4f}, {translation[1]:.4f})",  # 記錄平移參數
                    'Rotation': f"{rotation_angle:.2f}°",  # 記錄旋轉角度
                    'Scale': f"X={scale[0]:.2f}, Y={scale[1]:.2f}",  # 記錄縮放比例
                    'Original_MSE': original_metrics.get('MSE') if original_metrics else None,
                    'Original_PSNR': original_metrics.get('PSNR') if original_metrics else None,
                    'Original_SSIM': original_metrics.get('SSIM') if original_metrics else None,
                    'Original_NCC': original_metrics.get('NCC') if original_metrics else None,
                    'Aligned_MSE': aligned_metrics.get('MSE') if aligned_metrics else None,
                    'Aligned_PSNR': aligned_metrics.get('PSNR') if aligned_metrics else None,
                    'Aligned_SSIM': aligned_metrics.get('SSIM') if aligned_metrics else None,
                    'Aligned_NCC': aligned_metrics.get('NCC') if aligned_metrics else None,
                    'Aligned_valid_pixels(%)': aligned_metrics.get('valid_pixels')/92416*100 if aligned_metrics else None,
                    'Fovea_alignment_error': fovea_alignment_error
                }
                
                results.append(patient_result)
                
                print(f"  對位處理成功！Fovea alignment error: {fovea_alignment_error:.2f} pixels")
                
                # 執行CC層的對位與填補
                if enable_fill_cc and method_used is not None:
                    try:
                        success = align_and_fill_cc_images(img_path, patient_id, position, clinic_0, clinic_3, H, method_used)
                        if success:
                            print(f"  CC層對位填補成功！")
                        else:
                            print(f"  CC層對位填補失敗")
                    except Exception as e:
                        print(f"  CC層對位填補失敗: {str(e)}")
            else:
                print(f"  處理失敗")

        
        except Exception as e:
            print(f"  處理錯誤: {str(e)}")
    
    # 將結果儲存到 Excel 並計算統計信息
    if results:
        df = pd.DataFrame(results)
        
        # 建立一個統計行
        stats_row = {'PatientID': '平均值', 'Position': ''}
        
        # 計算每個數值欄位的平均值和標準差
        numeric_columns = [
            'Original_MSE', 'Original_PSNR', 'Original_SSIM', 'Original_NCC', 
            'Aligned_MSE', 'Aligned_PSNR', 'Aligned_SSIM', 'Aligned_NCC', 
            'Aligned_valid_pixels(%)',
            'Fovea_alignment_error'
        ]
        
        # 計算平均值並添加到統計行
        for col in numeric_columns:
            stats_row[col] = df[col].mean()
            
        # 添加平均值行
        df_with_stats = pd.concat([df, pd.DataFrame([stats_row])], ignore_index=True)
        
        # 添加標準差行
        std_row = {'PatientID': '標準差', 'Position': ''}
        for col in numeric_columns:
            std_row[col] = df[col].std()
        
        df_with_stats = pd.concat([df_with_stats, pd.DataFrame([std_row])], ignore_index=True)
        
        # 儲存到 Excel 檔案
        output_excel_path = os.path.join(output_base_dir, "alignment_result.xlsx")
        df_with_stats.to_excel(output_excel_path, index=False)
        print(f"\n結果已儲存到: {output_excel_path}")
        
        # 顯示統計資訊
        print("\n=== 統計資訊 ===")
        print(f"總病患數: {len(patient_list)}")
        print(f"成功處理數: {len(results)}")
        print(f"成功率: {len(results)/len(patient_list)*100:.1f}%")
        
        # 統計不同對位方法的使用次數
        if 'Method' not in df.columns:
            # 如果沒有 Method 欄位，則需要添加它
            # 先在結果收集時加上 'Method': method_used
            print("\n注意: 結果中缺少 'Method' 欄位。請確保在 patient_result 中添加 'Method': method_used")
        else:
            method_counts = df['Method'].value_counts()
            print("\n=== 對位方法統計 ===")
            print(f"FeatureMatching: {method_counts.get('FeatureMatching', 0)} 位 ({method_counts.get('FeatureMatching', 0)/len(results)*100:.1f}%)")
            print(f"RigidAffine: {method_counts.get('RigidAffine', 0)} 位 ({method_counts.get('RigidAffine', 0)/len(results)*100:.1f}%)")
            print(f"Translate: {method_counts.get('Translate', 0)} 位 ({method_counts.get('Translate', 0)/len(results)*100:.1f}%)")

        if len(results) > 0:
            print(f"\nFovea alignment error 統計:")
            valid_errors = [r['Fovea_alignment_error'] for r in results if r['Fovea_alignment_error'] is not None]
            if valid_errors:
                print(f"  平均: {np.mean(valid_errors):.2f} pixels")
                print(f"  最小: {np.min(valid_errors):.2f} pixels")
                print(f"  最大: {np.max(valid_errors):.2f} pixels")
                print(f"  標準差: {np.std(valid_errors):.2f} pixels")

# Usage example
if __name__ == "__main__":
    csv_path = "../../Data/20250504_keep_list.xlsx"  # 使用正確的檔案名稱
    output_base_dir = "../../Data/PCV_20250504/SCP_processing_visualization"
    process_all_patients(csv_path, output_base_dir= output_base_dir, enable_fill_cc=True)