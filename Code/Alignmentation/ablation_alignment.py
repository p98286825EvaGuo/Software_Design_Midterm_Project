import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import pandas as pd
import math
import time
import logging
from datetime import datetime
import matplotlib

matplotlib.use('Agg')
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False  # 解決負號顯示問題

def setup_logging(output_dir):
    """設置日誌系統"""
    # 先確保輸出目錄存在
    os.makedirs(output_dir, exist_ok=True)
    
    log_file = os.path.join(output_dir, f'ablation_experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    # 清除之前的 logging 配置
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def pointMatch_direct(pre_img, post_img, pre_center, method=cv2.TM_CCOEFF_NORMED):
    """使用模板匹配進行影像對位"""
    h, w = pre_img.shape
    
    # 使用中心點周圍的區域作為模板
    template_size = min(w, h) // 2
    x_start = max(0, pre_center[0] - template_size // 2)
    y_start = max(0, pre_center[1] - template_size // 2)
    x_end = min(w, x_start + template_size)
    y_end = min(h, y_start + template_size)
    
    template = pre_img[y_start:y_end, x_start:x_end]
    template_h, template_w = template.shape
    
    if template_w < 10 or template_h < 10:
        return 0, 0
    
    res = cv2.matchTemplate(post_img, template, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    
    if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
        top_left = min_loc
    else:
        top_left = max_loc
    
    matched_center = (top_left[0] + template_w // 2, top_left[1] + template_h // 2)
    template_center = (x_start + template_w // 2, y_start + template_h // 2)
    
    shift_x = matched_center[0] - template_center[0]
    shift_y = matched_center[1] - template_center[1]
    
    return shift_x, shift_y

def extract_roi(image, center, size):
    """Extract ROI with specified center"""
    h, w = image.shape[:2]
    x1 = max(0, center[0] - size//2)
    y1 = max(0, center[1] - size//2)
    x2 = min(w, center[0] + size//2)
    y2 = min(h, center[1] + size//2)
    
    roi = np.zeros((size, size), dtype=image.dtype)
    roi_x1 = max(0, size//2 - center[0])
    roi_y1 = max(0, size//2 - center[1])
    roi_x2 = roi_x1 + (x2 - x1)
    roi_y2 = roi_y1 + (y2 - y1)
    
    roi[roi_y1:roi_y2, roi_x1:roi_x2] = image[y1:y2, x1:x2]
    return roi

def calculate_alignment_metrics(pre_img_path, post_img_path, aligned_post_img_path=None, H=None):
    """計算影像對位指標"""

    # 讀取影像
    pre_img = cv2.imread(pre_img_path, cv2.IMREAD_GRAYSCALE)
    post_img = cv2.imread(post_img_path, cv2.IMREAD_GRAYSCALE)
    
    if aligned_post_img_path and os.path.exists(aligned_post_img_path):
        aligned_post = cv2.imread(aligned_post_img_path, cv2.IMREAD_GRAYSCALE)
    else:
        aligned_post = post_img.copy()

    # 確保影像大小匹配
    if pre_img.shape != aligned_post.shape:
        aligned_post = cv2.resize(aligned_post, (pre_img.shape[1], pre_img.shape[0]))
    
    if pre_img.shape != post_img.shape:
        post_img_resized = cv2.resize(post_img, (pre_img.shape[1], pre_img.shape[0]))
    else:
        post_img_resized = post_img

    # 計算原始指標
    original_metrics = compute_metrics_excluding_black_regions(pre_img, post_img_resized)

    # 計算對位後指標
    if H is not None and H.shape == (3, 3):
        # 創建有效區域掩碼
        original_mask = np.ones_like(post_img, dtype=np.uint8)
        if H.shape == (2, 3):
            warped_mask = cv2.warpAffine(original_mask, H, (pre_img.shape[1], pre_img.shape[0]))
        else:
            warped_mask = cv2.warpPerspective(original_mask, H, (pre_img.shape[1], pre_img.shape[0]))
        
        aligned_mask = (warped_mask > 0).astype(np.uint8)
        black_regions = (aligned_post == 0).astype(np.uint8)
        aligned_mask = aligned_mask & (~black_regions)
    else:
        aligned_mask = np.ones_like(pre_img, dtype=np.uint8)

    aligned_metrics = compute_metrics_excluding_black_regions(pre_img, aligned_post, aligned_mask)

    return original_metrics, aligned_metrics

def align_and_fill_cc_images(img_path, patient_id, position, clinic_0, clinic_3, H, method_used, threshold_value="T_115_25"):
    """對齊並填補治療後的CC層影像"""
    try:
        # 創建輸出目錄
        sift_output_dir = os.path.join(img_path, "ground_truth", threshold_value, method_used, "SIFT_filled")
        sift_detail_output_dir = os.path.join(img_path, "ground_truth", threshold_value, method_used, "SIFT_filled_detail")
        os.makedirs(sift_output_dir, exist_ok=True)
        os.makedirs(sift_detail_output_dir, exist_ok=True)

        # 讀取治療後CC層影像
        post_cc_path = os.path.join(img_path, "have_label_dataset_postCC", "images", f"{patient_id}_{position}_{clinic_3}.png")
        post_img = cv2.imread(post_cc_path, cv2.IMREAD_GRAYSCALE)
        
        if post_img is None:
            print(f"錯誤: 無法讀取治療後影像 {post_cc_path}")
            return False

        original_zeros = (post_img == 0)
        
        # 確保 H 矩陣格式正確
        if H is None or H.shape != (3, 3):
            print(f"錯誤: 無效的轉換矩陣 H")
            return False
            
        if H.dtype != np.float32 and H.dtype != np.float64:
            H = H.astype(np.float32)

        # 應用變換
        if method_used == 'RigidAffine':
            post_aligned_img = cv2.warpAffine(post_img, H[:2], (post_img.shape[1], post_img.shape[0]))
            warped_original_zeros = cv2.warpAffine(original_zeros.astype(np.uint8), H[:2], (post_img.shape[1], post_img.shape[0])).astype(bool)
        else:
            post_aligned_img = cv2.warpPerspective(post_img, H, (post_img.shape[1], post_img.shape[0]))
            warped_original_zeros = cv2.warpPerspective(original_zeros.astype(np.uint8), H, (post_img.shape[1], post_img.shape[0])).astype(bool)

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}_Aligned.png"), post_aligned_img)

        # 讀取治療前CC層影像
        pre_cc_path = os.path.join(img_path, "have_label_dataset_preCC", "images", f"{patient_id}_{position}_{clinic_0}.png")
        pre_img = cv2.imread(pre_cc_path, cv2.IMREAD_GRAYSCALE)
        
        if pre_img is None:
            print(f"錯誤: 無法讀取治療前影像 {pre_cc_path}")
            return False

        # 填補CC層
        filled_cc = post_aligned_img.copy()
        fill_mask = (filled_cc == 0) & ~warped_original_zeros
        filled_cc[fill_mask] = pre_img[fill_mask]

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}_CC.png"), filled_cc)

        # 處理and影像
        threshold_path = f"and_images_threshold/{threshold_value}"
        post_and_path = os.path.join(img_path, "have_label_dataset_postCC", threshold_path, f"{patient_id}_{position}_{clinic_3}.png")
        post_and_img = cv2.imread(post_and_path, cv2.IMREAD_GRAYSCALE)
        
        if post_and_img is None:
            print(f"錯誤: 無法讀取治療後and影像 {post_and_path}")
            return False

        if method_used == 'RigidAffine':
            post_and_aligned_img = cv2.warpAffine(post_and_img, H[:2], (post_and_img.shape[1], post_and_img.shape[0]))
        else:
            post_and_aligned_img = cv2.warpPerspective(post_and_img, H, (post_and_img.shape[1], post_and_img.shape[0]))

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}_and_Aligned.png"), post_and_aligned_img)

        pre_and_path = os.path.join(img_path, "have_label_dataset_preCC", threshold_path, f"{patient_id}_{position}_{clinic_0}.png")
        pre_and_img = cv2.imread(pre_and_path, cv2.IMREAD_GRAYSCALE)
        
        if pre_and_img is None:
            print(f"錯誤: 無法讀取治療前and影像 {pre_and_path}")
            return False

        filled_and = post_and_aligned_img.copy()
        filled_and[fill_mask] = pre_and_img[fill_mask]

        cv2.imwrite(os.path.join(sift_detail_output_dir, f"{patient_id}_{position}_{clinic_3}.png"), filled_and)
        cv2.imwrite(os.path.join(sift_output_dir, f"{patient_id}_{position}_{clinic_3}.png"), filled_and)

        print(f"已處理完成: {patient_id}_{position}_{clinic_3}")
        return True
    
    except Exception as e:
        print(f"錯誤: 處理 CC 影像時發生異常: {str(e)}")
        return False

def check_H_range(H):
    """檢查H矩陣是否在合理範圍內"""
    if H is not None:
        translation = (H[0, 2], H[1, 2])
        rotation_angle = np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi
        scale_x = np.linalg.norm(H[:, 0])
        scale_y = np.linalg.norm(H[:, 1])
        
        # 檢查平移範圍
        if abs(translation[0]) > 304 // 4 or abs(translation[1]) > 304 // 4:
            return False
        
        # 檢查旋轉角度範圍
        if abs(rotation_angle) > 15:
            return False
        
        # 檢查縮放比例範圍
        if scale_x > 1.25 or scale_x < 0.75 or scale_y > 1.25 or scale_y < 0.75:
            return False
        
        return True
    else:
        return False

def alignment_strategy_pure_feature_matching(pts1, pts2, pre_fovea, post_fovea):
    """策略1: 純特徵匹配（不加對位限制）"""
    if len(pts1) >= 6:
        pts1 = np.float32(pts1)
        pts2 = np.float32(pts2)
        
        # 直接使用 RANSAC 計算 Homography，不檢查範圍
        H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        if H is not None and H.shape == (3, 3):
            method_used = 'PureFeatureMatching'
            print(f"使用 PureFeatureMatching 方法，有 {len(pts1)} 個匹配點")
            return H, method_used
    
    # 如果特徵點不足，使用簡單平移
    dx = pre_fovea[0] - post_fovea[0]
    dy = pre_fovea[1] - post_fovea[1]
    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
    method_used = 'PureFeatureMatching_Fallback'
    print(f"使用 PureFeatureMatching_Fallback 方法（特徵點不足），有 {len(pts1)} 個匹配點")
    return H, method_used

def alignment_strategy_feature_with_constraint(pts1, pts2, pre_fovea, post_fovea):
    """策略2: 特徵匹配+限制檢查，失敗時使用剛性轉換"""
    if len(pts1) >= 6:
        pts1 = np.float32(pts1)
        pts2 = np.float32(pts2)
        
        # 嘗試使用 RANSAC 計算 Homography
        H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        # 檢查 H 矩陣是否有效且在合理範圍內
        if H is not None and H.shape == (3, 3) and check_H_range(H):
            method_used = 'ConstrainedFeatureMatching'
            print(f"使用 ConstrainedFeatureMatching 方法，有 {len(pts1)} 個匹配點")
            return H, method_used
        else:
            print("特徵匹配變換超出合理範圍，使用剛性仿射變換")
            # Homography 不合理，使用剛性仿射變換
            H_partial, partial_mask = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
            
            if H_partial is not None and H_partial.shape == (2, 3):
                H = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
                method_used = 'ConstrainedFeatureMatching_RigidFallback'
                print(f"使用 ConstrainedFeatureMatching_RigidFallback 方法，有 {len(pts1)} 個匹配點")
                return H, method_used
    
    # 如果都失敗，使用簡單平移
    dx = pre_fovea[0] - post_fovea[0]
    dy = pre_fovea[1] - post_fovea[1]
    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
    method_used = 'ConstrainedFeatureMatching_TranslateFallback'
    print(f"使用 ConstrainedFeatureMatching_TranslateFallback 方法，有 {len(pts1)} 個匹配點")
    return H, method_used

def try_template_matching_fallback(pre_img, post_img, w, h):
    """嘗試模板匹配作為備用方案"""
    try:
        print("嘗試使用模板匹配...")
        # 使用pointMatch_direct函數進行模板匹配
        shift_x, shift_y = pointMatch_direct(pre_img, post_img, (w//2, h//2), method=cv2.TM_CCOEFF_NORMED)
        
        print(f"模板匹配結果: 平移量 ({shift_x:.2f}, {shift_y:.2f})")
        
        # 檢查模板匹配結果是否在120像素內
        if abs(shift_x) <= 120 and abs(shift_y) <= 120:
            print(f"模板匹配成功，平移量在合理範圍內")
            H = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float32)
            method_used = 'TemplateMatch'
            translation = (shift_x, shift_y)
            return H, method_used, translation
        else:
            print(f"模板匹配平移量超過120像素限制 ({shift_x:.2f}, {shift_y:.2f})")
            return None, None, None
            
    except Exception as e:
        print(f"模板匹配過程中發生錯誤: {str(e)}")
        return None, None, None

def alignment_strategy_three_level(pts1, pts2, pre_fovea, post_fovea, pre_img=None, post_img=None):
    """策略3: 改進的三層次系統（特徵匹配->剛性轉換->模板匹配->中央凹平移）"""
    
    # 第一層：特徵匹配
    if len(pts1) >= 6:
        pts1 = np.float32(pts1)
        pts2 = np.float32(pts2)
        
        # 先嘗試使用 RANSAC 計算 Homography
        H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        # 檢查 H 矩陣是否有效且在合理範圍內
        if H is not None and H.shape == (3, 3) and check_H_range(H):
            method_used = 'ThreeLevel_FeatureMatching'
            print(f"使用 ThreeLevel_FeatureMatching 方法，有 {len(pts1)} 個匹配點")
            return H, method_used
        else:
            print("特徵匹配變換超出合理範圍，嘗試剛性仿射變換")
            
            # 第二層：剛性仿射變換
            H_partial, partial_mask = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
            
            if H_partial is not None and H_partial.shape == (2, 3):
                H = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
                
                # 檢查 RigidAffine 變換是否在合理範圍內
                if check_H_range(H):
                    method_used = 'ThreeLevel_RigidAffine'
                    print(f"使用 ThreeLevel_RigidAffine 方法，有 {len(pts1)} 個匹配點")
                    return H, method_used
                else:
                    print("剛性仿射變換超出合理範圍，嘗試模板匹配")
                    # 進入第三層：模板匹配
            else:
                print("剛性變換失敗，嘗試模板匹配")
                # 進入第三層：模板匹配
                
    elif len(pts1) >= 3:
        pts1 = np.float32(pts1)
        pts2 = np.float32(pts2)
        
        # 點數不足 6 個，直接嘗試剛性變換
        H_partial, partial_mask = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.LMEDS)
        
        if H_partial is not None and H_partial.shape == (2, 3):
            H = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
            
            # 檢查 RigidAffine 變換是否在合理範圍內
            if check_H_range(H):
                method_used = 'ThreeLevel_RigidAffine'
                print(f"使用 ThreeLevel_RigidAffine 方法（點數少），有 {len(pts1)} 個匹配點")
                return H, method_used
            else:
                print("剛性仿射變換超出合理範圍，嘗試模板匹配")
                # 進入第三層：模板匹配
        else:
            print("剛性變換失敗，嘗試模板匹配")
            # 進入第三層：模板匹配
    else:
        print("匹配點太少，直接嘗試模板匹配")
        # 進入第三層：模板匹配
    
    # 第三層：模板匹配（如果有影像數據）
    if pre_img is not None and post_img is not None:
        h, w = pre_img.shape
        H, method_used, translation = try_template_matching_fallback(pre_img, post_img, w, h)
        
        if H is not None and method_used is not None:
            method_used = 'ThreeLevel_TemplateMatch'
            print(f"使用 ThreeLevel_TemplateMatch 方法，平移量: ({translation[0]:.2f}, {translation[1]:.2f})")
            return H, method_used
        else:
            print("模板匹配失敗或超過120像素限制，使用中央凹位置平移")
    else:
        print("無影像數據進行模板匹配，直接使用中央凹位置平移")
    
    # 第四層：中央凹位置平移（最後手段）
    dx = pre_fovea[0] - post_fovea[0]
    dy = pre_fovea[1] - post_fovea[1]
    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
    method_used = 'ThreeLevel_FoveaTranslate'
    print(f"使用 ThreeLevel_FoveaTranslate 方法，基於中央凹位置平移: ({dx:.2f}, {dy:.2f})")
    return H, method_used

# 同時修改其他兩個策略函數的簽名以保持一致性
def alignment_strategy_pure_feature_matching(pts1, pts2, pre_fovea, post_fovea, pre_img=None, post_img=None):
    """改進的純BRISK特徵匹配策略"""
    print("使用改進的純BRISK特徵匹配策略")
    try:
        # 使用預設參數（通常效果更好）
        brisk = cv2.BRISK_create()
        
        # 可選：輕微的CLAHE增強（不要太強）
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        pre_enhanced = clahe.apply(pre_img)
        post_enhanced = clahe.apply(post_img)
        
        # 特徵檢測
        kp1, desc1 = brisk.detectAndCompute(pre_enhanced, None)
        kp2, desc2 = brisk.detectAndCompute(post_enhanced, None)
        
        print(f"BRISK特徵點數: 治療前={len(kp1)}, 治療後={len(kp2)}")
        
        # 降低最小特徵點要求
        if desc1 is None or desc2 is None or len(kp1) < 5 or len(kp2) < 5:
            print("特徵點不足，返回identity matrix")
            return np.eye(3, dtype=np.float32), 'ImprovedPureFeatureMatching_BRISK_NoFeatures'
        
        # 特徵匹配
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        raw_matches = bf.knnMatch(desc1, desc2, k=2)
        
        # Lowe's ratio test
        good_matches = []
        for m in raw_matches:
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
                good_matches.append(m[0])
        
        print(f"匹配結果: 原始匹配={len(raw_matches)}, 良好匹配={len(good_matches)}")
        
        # 降低最小匹配點要求
        if len(good_matches) >= 4:  # 從6降到4
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            # 使用相同的RANSAC參數
            H, mask = cv2.findHomography(
                pts2, pts1, cv2.RANSAC, 
                ransacReprojThreshold=5.0, maxIters=2000, confidence=0.99
            )
            
            if H is not None and H.shape == (3, 3):
                # 移除嚴格的determinant檢查，或者放寬條件
                det = np.linalg.det(H[:2, :2])
                if 0.05 < det < 20.0:  # 放寬範圍
                    inliers = np.sum(mask) if mask is not None else 0
                    print(f"RANSAC成功: {len(good_matches)} 個匹配點，{inliers} 個內點")
                    return H, 'ImprovedPureFeatureMatching_BRISK_RANSAC'
                else:
                    print(f"變換矩陣det={det:.3f}超出範圍，但仍返回結果")
                    # 即使超出範圍也可以返回結果（根據實際需求決定）
                    return H, 'ImprovedPureFeatureMatching_BRISK_RANSAC_Relaxed'
        
        print("特徵匹配失敗，返回identity matrix")
        return np.eye(3, dtype=np.float32), 'ImprovedPureFeatureMatching_BRISK_Failed'
        
    except Exception as e:
        print(f"特徵匹配錯誤: {str(e)}")
        return np.eye(3, dtype=np.float32), 'ImprovedPureFeatureMatching_BRISK_Error'

def alignment_strategy_feature_with_constraint(pts1, pts2, pre_fovea, post_fovea, pre_img=None, post_img=None):
    """策略2: 特徵匹配+限制檢查，失敗時使用剛性轉換"""
    if len(pts1) >= 6:
        pts1 = np.float32(pts1)
        pts2 = np.float32(pts2)
        
        # 嘗試使用 RANSAC 計算 Homography
        H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        # 檢查 H 矩陣是否有效且在合理範圍內
        if H is not None and H.shape == (3, 3) and check_H_range(H):
            method_used = 'ConstrainedFeatureMatching'
            print(f"使用 ConstrainedFeatureMatching 方法，有 {len(pts1)} 個匹配點")
            return H, method_used
        else:
            print("特徵匹配變換超出合理範圍，使用剛性仿射變換")
            # Homography 不合理，使用剛性仿射變換
            H_partial, partial_mask = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
            
            if H_partial is not None and H_partial.shape == (2, 3):
                H = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
                method_used = 'ConstrainedFeatureMatching_RigidFallback'
                print(f"使用 ConstrainedFeatureMatching_RigidFallback 方法，有 {len(pts1)} 個匹配點")
                return H, method_used
    
    # 如果都失敗，嘗試模板匹配
    if pre_img is not None and post_img is not None:
        h, w = pre_img.shape
        H, method_used, translation = try_template_matching_fallback(pre_img, post_img, w, h)
        
        if H is not None and method_used is not None:
            method_used = 'ConstrainedFeatureMatching_TemplateMatch'
            print(f"使用 ConstrainedFeatureMatching_TemplateMatch 方法，平移量: ({translation[0]:.2f}, {translation[1]:.2f})")
            return H, method_used
    
    # 最後使用中央凹平移
    dx = pre_fovea[0] - post_fovea[0]
    dy = pre_fovea[1] - post_fovea[1]
    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
    method_used = 'ConstrainedFeatureMatching_FoveaFallback'
    print(f"使用 ConstrainedFeatureMatching_FoveaFallback 方法，有 {len(pts1)} 個匹配點")
    return H, method_used

# 修改主要的對位邏輯調用部分
def update_alignment_strategy_calls(pre_img, post_img, pts1, pts2, pre_fovea, post_fovea, alignment_strategy):
    """更新對位策略調用，傳遞影像參數"""
    
    print(f"使用對位策略: {alignment_strategy}")
    
    if alignment_strategy == 'pure_feature':
        H, method_used = alignment_strategy_pure_feature_matching(
            pts1, pts2, pre_fovea, post_fovea, pre_img, post_img
        )
    elif alignment_strategy == 'constrained_feature':
        H, method_used = alignment_strategy_feature_with_constraint(
            pts1, pts2, pre_fovea, post_fovea, pre_img, post_img
        )
    elif alignment_strategy == 'three_level':
        H, method_used = alignment_strategy_three_level(
            pts1, pts2, pre_fovea, post_fovea, pre_img, post_img
        )
    else:
        raise ValueError(f"Unknown alignment strategy: {alignment_strategy}")
    
    return H, method_used

def compute_metrics_excluding_black_regions(img1, img2, mask=None):
    """計算兩張影像的相似度指標，只考慮掩碼中有效的區域"""
    if mask is None:
        mask = np.ones_like(img2, dtype=np.uint8)

    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    # 只考慮掩碼中的有效像素
    img1_masked = img1[mask > 0]
    img2_masked = img2[mask > 0]

    # 如果有效像素太少，返回None
    if len(img1_masked) < 100:
        return None

    # 計算均方誤差
    mse = np.mean((img1_masked - img2_masked) ** 2)
    
    # 計算PSNR
    psnr_value = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
    
    # 計算SSIM（使用掩碼）
    ssim_value = ssim(img1, img2, data_range=255, mask=mask)
    
    # 計算標準化互相關係數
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

def calculate_filling_ratio(original_post_img, aligned_post_img, H):
    """計算填補比例"""
    # 計算原始黑色像素
    original_zeros = (original_post_img == 0)
    
    # 計算變換後的黑色像素（新增的黑色區域）
    if H.shape == (2, 3):
        warped_original_zeros = cv2.warpAffine(original_zeros.astype(np.uint8), H, 
                                               (original_post_img.shape[1], original_post_img.shape[0])).astype(bool)
    else:
        warped_original_zeros = cv2.warpPerspective(original_zeros.astype(np.uint8), H, 
                                                    (original_post_img.shape[1], original_post_img.shape[0])).astype(bool)
    
    # 新增的黑色像素（需要填補的區域）
    aligned_zeros = (aligned_post_img == 0)
    filled_pixels = aligned_zeros & ~warped_original_zeros
    
    # 計算填補比例
    total_pixels = original_post_img.size
    filled_count = np.sum(filled_pixels)
    filling_ratio = (filled_count / total_pixels) * 100
    
    return filling_ratio, filled_count, np.sum(warped_original_zeros)

def process_scp_with_visualization(pre_img_path, post_img_path, output_dir, alignment_strategy='three_level'):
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

        # Calculate and merge multi-scale density maps
        pre_density_maps = []
        post_density_maps = []
        for kernel_size in kernel_sizes:
            pre_density_single = cv2.boxFilter(pre_binary_filtered.astype(np.float32), -1, (kernel_size, kernel_size))
            post_density_single = cv2.boxFilter(post_binary_filtered.astype(np.float32), -1, (kernel_size, kernel_size))
            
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
            
           # 步驟 1: 如果沒有提供密度圖，則直接計算
            if density_map is None:
                # 不反轉，直接計算血管密度（較高的值表示更多血管）
                kernel_sizes = [30, 50, 70]
                density_maps = []
                for kernel_size in kernel_sizes:
                    density_single = cv2.boxFilter(binary_filtered.astype(np.float32), -1, (kernel_size, kernel_size))
                    density_single = cv2.normalize(density_single, None, 0, 1, cv2.NORM_MINMAX)
                    density_maps.append(density_single)
                
                density_map = np.mean(density_maps, axis=0)
            
            # 步驟 2: 尋找黑色區域（血管較少的區域）
            contours, _ = cv2.findContours(binary_filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            best_contour = None
            best_score = float('inf')  # 初始為無限大，因為我們尋找最小值
            
            # 步驟 3: 評估每個輪廓
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # 黃斑部大小約束
                if 1000 < area < 200000:
                    # 獲取最小外接圓
                    (cx, cy), radius = cv2.minEnclosingCircle(contour)
                    cx, cy = int(cx), int(cy)
                    
                    # 位置約束 - 必須在中央區域
                    if abs(cx - center_x) < w * 0.4 and abs(cy - center_y) < h * 0.4:
                        # 計算圓度
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area / (perimeter * perimeter)
                        else:
                            circularity = 0
                        
                        # 位置得分
                        distance_from_center = np.sqrt((cx - center_x)**2 + (cy - center_y)**2)
                        max_distance = np.sqrt(center_x**2 + center_y**2)
                        position_score = distance_from_center / max_distance  # 較小較好
                        
                        # 取得平均密度 - 黃斑部應該具有低密度
                        mask = np.zeros_like(image)
                        cv2.drawContours(mask, [contour], -1, 255, -1)
                        mean_density = cv2.mean(density_map, mask=mask)[0]
                        
                        # 密度得分 - 較低較好
                        density_score = mean_density
                        
                        # 大小得分 - 優先中等大小
                        optimal_size = 15000
                        size_score = abs(area - optimal_size) / optimal_size
                        
                        # 綜合得分 - 越低越好
                        score = (density_score * 0.7 + 
                                (1 - circularity) * 0.025 + 
                                position_score * 0.25 + 
                                size_score * 0.025)
                        
                        if score < best_score:  # 選擇最低分數
                            best_score = score
                            best_contour = contour
            
            # 步驟 4: 處理最佳輪廓
            if best_contour is not None:
                (cx, cy), radius = cv2.minEnclosingCircle(best_contour)
                cx, cy = int(cx), int(cy)
                radius = int(radius)
                
                # 使用局部最小密度精確定位黃斑部中心
                search_radius = max(10, radius // 3)
                x1 = max(0, cx - search_radius)
                y1 = max(0, cy - search_radius)
                x2 = min(w, cx + search_radius)
                y2 = min(h, cy + search_radius)
                
                roi_density = density_map[y1:y2, x1:x2]
                if roi_density.size > 0:
                    # 尋找最小密度位置（黃斑部有最低密度）
                    min_pos = np.unravel_index(np.argmin(roi_density), roi_density.shape)
                    final_center = (x1 + min_pos[1], y1 + min_pos[0])
                else:
                    final_center = (cx, cy)
                
                return final_center, (cx, cy), 0, radius
            
            # 備用方案: 找全域最小密度
            min_density_pos = np.unravel_index(np.argmin(density_map), density_map.shape)
            fallback_center = (min_density_pos[1], min_density_pos[0])
            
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
            axes[0, 2].set_title('3. Density (low=fovea)')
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
        # 繪製紫色圓圈並添加標籤
        cv2.circle(fovea_comparison_post, post_dark_center, 10, (255, 0, 255), 2)
        cv2.putText(fovea_comparison_post, "dark center", (post_dark_center[0] + 15, post_dark_center[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

        # 繪製紅色圓圈並添加標籤
        cv2.circle(fovea_comparison_post, post_fovea, 8, (0, 0, 255), 2)
        cv2.putText(fovea_comparison_post, "fovea", (post_fovea[0] + 15, post_fovea[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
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

        # Mark final fovea location (red)
        # cv2.circle(pre_with_fovea, pre_fovea, 8, (0, 0, 255), 2)  
        cv2.circle(pre_with_fovea, pre_fovea, 2, (0, 255, 0), -1)  
        # cv2.circle(post_with_fovea, post_fovea, 8, (0, 0, 255), 2)
        cv2.circle(post_with_fovea, post_fovea, 2, (0, 255, 0), -1)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_pre_2.png'), pre_with_fovea)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_post_2.png'), post_with_fovea)
        
        # Show search radius
        cv2.circle(pre_with_fovea, pre_dark_center, 30, (255, 255, 0), 1)  # Cyan search range
        cv2.circle(post_with_fovea, post_dark_center, 30, (255, 255, 0), 1)
        
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_pre.png'), pre_with_fovea)
        cv2.imwrite(os.path.join(output_dir, '05_fovea_detection_post.png'), post_with_fovea)
        
        # Create detailed fovea detection explanation diagram
        fovea_explanation = cv2.cvtColor(pre_img, cv2.COLOR_GRAY2BGR)
        cv2.circle(fovea_explanation, pre_dark_center, 10, (255, 0, 255), -1)  # Magenta fill
        cv2.putText(fovea_explanation, "Largest Dark Area", (pre_dark_center[0]+20, pre_dark_center[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.circle(fovea_explanation, pre_fovea, 8, (0, 0, 255), -1)  # Red fill
        cv2.putText(fovea_explanation, "Final Fovea", (pre_fovea[0]+20, pre_fovea[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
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
        # 準備匹配點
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

        # 根據選擇的策略計算變換矩陣 (新增部分)
        print(f"使用對位策略: {alignment_strategy}")
        if alignment_strategy == 'pure_feature':
            H, method_used = alignment_strategy_pure_feature_matching(
                pts1, pts2, pre_fovea, post_fovea, pre_img, post_img
            )
        elif alignment_strategy == 'constrained_feature':
            H, method_used = alignment_strategy_feature_with_constraint(
                pts1, pts2, pre_fovea, post_fovea, pre_img, post_img
            )
        elif alignment_strategy == 'three_level':
            H, method_used = alignment_strategy_three_level(
                pts1, pts2, pre_fovea, post_fovea, pre_img, post_img
            )
        else:
            raise ValueError(f"Unknown alignment strategy: {alignment_strategy}")
        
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
        
        return H, pre_fovea, post_fovea, aligned_fovea, pre_dark_center, post_dark_center, method_used, translation, rotation_angle, (scale_x, scale_y), alignment_strategy
    
    except Exception as e:
        import traceback
        print(f"處理影像時發生錯誤: {str(e)}")
        traceback.print_exc()
        return None
    
def process_all_patients_ablation(csv_path, img_path, output_base_dir="ablation_study", strategies=['pure_feature', 'constrained_feature', 'three_level'], enable_fill_cc=True, threshold_value="T_115_25"):
    """
    執行所有病患的消融實驗
    
    參數:
        csv_path: 病患資料路徑
        img_path: 影像根目錄路徑 (新增)
        output_base_dir: 輸出基礎目錄
        strategies: 要測試的對位策略列表
        enable_fill_cc: 是否進行CC層填補
        threshold_value: 閾值參數
    """
    from tools import get_patient_data
    
    # 設置日誌
    logger = setup_logging(output_base_dir)
    
    # 讀取病患資料
    patient_list, position_list, clinic_0_list, clinic_3_list = get_patient_data(csv_path)
    
    # 策略名稱對應
    strategy_names = {
        'pure_feature': 'Only Feature Matching',
        'constrained_feature': 'Constrained Feature Matching', 
        'three_level': 'Three-Level System'
    }
    
    # 為每種策略準備結果
    all_results = {strategy: [] for strategy in strategies}
    
    logger.info(f"開始消融實驗，測試策略: {[strategy_names[s] for s in strategies]}")
    logger.info(f"總病患數: {len(patient_list)}")
    
    # 創建進度追蹤
    total_tasks = len(patient_list) * len(strategies)
    completed_tasks = 0
    start_time = time.time()
    
    # 處理每位病患
    for i in range(len(patient_list)):
        patient_id = patient_list[i]
        position = position_list[i]
        clinic_0 = clinic_0_list[i]
        clinic_3 = clinic_3_list[i]
        
        logger.info(f"處理病患: {patient_id}_{position} ({i+1}/{len(patient_list)})")
        
        # 建立影像路徑
        pre_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
        post_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        
        # 檢查影像是否存在
        if not os.path.exists(pre_SCP_path) or not os.path.exists(post_SCP_path):
            logger.warning(f"跳過：影像檔案不存在")
            completed_tasks += len(strategies)
            continue
        
        # 對每種策略進行測試
        for strategy in strategies:
            logger.info(f"  測試策略: {strategy_names[strategy]}")
            
            try:
                # 建立策略專用輸出目錄
                strategy_output_dir = os.path.join(output_base_dir, strategy, f"{patient_id}_{position}")
                os.makedirs(strategy_output_dir, exist_ok=True)
                
                # 處理對位 (修正函數名稱)
                result = process_scp_with_visualization(
                    pre_SCP_path, 
                    post_SCP_path, 
                    strategy_output_dir,
                    alignment_strategy=strategy
                )
                
                if result is not None:
                    H, pre_fovea, post_fovea, aligned_fovea, pre_dark_center, post_dark_center, method_used, translation, rotation_angle, scale, used_strategy = result
                    
                    logger.info(f"    成功: 方法={method_used}")
                    
                    # 計算評估指標
                    aligned_post_path = os.path.join(strategy_output_dir, '11_aligned_post.png')
                    original_metrics, aligned_metrics = calculate_alignment_metrics(
                        pre_SCP_path,
                        post_SCP_path,
                        aligned_post_img_path=aligned_post_path,
                        H=H
                    )
                    
                    # 計算填補比例
                    original_post_img = cv2.imread(post_SCP_path, cv2.IMREAD_GRAYSCALE)
                    aligned_post_img = cv2.imread(aligned_post_path, cv2.IMREAD_GRAYSCALE)
                    
                    if original_post_img is not None and aligned_post_img is not None:
                        filling_ratio, filled_count, original_black_count = calculate_filling_ratio(
                            original_post_img, aligned_post_img, H
                        )
                    else:
                        filling_ratio = filled_count = original_black_count = None
                    
                    # 計算 Fovea alignment error
                    fovea_alignment_error = np.linalg.norm(np.array(pre_fovea) - np.array(aligned_fovea)) if aligned_fovea is not None else None
                    
                    # 收集結果
                    patient_result = {
                        'PatientID': patient_id,
                        'Position': position,
                        'PreDate': clinic_0,
                        'PostDate': clinic_3,
                        'Strategy': strategy,
                        'Method': method_used,
                        'Translation_X': translation[0],
                        'Translation_Y': translation[1],
                        'Total_Translation': np.linalg.norm(translation),
                        'Rotation_Angle': rotation_angle,
                        'Scale_X': scale[0],
                        'Scale_Y': scale[1],
                        'Unaligned_MSE': original_metrics.get('MSE') if original_metrics else None,
                        'Unaligned_PSNR': original_metrics.get('PSNR') if original_metrics else None,
                        'Unaligned_SSIM': original_metrics.get('SSIM') if original_metrics else None,
                        'Unaligned_NCC': original_metrics.get('NCC') if original_metrics else None,
                        'Aligned_MSE': aligned_metrics.get('MSE') if aligned_metrics else None,
                        'Aligned_PSNR': aligned_metrics.get('PSNR') if aligned_metrics else None,
                        'Aligned_SSIM': aligned_metrics.get('SSIM') if aligned_metrics else None,
                        'Aligned_NCC': aligned_metrics.get('NCC') if aligned_metrics else None,
                        'Valid_Pixels_Ratio': aligned_metrics.get('valid_pixels')/92416*100 if aligned_metrics else None,
                        'Filling_Ratio': filling_ratio,
                        'Filled_Pixels': filled_count,
                        'Original_Black_Pixels': original_black_count,
                        'Fovea_Alignment_Error': fovea_alignment_error
                    }
                    
                    all_results[strategy].append(patient_result)
                    
                    # 執行CC層填補（如果啟用）
                    if enable_fill_cc:
                        try:
                            success = align_and_fill_cc_images(
                                img_path, patient_id, position, clinic_0, clinic_3, H, method_used, threshold_value
                            )
                            if success:
                                logger.info(f"    CC層填補成功")
                        except Exception as e:
                            logger.warning(f"    CC層填補失敗: {str(e)}")
                
                else:
                    logger.warning(f"    失敗: 處理錯誤")
                    
            except Exception as e:
                logger.error(f"    錯誤: {str(e)}")
            
            # 更新進度
            completed_tasks += 1
            progress = (completed_tasks / total_tasks) * 100
            elapsed_time = time.time() - start_time
            
            if completed_tasks > 0:
                avg_time_per_task = elapsed_time / completed_tasks
                remaining_tasks = total_tasks - completed_tasks
                estimated_remaining = avg_time_per_task * remaining_tasks
                
                logger.info(f"進度: {completed_tasks}/{total_tasks} ({progress:.1f}%), 預估剩餘: {estimated_remaining/60:.1f} 分鐘")
    
    # 生成消融實驗報告
    generate_ablation_report(all_results, strategy_names, output_base_dir)
    
    return all_results

def generate_ablation_report(all_results, strategy_names, output_dir):
    """生成消融實驗的詳細比較報告"""
    
    print(f"\n=== 生成消融實驗報告 ===")
    
    # 確保輸出目錄存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 生成每個策略的詳細結果
    for strategy, results in all_results.items():
        if not results:
            print(f"策略 {strategy_names[strategy]} 沒有結果")
            continue
        
        print(f"策略 {strategy_names[strategy]}: {len(results)} 個成功案例")
        
        # 保存詳細結果
        df_detailed = pd.DataFrame(results)
        detailed_path = os.path.join(output_dir, f'{strategy}_detailed_results.xlsx')
        df_detailed.to_excel(detailed_path, index=False)
    
    # 2. 生成論文風格的比較表格
    create_paper_style_table(all_results, strategy_names, output_dir)
    
    # 3. 生成視覺化圖表
    create_comprehensive_visualizations(all_results, strategy_names, output_dir)
    
    print(f"消融實驗報告已生成到: {output_dir}")

def create_paper_style_table(all_results, strategy_names, output_dir):
    """創建論文風格的比較表格"""
    table_data = []
    
    for strategy, results in all_results.items():
        if not results:
            continue
        
        # 計算主要指標的均值和標準差
        ncc_values = [r['Aligned_NCC'] for r in results if r['Aligned_NCC'] is not None]
        ssim_values = [r['Aligned_SSIM'] for r in results if r['Aligned_SSIM'] is not None]
        psnr_values = [r['Aligned_PSNR'] for r in results if r['Aligned_PSNR'] is not None]
        filling_values = [r['Filling_Ratio'] for r in results if r['Filling_Ratio'] is not None]
        
        # 格式化為 mean ± std 的形式
        def format_metric(values, decimals=2):
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                return f"{mean_val:.{decimals}f} ±{std_val:.{decimals}f}"
            return "N/A"
        
        table_data.append({
            'Method': strategy_names[strategy],
            'Cases': len(results),
            'NCC': format_metric(ncc_values, 2),
            'SSIM': format_metric(ssim_values, 2),
            'PSNR': format_metric(psnr_values, 2),
            'Filling_Ratio(%)': format_metric(filling_values, 2)
        })
    
    # 保存為Excel表格
    df_table = pd.DataFrame(table_data)
    table_path = os.path.join(output_dir, 'paper_style_comparison.xlsx')
    df_table.to_excel(table_path, index=False)
    
    # 也保存為純文本格式
    with open(os.path.join(output_dir, 'paper_style_comparison.txt'), 'w', encoding='utf-8') as f:
        f.write("消融實驗結果比較\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"{'Method':<25} {'Cases':<8} {'NCC':<15} {'SSIM':<15} {'PSNR':<15} {'Filling(%)':<15}\n")
        f.write("-" * 80 + "\n")
        
        for _, row in df_table.iterrows():
            f.write(f"{row['Method']:<25} {row['Cases']:<8} {row['NCC']:<15} {row['SSIM']:<15} {row['PSNR']:<15} {row['Filling_Ratio(%)']:<15}\n")
    
    print(f"論文風格表格已保存")

def create_comprehensive_visualizations(all_results, strategy_names, output_dir):
    """創建全面的視覺化比較圖"""
    
    # 主要指標箱型圖比較
    metrics = ['Aligned_NCC', 'Aligned_SSIM', 'Aligned_PSNR', 'Filling_Ratio']
    metric_labels = ['NCC', 'SSIM', 'PSNR', 'Filling Ratio (%)']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    colors = ['lightblue', 'lightgreen', 'lightcoral']
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[i]
        
        strategy_data = []
        strategy_labels = []
        
        for strategy, results in all_results.items():
            if results:
                values = [r[metric] for r in results if r[metric] is not None]
                if values:
                    strategy_data.append(values)
                    strategy_labels.append(strategy_names[strategy])
        
        if strategy_data:
            bp = ax.boxplot(strategy_data, labels=strategy_labels, patch_artist=True)
            
            for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
                patch.set_facecolor(color)
            
            ax.set_title(f'{label} Comparison', fontsize=14, fontweight='bold')
            ax.set_ylabel(label, fontsize=12)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_metrics_boxplots.png'), dpi=300, bbox_inches='tight')
    plt.close()

# 主要執行函數
if __name__ == "__main__":
    # 設定參數
    data_date = '20250622'
    exp_date = '20250815'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_" + exp_date
    img_path = PATH + FILE + "/"
    
    csv_path = f"../../Data/{data_date}_keep_list.xlsx"
    threshold_value = "T_115_25"
    
    # 消融實驗設定
    strategies_to_test = ['pure_feature', 'constrained_feature', 'three_level']
    output_base_dir = f"../../Data/PCV_{exp_date}/ablation_study_{threshold_value}"
    
    print("開始執行消融實驗...")
    print(f"測試策略: {strategies_to_test}")
    
    # 執行消融實驗 (修正參數傳遞)
    results = process_all_patients_ablation(
        csv_path=csv_path,
        img_path=img_path,  # 添加這個參數
        output_base_dir=output_base_dir,
        strategies=strategies_to_test,
        enable_fill_cc=True,
        threshold_value=threshold_value
    )
    
    print("\n消融實驗完成！")
    print("請查看輸出目錄中的結果文件：")
    print(f"- 詳細結果: {output_base_dir}/[strategy]_detailed_results.xlsx")
    print(f"- 論文表格: {output_base_dir}/paper_style_comparison.xlsx")
    print(f"- 日誌文件: {output_base_dir}/ablation_experiment_*.log")