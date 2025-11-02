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
plt.rcParams['axes.unicode_minus'] = False

def setup_logging(output_dir):
    """設置日誌系統"""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, f'scp_comparison_experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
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

class OptimizedFeatureMatchingComparator:
    """使用AKAZE_BruteForce方法的特徵匹配比較器"""
    
    def __init__(self):
        self.feature_methods = {
            'AKAZE': self._create_akaze_detector
        }
        
        self.matching_strategies = {
            'BruteForce': self._brute_force_matching
        }
    
    def _create_akaze_detector(self):
        """創建AKAZE檢測器和描述子"""
        detector = cv2.AKAZE_create()
        return detector, detector, 'HAMMING'
    
    def detect_and_compute_features(self, image, feature_method='AKAZE'):
        """檢測並計算特徵點和描述子"""
        start_time = time.time()
        
        try:
            detector, descriptor, distance_type = self.feature_methods[feature_method]()
            keypoints, descriptors = detector.detectAndCompute(image, None)
            computation_time = time.time() - start_time
            return keypoints, descriptors, computation_time, distance_type
        except Exception as e:
            print(f"{feature_method} 特徵檢測失敗: {str(e)}")
            return [], None, 0.0, 'HAMMING'
    
    def _brute_force_matching(self, desc1, desc2, distance_type, keypoints1, keypoints2):
        """AKAZE暴力匹配策略：直接使用BF matcher + ratio test，不進行RANSAC過濾"""
        start_time = time.time()
        
        if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
            return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'BruteForce', 'inliers': 0}
        
        try:
            # 根據描述子類型選擇匹配器
            if distance_type == 'HAMMING':
                matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            else:
                matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            
            # 進行KNN匹配
            raw_matches = matcher.knnMatch(desc1, desc2, k=2)
            
            # 應用Lowe's ratio test（較寬鬆的閾值）
            good_matches = []
            for m in raw_matches:
                if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:
                    good_matches.append(m[0])
            
            matching_time = time.time() - start_time
            
            # 暴力匹配策略：如果有足夠的匹配點，直接計算homography（不用RANSAC）
            H = None
            inliers = 0
            if len(good_matches) >= 4:
                try:
                    pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    
                    # 使用最小二乘法計算homography（不使用RANSAC）
                    H = cv2.findHomography(pts2, pts1, cv2.LMEDS)[0]
                    inliers = len(good_matches)  # 暴力匹配把所有good matches當作inliers
                    
                except Exception as e:
                    print(f"      Homography計算失敗: {str(e)}")
                    H = None
                    inliers = 0
            
            matching_info = {
                'matching_time': matching_time,
                'raw_matches': len(raw_matches),
                'good_matches': len(good_matches),
                'strategy': 'BruteForce',
                'inliers': inliers
            }
            
            return good_matches, H, matching_info
            
        except Exception as e:
            print(f"AKAZE暴力匹配失敗: {str(e)}")
            return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'BruteForce', 'inliers': 0}

def pointMatch_direct(pre_img, post_img, pre_center, method=cv2.TM_CCOEFF_NORMED):
    """模板匹配函數"""
    h, w = pre_img.shape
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

def check_translation_range(H, max_translation=100):
    """檢查平移距離是否在指定範圍內"""
    if H is None or H.shape != (3, 3):
        return False
    
    translation_x = H[0, 2]
    translation_y = H[1, 2]
    total_translation = np.sqrt(translation_x**2 + translation_y**2)
    
    return total_translation <= max_translation

def compute_metrics_excluding_black_regions(img1, img2, mask=None):
    """計算影像相似度指標"""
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

def is_alignment_successful(H, method_detail):
    """判斷對位是否成功（非超出限制或錯誤）"""
    # 失敗的method_detail關鍵字
    failure_keywords = [
        'NoFeatures', 'ExceedLimit', 'Failed', 'Error', 
        'GiveUp', 'AllFailed', 'identity', 'Identity'
    ]
    
    # 檢查是否為identity matrix
    if np.allclose(H, np.eye(3)):
        return False
    
    # 檢查method_detail是否包含失敗關鍵字
    for keyword in failure_keywords:
        if keyword in method_detail:
            return False
    
    return True

def record_failure_reason(stats_dict, method_detail):
    """記錄失敗原因到統計字典"""
    if method_detail not in stats_dict['failed_reasons']:
        stats_dict['failed_reasons'][method_detail] = 0
    stats_dict['failed_reasons'][method_detail] += 1

# ===== 三種對位策略 =====

def pure_feature_matching_strategy(pre_img, post_img):
    """策略1: 純AKAZE特徵匹配（100pixel限制）"""
    print("使用Pure Feature Matching策略（AKAZE_BruteForce，100pixel限制）")
    
    try:
        # 使用feature_comparison_test的影像增強
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        pre_enhanced = clahe.apply(pre_img)
        post_enhanced = clahe.apply(post_img)
        
        # 使用AKAZE_BruteForce特徵匹配器
        comparator = OptimizedFeatureMatchingComparator()
        
        # 特徵檢測
        kp1, desc1, _, distance_type = comparator.detect_and_compute_features(pre_enhanced, 'AKAZE')
        kp2, desc2, _, _ = comparator.detect_and_compute_features(post_enhanced, 'AKAZE')
        
        print(f"AKAZE特徵點數: 治療前={len(kp1)}, 治療後={len(kp2)}")
        
        if desc1 is None or desc2 is None or len(kp1) < 4 or len(kp2) < 4:
            print("特徵點不足，返回identity matrix")
            return np.eye(3, dtype=np.float32), 'Pure_AKAZE_NoFeatures'
        
        # 使用AKAZE_BruteForce匹配
        matches, H, match_info = comparator._brute_force_matching(desc1, desc2, distance_type, kp1, kp2)
        
        print(f"匹配結果: 原始匹配={match_info['raw_matches']}, "
              f"良好匹配={match_info['good_matches']}, 內點={match_info['inliers']}")
        
        if H is not None and H.shape == (3, 3):
            # 檢查平移距離是否在100pixel範圍內
            translation_distance = np.sqrt(H[0, 2]**2 + H[1, 2]**2)
            
            if translation_distance <= 100:
                inliers = match_info['inliers']
                print(f"純AKAZE特徵匹配成功: {match_info['good_matches']} 個匹配點，{inliers} 個內點，平移距離={translation_distance:.1f}px")
                return H, 'Pure_AKAZE_BruteForce'
            else:
                print(f"純AKAZE特徵匹配平移距離 {translation_distance:.1f} > 100pixel，不匹配")
                return np.eye(3, dtype=np.float32), 'Pure_AKAZE_ExceedLimit'
        
        print("純AKAZE特徵匹配失敗，返回identity matrix")
        return np.eye(3, dtype=np.float32), 'Pure_AKAZE_Failed'
        
    except Exception as e:
        print(f"純AKAZE特徵匹配錯誤: {str(e)}")
        return np.eye(3, dtype=np.float32), 'Pure_AKAZE_Error'

def constrained_feature_matching_strategy(pre_img, post_img):
    """策略2: 限制特徵匹配（100pixel限制，不限角度和縮放）"""
    print("使用Constrained Feature Matching策略（AKAZE_BruteForce）")
    
    try:
        # 使用feature_comparison_test的影像增強
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        pre_enhanced = clahe.apply(pre_img)
        post_enhanced = clahe.apply(post_img)
        
        # 使用AKAZE_BruteForce特徵匹配器
        comparator = OptimizedFeatureMatchingComparator()
        
        # 特徵檢測
        kp1, desc1, _, distance_type = comparator.detect_and_compute_features(pre_enhanced, 'AKAZE')
        kp2, desc2, _, _ = comparator.detect_and_compute_features(post_enhanced, 'AKAZE')
        
        print(f"AKAZE特徵點數: 治療前={len(kp1)}, 治療後={len(kp2)}")
        
        if desc1 is None or desc2 is None or len(kp1) < 4 or len(kp2) < 4:
            print("特徵點不足，使用影像中心對位")
            h, w = pre_img.shape
            dx = dy = 0  # 影像中心對位（無平移）
            H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)
            return H, 'Constrained_AKAZE_NoFeatures'
        
        # 第一步：嘗試完整的AKAZE特徵匹配
        matches, H, match_info = comparator._brute_force_matching(desc1, desc2, distance_type, kp1, kp2)
        
        print(f"特徵匹配結果: 原始匹配={match_info['raw_matches']}, "
              f"良好匹配={match_info['good_matches']}, 內點={match_info['inliers']}")
        
        if H is not None and H.shape == (3, 3):
            # 檢查平移距離（不限制角度和縮放）
            if check_translation_range(H, max_translation=100):
                print(f"AKAZE特徵匹配成功且在100pixel範圍內")
                return H, 'Constrained_AKAZE_Feature'
            else:
                translation_distance = np.sqrt(H[0, 2]**2 + H[1, 2]**2)
                print(f"AKAZE特徵匹配平移距離 {translation_distance:.1f} > 100pixel，嘗試剛性變換")
        
        # 第二步：嘗試剛性仿射變換
        if len(matches) >= 3:
            try:
                pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                
                H_partial, _ = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
                
                if H_partial is not None and H_partial.shape == (2, 3):
                    H_rigid = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
                    
                    if check_translation_range(H_rigid, max_translation=100):
                        print(f"剛性變換成功且在100pixel範圍內")
                        return H_rigid, 'Constrained_AKAZE_Rigid'
                    else:
                        translation_distance = np.sqrt(H_rigid[0, 2]**2 + H_rigid[1, 2]**2)
                        print(f"剛性變換平移距離 {translation_distance:.1f} > 100pixel，放棄匹配")
                        
            except Exception as e:
                print(f"剛性變換失敗: {str(e)}")
        
        # 第三步：超過範圍則放棄匹配，返回identity matrix
        print("所有方法均超過100pixel限制，放棄匹配")
        return np.eye(3, dtype=np.float32), 'Constrained_AKAZE_GiveUp'
        
    except Exception as e:
        print(f"限制AKAZE特徵匹配錯誤: {str(e)}")
        return np.eye(3, dtype=np.float32), 'Constrained_AKAZE_Error'

def three_level_strategy(pre_img, post_img):
    """策略3: 三層次系統（AKAZE特徵匹配->剛性轉換->模板匹配）"""
    print("使用Three Level策略（AKAZE_BruteForce->剛性->模板，100pixel限制）")
    
    try:
        # 使用feature_comparison_test的影像增強
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        pre_enhanced = clahe.apply(pre_img)
        post_enhanced = clahe.apply(post_img)
        
        # 使用AKAZE_BruteForce特徵匹配器
        comparator = OptimizedFeatureMatchingComparator()
        
        # 特徵檢測
        kp1, desc1, _, distance_type = comparator.detect_and_compute_features(pre_enhanced, 'AKAZE')
        kp2, desc2, _, _ = comparator.detect_and_compute_features(post_enhanced, 'AKAZE')
        
        # 第一層：AKAZE特徵匹配
        if desc1 is not None and desc2 is not None and len(kp1) >= 4 and len(kp2) >= 4:
            matches, H, match_info = comparator._brute_force_matching(desc1, desc2, distance_type, kp1, kp2)
            
            print(f"第一層AKAZE特徵匹配結果: 原始匹配={match_info['raw_matches']}, "
                  f"良好匹配={match_info['good_matches']}, 內點={match_info['inliers']}")
            
            if H is not None and H.shape == (3, 3) and match_info['inliers'] >= 4:
                # 檢查平移距離是否在100pixel範圍內
                translation_distance = np.sqrt(H[0, 2]**2 + H[1, 2]**2)
                if translation_distance <= 100:
                    print(f"第一層AKAZE特徵匹配成功，平移距離={translation_distance:.1f}px")
                    return H, 'ThreeLevel_AKAZE_Feature'
                else:
                    print(f"第一層AKAZE特徵匹配平移距離 {translation_distance:.1f} > 100pixel，嘗試第二層")
        
        # 第二層：剛性變換
        if desc1 is not None and desc2 is not None and len(kp1) >= 3 and len(kp2) >= 3:
            try:
                # 重新進行特徵匹配但用於剛性變換
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
                raw_matches = bf.knnMatch(desc1, desc2, k=2)
                
                good_matches = []
                for m in raw_matches:
                    if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:  # 稍微放寬
                        good_matches.append(m[0])
                
                if len(good_matches) >= 3:
                    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    
                    H_partial, _ = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
                    
                    if H_partial is not None and H_partial.shape == (2, 3):
                        H_rigid = np.vstack([H_partial, [0, 0, 1]]).astype(np.float32)
                        
                        # 檢查剛性變換的平移距離是否在100pixel範圍內
                        rigid_translation_distance = np.sqrt(H_rigid[0, 2]**2 + H_rigid[1, 2]**2)
                        if rigid_translation_distance <= 100:
                            print(f"第二層剛性變換成功，平移距離={rigid_translation_distance:.1f}px")
                            return H_rigid, 'ThreeLevel_Rigid'
                        else:
                            print(f"第二層剛性變換平移距離 {rigid_translation_distance:.1f} > 100pixel，嘗試第三層")
                        
            except Exception as e:
                print(f"第二層剛性變換失敗: {str(e)}")
        
        # 第三層：模板匹配
        try:
            print("嘗試第三層模板匹配...")
            h, w = pre_img.shape
            shift_x, shift_y = pointMatch_direct(pre_img, post_img, (w//2, h//2), method=cv2.TM_CCOEFF_NORMED)
            
            # 檢查模板匹配的平移距離（使用100pixel限制，與前兩層一致）
            template_translation_distance = np.sqrt(shift_x**2 + shift_y**2)
            if template_translation_distance <= 100:
                print(f"第三層模板匹配成功，平移距離={template_translation_distance:.1f}px")
                H = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float32)
                return H, 'ThreeLevel_Template'
            else:
                print(f"第三層模板匹配平移距離 {template_translation_distance:.1f} > 100pixel，超過限制")
                
        except Exception as e:
            print(f"第三層模板匹配錯誤: {str(e)}")
        
        # 所有層都失敗或超過限制，返回identity matrix
        print("三層次對位全部失敗或超過100pixel限制")
        return np.eye(3, dtype=np.float32), 'ThreeLevel_AllFailed'
        
    except Exception as e:
        print(f"三層次匹配錯誤: {str(e)}")
        return np.eye(3, dtype=np.float32), 'ThreeLevel_Error'

def save_alignment_images(pre_img, post_img, H, method_name, output_dir, patient_id, position, clinic_0, clinic_3):
    """儲存對位影像"""
    try:
        h, w = pre_img.shape
        
        # 對位後影像
        aligned_post = cv2.warpPerspective(post_img, H, (w, h))
        
        # 填補黑色區域
        filled_aligned_post = aligned_post.copy()
        black_regions = (aligned_post == 0)
        filled_aligned_post[black_regions] = pre_img[black_regions]
        
        # 儲存影像
        method_output_dir = os.path.join(output_dir, method_name)
        os.makedirs(method_output_dir, exist_ok=True)
        
        # 原始影像
        cv2.imwrite(os.path.join(method_output_dir, f"{patient_id}_{position}_{clinic_0}_pre.png"), pre_img)
        cv2.imwrite(os.path.join(method_output_dir, f"{patient_id}_{position}_{clinic_3}_post_original.png"), post_img)
        
        # 對位結果
        cv2.imwrite(os.path.join(method_output_dir, f"{patient_id}_{position}_{clinic_3}_post_aligned.png"), aligned_post)
        cv2.imwrite(os.path.join(method_output_dir, f"{patient_id}_{position}_{clinic_3}_post_filled.png"), filled_aligned_post)
        
        # 變換矩陣
        transform_path = os.path.join(method_output_dir, f"{patient_id}_{position}_transform_matrix.txt")
        np.savetxt(transform_path, H, fmt='%.6f')
        
        print(f"    {method_name} 對位影像已儲存")
        return True
        
    except Exception as e:
        print(f"    {method_name} 影像儲存失敗: {str(e)}")
        return False

def test_three_methods_scp_alignment(csv_path, img_path, output_base_dir="three_methods_scp_comparison"):
    """測試三種方法的SCP層對位效果，包含成功率統計"""
    from tools import get_patient_data
    
    logger = setup_logging(output_base_dir)
    patient_list, position_list, clinic_0_list, clinic_3_list = get_patient_data(csv_path)
    
    print("=== 三種方法SCP層對位比較（使用AKAZE_BruteForce）===")
    print("方法1: Pure Feature Matching - 純AKAZE特徵匹配（100pixel限制）")
    print("方法2: Constrained Feature Matching - 100pixel限制，不限角度和縮放")
    print("方法3: Three Level System - AKAZE特徵匹配->剛性轉換->模板匹配（每層100pixel限制）")
    
    # 三種策略
    strategies = {
        'Pure_Feature_Matching': pure_feature_matching_strategy,
        'Constrained_Feature_Matching': constrained_feature_matching_strategy,
        'Three_Level_System': three_level_strategy
    }
    
    all_results = {method: [] for method in strategies.keys()}
    
    # 新增：成功率統計
    success_stats = {
        method: {
            'total_attempts': 0,
            'successful_alignments': 0,
            'failed_reasons': {}
        } for method in strategies.keys()
    }
    
    logger.info(f"開始三種方法SCP層對位比較實驗（使用AKAZE_BruteForce）")
    logger.info(f"總病患數: {len(patient_list)}")
    
    start_time = time.time()
    
    for i in range(len(patient_list)):
        patient_id = patient_list[i]
        position = position_list[i]
        clinic_0 = clinic_0_list[i]
        clinic_3 = clinic_3_list[i]
        
        logger.info(f"處理病患: {patient_id}_{position} ({i+1}/{len(patient_list)})")
        
        # SCP層影像路徑
        pre_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
        post_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        
        if not all(os.path.exists(path) for path in [pre_SCP_path, post_SCP_path]):
            logger.warning(f"跳過：SCP層影像檔案不存在")
            continue
        
        # 讀取SCP層影像
        pre_img = cv2.imread(pre_SCP_path, cv2.IMREAD_GRAYSCALE)
        post_img = cv2.imread(post_SCP_path, cv2.IMREAD_GRAYSCALE)
        
        if pre_img is None or post_img is None:
            logger.warning(f"跳過：無法讀取SCP層影像")
            continue
        
        # 確保影像大小一致
        if pre_img.shape != post_img.shape:
            post_img = cv2.resize(post_img, (pre_img.shape[1], pre_img.shape[0]))
        
        h, w = pre_img.shape
        
        # 計算未對位的基準指標
        unaligned_metrics = compute_metrics_excluding_black_regions(pre_img, post_img)
        if not unaligned_metrics:
            logger.warning(f"跳過：無法計算基準指標")
            continue
        
        # 創建病患輸出目錄
        patient_output_dir = os.path.join(output_base_dir, f"{patient_id}_{position}")
        os.makedirs(patient_output_dir, exist_ok=True)
        
        # 測試三種方法
        for method_name, strategy_func in strategies.items():
            logger.info(f"  測試方法: {method_name}")
            
            # 更新嘗試總數
            success_stats[method_name]['total_attempts'] += 1
            
            try:
                # 執行對位策略
                H, method_detail = strategy_func(pre_img, post_img)
                
                # 判斷是否為成功對位
                is_successful = is_alignment_successful(H, method_detail)
                
                if is_successful:
                    success_stats[method_name]['successful_alignments'] += 1
                    
                    # 計算對位效果
                    aligned_img = cv2.warpPerspective(post_img, H, (w, h))
                    filled_aligned_img = aligned_img.copy()
                    black_regions = (aligned_img == 0)
                    filled_aligned_img[black_regions] = pre_img[black_regions]
                    
                    # 計算對位後指標
                    aligned_metrics = compute_metrics_excluding_black_regions(pre_img, filled_aligned_img)
                    
                    if aligned_metrics:
                        # 儲存對位影像
                        save_alignment_images(pre_img, post_img, H, method_name, 
                                            patient_output_dir, patient_id, position, clinic_0, clinic_3)
                        
                        # 計算改善程度
                        result = {
                            'PatientID': patient_id,
                            'Position': position,
                            'PreDate': clinic_0,
                            'PostDate': clinic_3,
                            'Method': method_name,
                            'Method_Detail': method_detail,
                            'Alignment_Success': True,
                            'Translation_X': H[0, 2],
                            'Translation_Y': H[1, 2],
                            'Total_Translation': np.linalg.norm([H[0, 2], H[1, 2]]),
                            'Rotation_Angle': np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi,
                            'Scale_X': np.linalg.norm(H[:, 0]),
                            'Scale_Y': np.linalg.norm(H[:, 1]),
                            'Unaligned_NCC': unaligned_metrics['NCC'],
                            'Aligned_NCC': aligned_metrics['NCC'],
                            'NCC_Improvement': aligned_metrics['NCC'] - unaligned_metrics['NCC'],
                            'Unaligned_SSIM': unaligned_metrics['SSIM'],
                            'Aligned_SSIM': aligned_metrics['SSIM'],
                            'SSIM_Improvement': aligned_metrics['SSIM'] - unaligned_metrics['SSIM'],
                            'Unaligned_PSNR': unaligned_metrics['PSNR'],
                            'Aligned_PSNR': aligned_metrics['PSNR'],
                            'PSNR_Improvement': aligned_metrics['PSNR'] - unaligned_metrics['PSNR'],
                            'Unaligned_MSE': unaligned_metrics['MSE'],
                            'Aligned_MSE': aligned_metrics['MSE'],
                            'MSE_Improvement': unaligned_metrics['MSE'] - aligned_metrics['MSE']
                        }
                        
                        all_results[method_name].append(result)
                        logger.info(f"    {method_name}成功: SCP層NCC={aligned_metrics['NCC']:.3f}")
                        
                    else:
                        logger.warning(f"    {method_name}失敗: 無法計算對位後指標")
                        record_failure_reason(success_stats[method_name], method_detail)
                        
                else:
                    # 記錄失敗原因
                    record_failure_reason(success_stats[method_name], method_detail)
                    logger.info(f"    {method_name}失敗: {method_detail}")
                    
            except Exception as e:
                record_failure_reason(success_stats[method_name], f"Error: {str(e)}")
                logger.warning(f"    {method_name}失敗: {str(e)}")
    
    # 生成比較報告（包含成功率）
    generate_three_methods_report_with_success_rate(all_results, success_stats, output_base_dir)
    return all_results, success_stats

def generate_three_methods_report_with_success_rate(all_results, success_stats, output_dir):
    """生成包含成功率的三種方法比較報告"""
    print(f"\n=== 生成三種方法SCP層比較報告（含成功率統計）===")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存詳細結果
    for method_name, results in all_results.items():
        if results:
            print(f"方法 {method_name}: {len(results)} 個成功案例")
            df_detailed = pd.DataFrame(results)
            detailed_path = os.path.join(output_dir, f'{method_name}_detailed_results.xlsx')
            df_detailed.to_excel(detailed_path, index=False)
    
    # 創建成功率統計表
    success_rate_data = []
    for method_name, stats in success_stats.items():
        total = stats['total_attempts']
        successful = stats['successful_alignments']
        success_rate = (successful / total * 100) if total > 0 else 0
        
        success_rate_data.append({
            'Method': method_name.replace('_', ' '),
            'Total_Attempts': total,
            'Successful_Alignments': successful,
            'Failed_Alignments': total - successful,
            'Success_Rate_Percent': f"{success_rate:.1f}%",
            'Success_Rate_Value': success_rate
        })
    
    df_success_rate = pd.DataFrame(success_rate_data)
    success_rate_path = os.path.join(output_dir, 'alignment_success_rates.xlsx')
    df_success_rate.to_excel(success_rate_path, index=False)
    
    # 創建比較統計表（僅包含成功案例）
    comparison_data = []
    
    for method_name, results in all_results.items():
        if not results:
            continue
        
        ncc_values = [r['Aligned_NCC'] for r in results if r['Aligned_NCC'] is not None]
        ssim_values = [r['Aligned_SSIM'] for r in results if r['Aligned_SSIM'] is not None]
        psnr_values = [r['Aligned_PSNR'] for r in results if r['Aligned_PSNR'] is not None]
        ncc_improvements = [r['NCC_Improvement'] for r in results if r['NCC_Improvement'] is not None]
        ssim_improvements = [r['SSIM_Improvement'] for r in results if r['SSIM_Improvement'] is not None]
        translation_values = [r['Total_Translation'] for r in results if r['Total_Translation'] is not None]
        
        # 獲取成功率
        stats = success_stats[method_name]
        success_rate = (stats['successful_alignments'] / stats['total_attempts'] * 100) if stats['total_attempts'] > 0 else 0
        
        def format_metric(values, decimals=3):
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                return f"{mean_val:.{decimals}f} ±{std_val:.{decimals}f}"
            return "N/A"
        
        comparison_data.append({
            'Method': method_name.replace('_', ' '),
            'Success_Rate': f"{success_rate:.1f}%",
            'Cases': len(results),
            'Total_Attempts': stats['total_attempts'],
            'Average_NCC': format_metric(ncc_values, 3),
            'Average_SSIM': format_metric(ssim_values, 3),
            'Average_PSNR': format_metric(psnr_values, 2),
            'NCC_Improvement': format_metric(ncc_improvements, 3),
            'SSIM_Improvement': format_metric(ssim_improvements, 3),
            'Avg_Translation': format_metric(translation_values, 1)
        })
    
    df_comparison = pd.DataFrame(comparison_data)
    comparison_path = os.path.join(output_dir, 'three_methods_scp_comparison_with_success_rate.xlsx')
    df_comparison.to_excel(comparison_path, index=False)
    
    # 保存失敗原因統計
    failure_analysis_data = []
    for method_name, stats in success_stats.items():
        for reason, count in stats['failed_reasons'].items():
            failure_analysis_data.append({
                'Method': method_name.replace('_', ' '),
                'Failure_Reason': reason,
                'Count': count,
                'Percentage': f"{count / stats['total_attempts'] * 100:.1f}%" if stats['total_attempts'] > 0 else "0%"
            })
    
    if failure_analysis_data:
        df_failure = pd.DataFrame(failure_analysis_data)
        failure_path = os.path.join(output_dir, 'failure_reasons_analysis.xlsx')
        df_failure.to_excel(failure_path, index=False)
    
    # 生成詳細文字報告
    with open(os.path.join(output_dir, 'three_methods_scp_analysis_with_success_rate.txt'), 'w', encoding='utf-8') as f:
        f.write("三種方法SCP層對位比較分析報告（含成功率統計）\n")
        f.write("=" * 80 + "\n\n")
        f.write("比較方法：\n")
        f.write("1. Pure Feature Matching: 純AKAZE特徵匹配（100pixel限制）\n")
        f.write("2. Constrained Feature Matching: 100pixel限制，不限角度和縮放\n")
        f.write("3. Three Level System: 三層次系統（AKAZE->剛性->模板，每層都有100pixel限制）\n\n")
        f.write("評估層級：SCP層（進行特徵匹配的同一層）\n")
        f.write("平移距離限制：所有方法統一使用100pixel限制\n")
        f.write("成功定義：未超出100pixel限制且成功生成有效變換矩陣\n\n")
        
        # 成功率統計
        f.write("=== 對位成功率統計 ===\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Method':<30} {'Success Rate':<15} {'Successful':<12} {'Total':<8}\n")
        f.write("-" * 80 + "\n")
        
        for _, row in df_success_rate.iterrows():
            f.write(f"{row['Method']:<30} {row['Success_Rate_Percent']:<15} {row['Successful_Alignments']:<12} {row['Total_Attempts']:<8}\n")
        
        f.write("\n\n=== 成功案例品質比較 ===\n")
        f.write("-" * 120 + "\n")
        f.write(f"{'Method':<25} {'Success Rate':<12} {'Cases':<8} {'Avg NCC':<15} {'Avg SSIM':<15} {'Avg PSNR':<15} {'Avg Trans':<12}\n")
        f.write("-" * 120 + "\n")
        
        for _, row in df_comparison.iterrows():
            f.write(f"{row['Method']:<25} {row['Success_Rate']:<12} {row['Cases']:<8} {row['Average_NCC']:<15} {row['Average_SSIM']:<15} {row['Average_PSNR']:<15} {row['Avg_Translation']:<12}\n")
        
        # 失敗原因分析
        if failure_analysis_data:
            f.write("\n\n=== 失敗原因分析 ===\n")
            f.write("-" * 70 + "\n")
            f.write(f"{'Method':<25} {'Failure Reason':<25} {'Count':<8} {'Percentage':<10}\n")
            f.write("-" * 70 + "\n")
            
            for _, row in df_failure.iterrows():
                f.write(f"{row['Method']:<25} {row['Failure_Reason']:<25} {row['Count']:<8} {row['Percentage']:<10}\n")
        
        f.write("\n\n=== 關鍵發現 ===\n")
        
        # 找出最高成功率的方法
        best_success_rate = max(success_stats.items(), key=lambda x: x[1]['successful_alignments']/x[1]['total_attempts'] if x[1]['total_attempts'] > 0 else 0)
        best_method_name = best_success_rate[0].replace('_', ' ')
        best_rate = best_success_rate[1]['successful_alignments']/best_success_rate[1]['total_attempts']*100 if best_success_rate[1]['total_attempts'] > 0 else 0
        
        f.write(f"• 最高成功率方法: {best_method_name} ({best_rate:.1f}%)\n")
        
        # 比較成功率差異
        success_rates = {name: stats['successful_alignments']/stats['total_attempts']*100 if stats['total_attempts'] > 0 else 0 
                        for name, stats in success_stats.items()}
        
        f.write(f"\n• 各方法成功率:\n")
        for method, rate in success_rates.items():
            f.write(f"  - {method.replace('_', ' ')}: {rate:.1f}%\n")
        
        # 最佳品質（在成功案例中）
        if all_results:
            best_quality_method = None
            best_ncc = 0
            for method_name, results in all_results.items():
                if results:
                    avg_ncc = np.mean([r['Aligned_NCC'] for r in results])
                    if avg_ncc > best_ncc:
                        best_ncc = avg_ncc
                        best_quality_method = method_name.replace('_', ' ')
            
            if best_quality_method:
                f.write(f"\n• 最佳品質方法（成功案例中）: {best_quality_method} (平均NCC={best_ncc:.3f})\n")
        
        f.write(f"\n• 100pixel限制的影響:\n")
        for method_name, stats in success_stats.items():
            exceed_count = stats['failed_reasons'].get('ExceedLimit', 0) + stats['failed_reasons'].get('Exceed', 0)
            if exceed_count > 0:
                exceed_rate = exceed_count / stats['total_attempts'] * 100
                f.write(f"  - {method_name.replace('_', ' ')}: {exceed_count}個案例({exceed_rate:.1f}%)超出100pixel限制\n")
    
    print(f"三種方法SCP層比較報告（含成功率）已生成到: {output_dir}")
    print("\n=== 成功率統計 ===")
    for method_name, stats in success_stats.items():
        total = stats['total_attempts']
        successful = stats['successful_alignments']
        rate = (successful / total * 100) if total > 0 else 0
        print(f"{method_name.replace('_', ' ')}: {rate:.1f}% ({successful}/{total})")

# 主程式部分
if __name__ == "__main__":
    # 設定參數
    data_date = '20250622'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_" + data_date
    img_path = PATH + FILE + "/"
    
    csv_path = f"../../Data/{data_date}_keep_list.xlsx"
    
    # 三種方法比較實驗設定
    output_base_dir = f"../../Data/PCV_{data_date}/three_methods_scp_comparison_with_success_rate"
    
    print("開始執行三種方法SCP層對位比較實驗（含成功率統計）...")
    print("=" * 100)
    print("🔍 研究目的:")
    print("   比較三種主要對位方法在SCP層的效果及成功率")
    print("🔬 比較方法:")
    print("   1. Pure Feature Matching: 純AKAZE特徵匹配（100pixel限制）")
    print("   2. Constrained Feature Matching: 100pixel限制，不限角度和縮放")
    print("   3. Three Level System: AKAZE特徵匹配->剛性轉換->模板匹配（每層100pixel限制）")
    print("🎯 成功定義: 未超出100pixel限制且成功生成有效變換矩陣")
    print("📊 新增統計:")
    print("   • 對位成功率（成功案例/總嘗試次數）")
    print("   • 失敗原因分析（超出限制、特徵不足等）")
    print("   • 品質指標比較（僅成功案例）")
    print("=" * 100)
    
    # 執行比較實驗
    results, success_stats = test_three_methods_scp_alignment(
        csv_path=csv_path,
        img_path=img_path,
        output_base_dir=output_base_dir
    )
    
    print("\n" + "=" * 100)
    print("🎉 三種方法SCP層比較實驗（含成功率）完成！")
    print("📁 輸出檔案:")
    print(f"   - 成功率統計: {output_base_dir}/alignment_success_rates.xlsx")
    print(f"   - 品質比較: {output_base_dir}/three_methods_scp_comparison_with_success_rate.xlsx")
    print(f"   - 失敗原因: {output_base_dir}/failure_reasons_analysis.xlsx")
    print(f"   - 詳細報告: {output_base_dir}/three_methods_scp_analysis_with_success_rate.txt")