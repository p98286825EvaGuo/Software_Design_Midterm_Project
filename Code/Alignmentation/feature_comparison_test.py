# from alignment import *
# import pandas as pd
# import os
# import cv2
# import numpy as np
# import time
# from datetime import datetime

# class OptimizedFeatureMatchingComparator:
#     """優化的特徵匹配比較器 - 避免重複計算，包含完整對位流程"""
    
#     def __init__(self):
#         self.feature_methods = {
#             'SIFT': self._create_sift_detector,
#             'AKAZE': self._create_akaze_detector, 
#             'BRISK': self._create_brisk_detector
#         }
        
#         self.matching_strategies = {
#             'BruteForce': self._brute_force_matching,
#             'RANSAC': self._ransac_matching
#         }
        
#     def _create_sift_detector(self):
#         """創建SIFT檢測器和描述子"""
#         detector = cv2.SIFT_create()
#         return detector, detector, 'L2'
    
#     def _create_akaze_detector(self):
#         """創建AKAZE檢測器和描述子"""
#         detector = cv2.AKAZE_create()
#         return detector, detector, 'HAMMING'
    
#     def _create_brisk_detector(self):
#         """創建BRISK檢測器和描述子"""
#         try:
#             detector = cv2.BRISK_create()
#             return detector, detector, 'HAMMING'
#         except Exception as e:
#             print(f"BRISK創建失敗: {str(e)}，使用ORB替代")
#             detector = cv2.ORB_create()
#             return detector, detector, 'HAMMING'
    
#     def detect_and_compute_features(self, image, feature_method):
#         """
#         檢測並計算特徵點和描述子
        
#         參數:
#             image: 輸入影像
#             feature_method: 特徵方法名稱
            
#         返回:
#             keypoints, descriptors, computation_time, distance_type
#         """
#         start_time = time.time()
        
#         try:
#             detector, descriptor, distance_type = self.feature_methods[feature_method]()
            
#             # SIFT、AKAZE和BRISK都可以一步完成
#             keypoints, descriptors = detector.detectAndCompute(image, None)
            
#             computation_time = time.time() - start_time
            
#             return keypoints, descriptors, computation_time, distance_type
            
#         except Exception as e:
#             print(f"{feature_method} 特徵檢測失敗: {str(e)}")
#             return [], None, 0.0, 'L2'
    
#     def _brute_force_matching(self, desc1, desc2, distance_type, keypoints1, keypoints2):
#         """暴力匹配策略：直接使用BF matcher + ratio test，不進行RANSAC過濾"""
#         start_time = time.time()
        
#         if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
#             return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'BruteForce', 'inliers': 0}
        
#         try:
#             # 根據描述子類型選擇匹配器
#             if distance_type == 'HAMMING':
#                 matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
#             else:
#                 matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            
#             # 進行KNN匹配
#             raw_matches = matcher.knnMatch(desc1, desc2, k=2)
            
#             # 應用Lowe's ratio test（較寬鬆的閾值）
#             good_matches = []
#             for m in raw_matches:
#                 if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:
#                     good_matches.append(m[0])
            
#             matching_time = time.time() - start_time
            
#             # 暴力匹配策略：如果有足夠的匹配點，直接計算homography（不用RANSAC）
#             H = None
#             inliers = 0
#             if len(good_matches) >= 4:
#                 try:
#                     pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
#                     pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    
#                     # 使用最小二乘法計算homography（不使用RANSAC）
#                     H = cv2.findHomography(pts2, pts1, cv2.LMEDS)[0]
#                     inliers = len(good_matches)  # 暴力匹配把所有good matches當作inliers
                    
#                 except Exception as e:
#                     print(f"      Homography計算失敗: {str(e)}")
#                     H = None
#                     inliers = 0
            
#             matching_info = {
#                 'matching_time': matching_time,
#                 'raw_matches': len(raw_matches),
#                 'good_matches': len(good_matches),
#                 'strategy': 'BruteForce',
#                 'inliers': inliers
#             }
            
#             return good_matches, H, matching_info
            
#         except Exception as e:
#             print(f"暴力匹配失敗: {str(e)}")
#             return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'BruteForce', 'inliers': 0}
    
#     def _ransac_matching(self, desc1, desc2, distance_type, keypoints1, keypoints2):
#         """RANSAC匹配策略：使用BF matcher + ratio test + RANSAC幾何驗證"""
#         start_time = time.time()
        
#         if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
#             return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'RANSAC', 'inliers': 0}
        
#         try:
#             # 根據描述子類型選擇匹配器
#             if distance_type == 'HAMMING':
#                 matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
#             else:
#                 matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            
#             # 進行KNN匹配
#             raw_matches = matcher.knnMatch(desc1, desc2, k=2)
            
#             # 應用Lowe's ratio test（較嚴格的閾值）
#             good_matches = []
#             for m in raw_matches:
#                 if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
#                     good_matches.append(m[0])
            
#             # RANSAC策略：使用RANSAC進行幾何驗證
#             H = None
#             inliers = 0
#             if len(good_matches) >= 4:
#                 try:
#                     pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
#                     pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    
#                     # 使用RANSAC計算homography
#                     H, mask = cv2.findHomography(pts2, pts1, 
#                                                cv2.RANSAC, 
#                                                ransacReprojThreshold=5.0,
#                                                maxIters=2000,
#                                                confidence=0.99)
                    
#                     if mask is not None:
#                         inliers = np.sum(mask)
                    
#                 except Exception as e:
#                     print(f"RANSAC Homography計算失敗: {str(e)}")
#                     H = None
#                     inliers = 0
            
#             matching_time = time.time() - start_time
            
#             matching_info = {
#                 'matching_time': matching_time,
#                 'raw_matches': len(raw_matches),
#                 'good_matches': len(good_matches),
#                 'strategy': 'RANSAC',
#                 'inliers': inliers
#             }
            
#             return good_matches, H, matching_info
            
#         except Exception as e:
#             print(f"RANSAC匹配失敗: {str(e)}")
#             return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'RANSAC', 'inliers': 0}


# def optimized_scp_to_cc_alignment_test(pre_scp_path, post_scp_path, pre_cc_path, post_cc_path, 
#                                       patient_id, position, clinic_0, clinic_3, output_base_path):
#     """
#     使用SCP層進行特徵匹配，將對位結果套用至CC層，並分別儲存六種方法的結果
    
#     參數:
#         pre_scp_path: 治療前SCP影像路徑
#         post_scp_path: 治療後SCP影像路徑
#         pre_cc_path: 治療前CC影像路徑
#         post_cc_path: 治療後CC影像路徑
#         patient_id, position, clinic_0, clinic_3: 病患資訊
#         output_base_path: 輸出根目錄路徑
        
#     返回:
#         dict: 包含六種方法組合結果的字典
#     """
#     try:
#         print(f"開始SCP對位至CC層流程...")
        
#         # === 步驟1: 讀取SCP層影像（用於特徵匹配）===
#         pre_scp = cv2.imread(pre_scp_path, cv2.IMREAD_GRAYSCALE)
#         post_scp = cv2.imread(post_scp_path, cv2.IMREAD_GRAYSCALE)
        
#         # === 步驟2: 讀取CC層影像（套用變換）===
#         pre_cc = cv2.imread(pre_cc_path, cv2.IMREAD_GRAYSCALE)
#         post_cc = cv2.imread(post_cc_path, cv2.IMREAD_GRAYSCALE)
        
#         if pre_scp is None or post_scp is None or pre_cc is None or post_cc is None:
#             print(f"無法讀取影像檔案")
#             return None
            
#         # 確保影像大小一致
#         if pre_scp.shape != post_scp.shape:
#             post_scp = cv2.resize(post_scp, (pre_scp.shape[1], pre_scp.shape[0]))
        
#         if pre_cc.shape != post_cc.shape:
#             post_cc = cv2.resize(post_cc, (pre_cc.shape[1], pre_cc.shape[0]))
        
#         h, w = pre_cc.shape
        
#         # === 步驟3: 計算CC層未對位的指標（基準） ===
#         print(f"計算CC層基準指標...")
#         unaligned_metrics = compute_metrics_excluding_black_regions(pre_cc, post_cc)
#         if not unaligned_metrics:
#             return None
        
#         # === 步驟4: SCP層影像前處理 ===
#         print(f"SCP層影像前處理 (CLAHE增強)...")
#         clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
#         pre_scp_enhanced = clahe.apply(pre_scp)
#         post_scp_enhanced = clahe.apply(post_scp)
        
#         # === 步驟5: 在SCP層進行特徵檢測（避免重複計算）===
#         print(f"SCP層特徵檢測階段...")
#         comparator = OptimizedFeatureMatchingComparator()
#         feature_methods = ['SIFT', 'AKAZE', 'BRISK']
#         matching_strategies = ['BruteForce', 'RANSAC']
        
#         # 預先計算所有特徵方法的特徵點
#         feature_data = {}
#         total_detection_time = 0
        
#         for feature_method in feature_methods:
#             print(f"檢測SCP層 {feature_method} 特徵...")
            
#             # 在SCP層檢測特徵點
#             kp1, desc1, detect_time1, distance_type = comparator.detect_and_compute_features(pre_scp_enhanced, feature_method)
#             kp2, desc2, detect_time2, _ = comparator.detect_and_compute_features(post_scp_enhanced, feature_method)
            
#             method_detect_time = detect_time1 + detect_time2
#             total_detection_time += method_detect_time
            
#             print(f"SCP特徵點數: 治療前={len(kp1)}, 治療後={len(kp2)} (耗時:{method_detect_time:.3f}s)")
            
#             # 儲存特徵數據
#             feature_data[feature_method] = {
#                 'keypoints1': kp1,
#                 'keypoints2': kp2,
#                 'descriptors1': desc1,
#                 'descriptors2': desc2,
#                 'detection_time': method_detect_time,
#                 'distance_type': distance_type
#             }
        
#         print(f"SCP層特徵檢測完成，總耗時: {total_detection_time:.3f}s")
        
#         # === 步驟6: 創建輸出資料夾結構 ===
#         combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
#                        'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
        
#         output_folders = {}
#         for combo in combinations:
#             folder_path = os.path.join(output_base_path, combo)
#             os.makedirs(folder_path, exist_ok=True)
#             output_folders[combo] = folder_path
#             print(f"創建輸出資料夾: {folder_path}")
        
#         # === 步驟7: 結果初始化 ===
#         results = {
#             'PatientID': patient_id,
#             'Position': position,
#             'PreDate': clinic_0,
#             'PostDate': clinic_3,
#             'Unaligned_MSE': unaligned_metrics['MSE'],
#             'Unaligned_PSNR': unaligned_metrics['PSNR'],
#             'Unaligned_SSIM': unaligned_metrics['SSIM'],
#             'Unaligned_NCC': unaligned_metrics['NCC'],
#             'Total_Detection_Time': total_detection_time,
#             'Total_Feature_Methods': len(feature_methods),
#             'Total_Combinations': len(feature_methods) * len(matching_strategies)
#         }
        
#         # === 步驟8: 測試所有組合並套用至CC層 ===
#         print(f"SCP對位並套用至CC層階段...")
        
#         combination_count = 0
#         successful_combinations = 0
        
#         for feature_method in feature_methods:
#             feature_info = feature_data[feature_method]
            
#             for matching_strategy in matching_strategies:
#                 combination_count += 1
#                 combination_name = f"{feature_method}_{matching_strategy}"
#                 print(f"[{combination_count}/6] 測試 {combination_name}...")
                
#                 # === 步驟8.1: 在SCP層進行特徵匹配 ===
#                 start_matching_time = time.time()
                
#                 # 執行匹配（使用SCP層的特徵）
#                 if matching_strategy == 'BruteForce':
#                     matches, H, match_info = comparator._brute_force_matching(
#                         feature_info['descriptors1'], feature_info['descriptors2'],
#                         feature_info['distance_type'], feature_info['keypoints1'], feature_info['keypoints2']
#                     )
#                 else:  # RANSAC
#                     matches, H, match_info = comparator._ransac_matching(
#                         feature_info['descriptors1'], feature_info['descriptors2'],
#                         feature_info['distance_type'], feature_info['keypoints1'], feature_info['keypoints2']
#                     )
                
#                 matching_time = time.time() - start_matching_time
                
#                 print(f"SCP匹配結果: 原始={match_info['raw_matches']}, "
#                       f"良好={match_info['good_matches']}, 內點={match_info['inliers']} "
#                       f"(耗時:{matching_time:.3f}s)")
                
#                 # === 步驟8.2: 計算變換參數 ===
#                 transformation_success = False
#                 translation = (0.0, 0.0)
#                 rotation_angle = 0.0
#                 scale_x = 1.0
#                 scale_y = 1.0
                
#                 if H is not None and H.shape == (3, 3):
#                     try:
#                         transformation_success = True
                        
#                         # 計算變換參數
#                         translation = (float(H[0, 2]), float(H[1, 2]))
#                         rotation_angle = float(np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi)
#                         scale_x = float(np.linalg.norm(H[:, 0]))
#                         scale_y = float(np.linalg.norm(H[:, 1]))
                        
#                         print(f"SCP變換成功: 平移=({translation[0]:.1f}, {translation[1]:.1f}), 旋轉={rotation_angle:.1f}°")
#                         successful_combinations += 1
                        
#                     except Exception as e:
#                         print(f"變換參數計算失敗: {str(e)}")
#                         transformation_success = False
                
#                 # === 步驟8.3: 如果變換失敗，使用單位矩陣 ===
#                 if not transformation_success:
#                     H = np.eye(3, dtype=np.float32)
#                     print(f"使用單位矩陣（不進行對位）")
                
#                 # === 步驟8.4: 將SCP層的變換矩陣套用至CC層 ===
#                 print(f"將變換套用至CC層...")
#                 aligned_cc = cv2.warpPerspective(post_cc, H, (w, h))
                
#                 # === 步驟8.5: 填補CC層黑色區域 ===
#                 print(f"填補CC層黑色區域...")
#                 black_regions = (aligned_cc == 0)
#                 original_black_count = np.sum(black_regions)
                
#                 filled_aligned_cc = aligned_cc.copy()
#                 filled_aligned_cc[black_regions] = pre_cc[black_regions]
                
#                 remaining_black_count = np.sum(filled_aligned_cc == 0)
#                 filled_pixels = original_black_count - remaining_black_count
                
#                 # === 步驟8.6: 儲存對位後的CC層影像 ===
#                 output_folder = output_folders[combination_name]
                
#                 # 儲存治療前CC層影像（參考）
#                 pre_cc_output_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_0}_pre_CC.png")
#                 cv2.imwrite(pre_cc_output_path, pre_cc)
                
#                 # 儲存原始治療後CC層影像
#                 post_cc_original_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_3}_post_CC_original.png")
#                 cv2.imwrite(post_cc_original_path, post_cc)
                
#                 # 儲存對位後的CC層影像
#                 post_cc_aligned_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_3}_post_CC_aligned.png")
#                 cv2.imwrite(post_cc_aligned_path, filled_aligned_cc)
                
#                 # 儲存變換矩陣
#                 transform_matrix_path = os.path.join(output_folder, f"{patient_id}_{position}_transform_matrix.txt")
#                 np.savetxt(transform_matrix_path, H, fmt='%.6f')
                
#                 print(f"    CC層結果已儲存至: {output_folder}")
                
#                 # === 步驟8.7: 計算CC層對位後指標 ===
#                 print(f"計算CC層對位後指標...")
#                 aligned_cc_metrics = compute_metrics_excluding_black_regions(pre_cc, filled_aligned_cc)
#                 if not aligned_cc_metrics:
#                     print(f"無法計算CC層對位後指標")
#                     continue
                
#                 # === 步驟8.8: 計算改善程度 ===
#                 mse_improvement = unaligned_metrics['MSE'] - aligned_cc_metrics['MSE']
#                 psnr_improvement = aligned_cc_metrics['PSNR'] - unaligned_metrics['PSNR']
#                 ssim_improvement = aligned_cc_metrics['SSIM'] - unaligned_metrics['SSIM']
#                 ncc_improvement = aligned_cc_metrics['NCC'] - unaligned_metrics['NCC']
                
#                 improvements = [mse_improvement > 0, psnr_improvement > 0, ssim_improvement > 0, ncc_improvement > 0]
#                 improvement_count = sum(improvements)
                
#                 # === 步驟8.9: 評估CC層對位效果 ===
#                 if improvement_count >= 3:
#                     alignment_quality = "良好"
#                 elif improvement_count >= 2:
#                     alignment_quality = "中等"
#                 else:
#                     alignment_quality = "不佳"
                
#                 print(f"        CC層對位品質: {alignment_quality} (改善指標: {improvement_count}/4)")
                
#                 # === 步驟8.10: 建立結果資訊檔案 ===
#                 result_info_path = os.path.join(output_folder, f"{patient_id}_{position}_alignment_info.txt")
#                 with open(result_info_path, 'w', encoding='utf-8') as f:
#                     f.write(f"=== {combination_name} 對位結果 ===\n")
#                     f.write(f"病患ID: {patient_id}\n")
#                     f.write(f"位置: {position}\n")
#                     f.write(f"治療前日期: {clinic_0}\n")
#                     f.write(f"治療後日期: {clinic_3}\n")
#                     f.write(f"特徵方法: {feature_method}\n")
#                     f.write(f"匹配策略: {matching_strategy}\n")
#                     f.write(f"\n=== SCP層特徵匹配結果 ===\n")
#                     f.write(f"特徵點數（治療前）: {len(feature_info['keypoints1'])}\n")
#                     f.write(f"特徵點數（治療後）: {len(feature_info['keypoints2'])}\n")
#                     f.write(f"原始匹配數: {match_info['raw_matches']}\n")
#                     f.write(f"良好匹配數: {match_info['good_matches']}\n")
#                     f.write(f"內點數: {match_info['inliers']}\n")
#                     f.write(f"變換成功: {'是' if transformation_success else '否'}\n")
#                     f.write(f"\n=== 變換參數 ===\n")
#                     f.write(f"平移X: {translation[0]:.2f} pixels\n")
#                     f.write(f"平移Y: {translation[1]:.2f} pixels\n")
#                     f.write(f"總平移距離: {np.sqrt(translation[0]**2 + translation[1]**2):.2f} pixels\n")
#                     f.write(f"旋轉角度: {rotation_angle:.2f} 度\n")
#                     f.write(f"縮放X: {scale_x:.3f}\n")
#                     f.write(f"縮放Y: {scale_y:.3f}\n")
#                     f.write(f"\n=== CC層對位效果評估 ===\n")
#                     f.write(f"對位前MSE: {unaligned_metrics['MSE']:.2f}\n")
#                     f.write(f"對位後MSE: {aligned_cc_metrics['MSE']:.2f}\n")
#                     f.write(f"MSE改善: {mse_improvement:.2f}\n")
#                     f.write(f"對位前PSNR: {unaligned_metrics['PSNR']:.2f} dB\n")
#                     f.write(f"對位後PSNR: {aligned_cc_metrics['PSNR']:.2f} dB\n")
#                     f.write(f"PSNR改善: {psnr_improvement:.2f} dB\n")
#                     f.write(f"對位前SSIM: {unaligned_metrics['SSIM']:.4f}\n")
#                     f.write(f"對位後SSIM: {aligned_cc_metrics['SSIM']:.4f}\n")
#                     f.write(f"SSIM改善: {ssim_improvement:.4f}\n")
#                     f.write(f"對位前NCC: {unaligned_metrics['NCC']:.4f}\n")
#                     f.write(f"對位後NCC: {aligned_cc_metrics['NCC']:.4f}\n")
#                     f.write(f"NCC改善: {ncc_improvement:.4f}\n")
#                     f.write(f"對位品質: {alignment_quality}\n")
#                     f.write(f"改善指標數: {improvement_count}/4\n")
#                     f.write(f"填補像素數: {filled_pixels}\n")
#                     f.write(f"填補比例: {(filled_pixels / (h * w)) * 100:.2f}%\n")
                
#                 # === 步驟8.11: 儲存該組合的統計結果 ===
#                 prefix = combination_name
#                 results.update({
#                     f'{prefix}_Feature_Points_Pre': len(feature_info['keypoints1']),
#                     f'{prefix}_Feature_Points_Post': len(feature_info['keypoints2']),
#                     f'{prefix}_Raw_Matches': match_info['raw_matches'],
#                     f'{prefix}_Good_Matches': match_info['good_matches'],
#                     f'{prefix}_Inliers': match_info['inliers'],
#                     f'{prefix}_Detection_Time': feature_info['detection_time'],
#                     f'{prefix}_Matching_Time': match_info['matching_time'],
#                     f'{prefix}_Total_Time': feature_info['detection_time'] + match_info['matching_time'],
#                     f'{prefix}_Matching_Strategy': match_info['strategy'],
#                     f'{prefix}_Transformation_Success': transformation_success,
#                     f'{prefix}_Translation_X': translation[0],
#                     f'{prefix}_Translation_Y': translation[1],
#                     f'{prefix}_Total_Translation': np.sqrt(translation[0]**2 + translation[1]**2),
#                     f'{prefix}_Rotation_Angle': rotation_angle,
#                     f'{prefix}_Scale_X': scale_x,
#                     f'{prefix}_Scale_Y': scale_y,
#                     f'{prefix}_CC_Aligned_MSE': aligned_cc_metrics['MSE'],
#                     f'{prefix}_CC_Aligned_PSNR': aligned_cc_metrics['PSNR'],
#                     f'{prefix}_CC_Aligned_SSIM': aligned_cc_metrics['SSIM'],
#                     f'{prefix}_CC_Aligned_NCC': aligned_cc_metrics['NCC'],
#                     f'{prefix}_CC_MSE_Improvement': mse_improvement,
#                     f'{prefix}_CC_PSNR_Improvement': psnr_improvement,
#                     f'{prefix}_CC_SSIM_Improvement': ssim_improvement,
#                     f'{prefix}_CC_NCC_Improvement': ncc_improvement,
#                     f'{prefix}_CC_Improvement_Count': improvement_count,
#                     f'{prefix}_CC_Alignment_Quality': alignment_quality,
#                     f'{prefix}_CC_Filled_Pixels': filled_pixels,
#                     f'{prefix}_CC_Filling_Ratio': (filled_pixels / (h * w)) * 100 if h * w > 0 else 0,
#                     f'{prefix}_Output_Folder': output_folders[combination_name]
#                 })
        
#         # === 步驟9: 完成總結 ===
#         results['Successful_Combinations'] = successful_combinations
#         results['Success_Rate'] = (successful_combinations / 6) * 100
        
#         print(f"    完成SCP對位至CC層的六種組合測試")
#         print(f"    成功組合: {successful_combinations}/6 ({(successful_combinations/6)*100:.1f}%)")
        
#         return results
        
#     except Exception as e:
#         print(f"  處理錯誤: {str(e)}")
#         import traceback
#         traceback.print_exc()
#         return None


# def optimized_batch_scp_to_cc_alignment_test(csv_path, img_path, output_base_path, 
#                                            output_excel_path="scp_to_cc_alignment_results.xlsx"):
#     """
#     批次執行SCP對位至CC層的測試
    
#     參數:
#         csv_path: 病患資料Excel檔案路徑
#         img_path: 影像根目錄路徑
#         output_base_path: 對位結果輸出根目錄
#         output_excel_path: 統計Excel檔案路徑
        
#     返回:
#         DataFrame: 包含所有病患結果的統計資料
#     """
#     print("=== SCP對位結果套用至CC層的批次測試 ===")
#     print(f"工作流程:")
#     print(f"  1. 在SCP層進行特徵檢測和匹配")
#     print(f"  2. 計算變換矩陣")
#     print(f"  3. 將變換矩陣套用至CC層")
#     print(f"  4. 評估CC層對位效果")
#     print(f"  5. 六種方法分別存放在不同資料夾")
#     print(f"比較組合: 3種特徵方法 × 2種匹配策略 = 6種組合")
#     print(f"特徵方法: SIFT, AKAZE, BRISK")
#     print(f"匹配策略: BruteForce, RANSAC")
#     print(f"讀取病患資料: {csv_path}")
#     print(f"影像路徑: {img_path}")
#     print(f"輸出根目錄: {output_base_path}")
#     print(f"統計檔案: {output_excel_path}")
    
#     # 創建輸出目錄
#     os.makedirs(output_base_path, exist_ok=True)
    
#     # 讀取病患資料
#     try:
#         patient_list, position_list, clinic_0_list, clinic_3_list = get_patient_data(csv_path)
#         print(f"成功讀取 {len(patient_list)} 位病患資料")
#     except Exception as e:
#         print(f"錯誤: 無法讀取病患資料 - {str(e)}")
#         return None
    
#     results = []
#     successful_count = 0
#     failed_count = 0
#     total_processing_time = 0
    
#     print(f"\n開始處理病患...")
#     print("=" * 100)
    
#     start_time = time.time()
    
#     for i in range(len(patient_list)):
#         patient_id = patient_list[i]
#         position = position_list[i]
#         clinic_0 = clinic_0_list[i]
#         clinic_3 = clinic_3_list[i]
        
#         patient_start_time = time.time()
#         print(f"[{i+1:3d}/{len(patient_list)}] 處理病患: {patient_id}_{position}")
        
#         # 建構SCP層影像路徑
#         pre_scp_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
#         post_scp_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        
#         # 建構CC層影像路徑
#         pre_cc_path = os.path.join(img_path, "ALL/3", f"{patient_id}_{position}_{clinic_0}.png")
#         post_cc_path = os.path.join(img_path, "ALL/3", f"{patient_id}_{position}_{clinic_3}.png")
        
#         # 檢查檔案是否存在
#         missing_files = []
#         if not os.path.exists(pre_scp_path):
#             missing_files.append("治療前SCP影像")
#         if not os.path.exists(post_scp_path):
#             missing_files.append("治療後SCP影像")
#         if not os.path.exists(pre_cc_path):
#             missing_files.append("治療前CC影像")
#         if not os.path.exists(post_cc_path):
#             missing_files.append("治療後CC影像")
        
#         if missing_files:
#             print(f"  找不到檔案: {', '.join(missing_files)}")
#             failed_count += 1
#             continue
        
#         try:
#             # 創建該病患的輸出目錄
#             patient_output_path = os.path.join(output_base_path, f"{patient_id}_{position}")
            
#             # 執行SCP對位至CC層測試
#             result = optimized_scp_to_cc_alignment_test(
#                 pre_scp_path, post_scp_path, pre_cc_path, post_cc_path,
#                 patient_id, position, clinic_0, clinic_3, patient_output_path
#             )
            
#             if result:
#                 results.append(result)
#                 successful_count += 1
                
#                 patient_time = time.time() - patient_start_time
#                 total_processing_time += patient_time
                
#                 print(f"  SCP對位至CC層測試成功 (耗時: {patient_time:.2f}s)")
#                 print(f"    成功組合: {result.get('Successful_Combinations', 0)}/6")
                
#                 # 顯示CC層最佳改善
#                 best_cc_method = None
#                 best_cc_ssim = -1
#                 for method in ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
#                               'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']:
#                     if f'{method}_CC_SSIM_Improvement' in result:
#                         cc_ssim = result[f'{method}_CC_SSIM_Improvement']
#                         if cc_ssim > best_cc_ssim:
#                             best_cc_ssim = cc_ssim
#                             best_cc_method = method
                
#                 if best_cc_method:
#                     print(f"    CC層最佳改善: {best_cc_method} (SSIM改善: {best_cc_ssim:.4f})")
                
#             else:
#                 print(f"  處理失敗")
#                 failed_count += 1
                
#         except Exception as e:
#             print(f"  錯誤: {str(e)}")
#             failed_count += 1
        
#         # 進度報告
#         if (i + 1) % 10 == 0:
#             elapsed_time = time.time() - start_time
#             avg_time_per_patient = elapsed_time / (i + 1)
#             estimated_remaining = avg_time_per_patient * (len(patient_list) - i - 1)
            
#             print(f"  進度報告: {i+1}/{len(patient_list)} 完成")
#             print(f"     平均處理時間: {avg_time_per_patient:.2f}s/病患")
#             print(f"     預估剩餘時間: {estimated_remaining/60:.1f} 分鐘")
    
#     print("=" * 100)
#     print(f"處理完成!")
#     print(f"成功處理: {successful_count}/{len(patient_list)} ({successful_count/len(patient_list)*100:.1f}%)")
#     print(f"失敗: {failed_count}")
#     print(f"總處理時間: {total_processing_time/60:.1f} 分鐘")
#     print(f"平均每位病患: {total_processing_time/successful_count:.2f} 秒" if successful_count > 0 else "")
    
#     if not results:
#         print("沒有成功處理任何病患，無法生成Excel檔案")
#         return None
    
#     # 轉換為DataFrame並創建報告
#     df = pd.DataFrame(results)
    
#     # 創建SCP對位至CC層的報告
#     create_scp_to_cc_report(df, output_excel_path, successful_count, failed_count, len(patient_list))
    
#     return df


# def create_scp_to_cc_report(df, output_excel_path, successful_count, failed_count, total_count):
#     """
#     創建SCP對位至CC層的Excel報告
#     """
#     with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        
#         # === 工作表1: 原始資料 ===
#         df.to_excel(writer, sheet_name='原始資料', index=False)
        
#         # === 工作表2: CC層對位效果統計 ===
#         create_cc_alignment_summary_sheet(df, writer, successful_count, failed_count, total_count)
        
#         # === 工作表3: SCP特徵匹配統計 ===
#         create_scp_feature_matching_summary_sheet(df, writer)
        
#         # === 工作表4: 六種方法CC層表現比較 ===
#         create_cc_method_comparison_sheet(df, writer)
        
#         # === 工作表5: 輸出檔案路徑索引 ===
#         create_output_file_index_sheet(df, writer)
    
#     print(f"SCP對位至CC層的完整報告已儲存至: {output_excel_path}")


# def create_cc_alignment_summary_sheet(df, writer, successful_count, failed_count, total_count):
#     """創建CC層對位效果統計工作表"""
    
#     combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
#                    'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
#     summary_data = {
#         '項目': [
#             'CC層對位效果統計', '',
#             '總病患數', '成功處理數', '失敗數', '處理成功率 (%)', ''
#         ],
#         '數值': [
#             '', '',
#             total_count, successful_count, failed_count, f"{successful_count/total_count*100:.1f}", ''
#         ]
#     }
    
#     # 為每個組合添加CC層統計
#     for combination in combinations:
#         if f'{combination}_CC_Aligned_MSE' in df.columns:
#             cc_summary = {
#                 '項目': [
#                     f'{combination} - CC層對位統計',
#                     f'{combination} - 平均CC層MSE改善',
#                     f'{combination} - 平均CC層PSNR改善 (dB)',
#                     f'{combination} - 平均CC層SSIM改善',
#                     f'{combination} - 平均CC層NCC改善',
#                     f'{combination} - CC層良好對位率 (%)',
#                     f'{combination} - 平均填補像素數',
#                     f'{combination} - 平均填補比例 (%)',
#                     ''
#                 ],
#                 '數值': [
#                     '',
#                     f"{df[f'{combination}_CC_MSE_Improvement'].mean():.2f}",
#                     f"{df[f'{combination}_CC_PSNR_Improvement'].mean():.2f}",
#                     f"{df[f'{combination}_CC_SSIM_Improvement'].mean():.4f}",
#                     f"{df[f'{combination}_CC_NCC_Improvement'].mean():.4f}",
#                     f"{sum(df[f'{combination}_CC_Alignment_Quality'] == '良好')}/{len(df)} ({sum(df[f'{combination}_CC_Alignment_Quality'] == '良好')/len(df)*100:.1f}%)" if f'{combination}_CC_Alignment_Quality' in df.columns else "N/A",
#                     f"{df[f'{combination}_CC_Filled_Pixels'].mean():.0f}",
#                     f"{df[f'{combination}_CC_Filling_Ratio'].mean():.2f}",
#                     ''
#                 ]
#             }
            
#             summary_data['項目'].extend(cc_summary['項目'])
#             summary_data['數值'].extend(cc_summary['數值'])
    
#     summary_df = pd.DataFrame(summary_data)
#     summary_df.to_excel(writer, sheet_name='CC層對位效果統計', index=False)


# def create_scp_feature_matching_summary_sheet(df, writer):
#     """創建SCP特徵匹配統計工作表"""
    
#     combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
#                    'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
#     scp_data = []
    
#     for combo in combinations:
#         if f'{combo}_Feature_Points_Pre' in df.columns:
#             scp_data.append({
#                 '組合': combo,
#                 'SCP特徵點數（治療前）': f"{df[f'{combo}_Feature_Points_Pre'].mean():.0f}",
#                 'SCP特徵點數（治療後）': f"{df[f'{combo}_Feature_Points_Post'].mean():.0f}",
#                 '原始匹配數': f"{df[f'{combo}_Raw_Matches'].mean():.0f}",
#                 '良好匹配數': f"{df[f'{combo}_Good_Matches'].mean():.0f}",
#                 '內點數': f"{df[f'{combo}_Inliers'].mean():.0f}",
#                 '檢測時間(秒)': f"{df[f'{combo}_Detection_Time'].mean():.3f}",
#                 '匹配時間(秒)': f"{df[f'{combo}_Matching_Time'].mean():.3f}",
#                 '總時間(秒)': f"{df[f'{combo}_Total_Time'].mean():.3f}",
#                 '變換成功率(%)': f"{df[f'{combo}_Transformation_Success'].mean()*100:.1f}"
#             })
    
#     scp_df = pd.DataFrame(scp_data)
#     scp_df.to_excel(writer, sheet_name='SCP特徵匹配統計', index=False)


# def create_cc_method_comparison_sheet(df, writer):
#     """創建六種方法CC層表現比較工作表"""
    
#     combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
#                    'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
#     cc_comparison_data = []
    
#     for combo in combinations:
#         if f'{combo}_CC_Aligned_MSE' in df.columns:
#             cc_comparison_data.append({
#                 '方法組合': combo,
#                 'CC層MSE改善': f"{df[f'{combo}_CC_MSE_Improvement'].mean():.2f}",
#                 'CC層PSNR改善': f"{df[f'{combo}_CC_PSNR_Improvement'].mean():.2f}",
#                 'CC層SSIM改善': f"{df[f'{combo}_CC_SSIM_Improvement'].mean():.4f}",
#                 'CC層NCC改善': f"{df[f'{combo}_CC_NCC_Improvement'].mean():.4f}",
#                 'CC層良好率(%)': f"{sum(df[f'{combo}_CC_Alignment_Quality'] == '良好')/len(df)*100:.1f}" if f'{combo}_CC_Alignment_Quality' in df.columns else "N/A",
#                 'CC層中等率(%)': f"{sum(df[f'{combo}_CC_Alignment_Quality'] == '中等')/len(df)*100:.1f}" if f'{combo}_CC_Alignment_Quality' in df.columns else "N/A",
#                 'CC層不佳率(%)': f"{sum(df[f'{combo}_CC_Alignment_Quality'] == '不佳')/len(df)*100:.1f}" if f'{combo}_CC_Alignment_Quality' in df.columns else "N/A",
#                 '總處理時間(秒)': f"{df[f'{combo}_Total_Time'].mean():.3f}",
#                 '變換成功率(%)': f"{df[f'{combo}_Transformation_Success'].mean()*100:.1f}"
#             })
    
#     cc_comparison_df = pd.DataFrame(cc_comparison_data)
#     cc_comparison_df.to_excel(writer, sheet_name='六種方法CC層表現比較', index=False)


# def create_output_file_index_sheet(df, writer):
#     """創建輸出檔案路徑索引工作表"""
    
#     combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
#                    'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
#     file_index_data = []
    
#     for idx, row in df.iterrows():
#         patient_id = row['PatientID']
#         position = row['Position']
        
#         for combo in combinations:
#             if f'{combo}_Output_Folder' in row:
#                 file_index_data.append({
#                     '病患ID': patient_id,
#                     '位置': position,
#                     '方法組合': combo,
#                     '輸出資料夾': row[f'{combo}_Output_Folder'],
#                     '治療前CC': f"{patient_id}_{position}_{row['PreDate']}_pre_CC.png",
#                     '治療後CC原始': f"{patient_id}_{position}_{row['PostDate']}_post_CC_original.png",
#                     '治療後CC對位': f"{patient_id}_{position}_{row['PostDate']}_post_CC_aligned.png",
#                     '變換矩陣': f"{patient_id}_{position}_transform_matrix.txt",
#                     '對位資訊': f"{patient_id}_{position}_alignment_info.txt"
#                 })
    
#     file_index_df = pd.DataFrame(file_index_data)
#     file_index_df.to_excel(writer, sheet_name='輸出檔案路徑索引', index=False)


# def run_scp_to_cc_alignment_test():
#     """
#     執行SCP對位結果套用至CC層測試的主要函式
#     """
    
#     # === 請修改以下路徑設定 ===
#     data_date = '20250622'
#     disease = 'PCV'
#     PATH = "../../Data/"
#     FILE = disease + "_" + data_date
#     img_path = PATH + FILE + "/"
#     csv_path = f"../../Data/{data_date}_keep_list.xlsx"
    
#     # 輸出檔案路徑
#     output_base_path = f"../../Data/PCV_{data_date}/CC_Alignment_Results/"
#     output_excel_path = f"../../Data/PCV_{data_date}/scp_to_cc_alignment_results.xlsx"
    
#     print("=== SCP對位結果套用至CC層測試 ===")
#     print("工作流程說明:")
#     print("   1. 在SCP層（層1）進行特徵檢測和匹配")
#     print("   2. 計算變換矩陣")
#     print("   3. 將變換矩陣套用至CC層（層3）")
#     print("   4. 評估CC層對位效果")
#     print("   5. 六種方法分別存放在不同資料夾")
#     print("   6. 每個病患都有詳細的對位資訊檔案")
#     print("比較組合: 3種特徵方法 × 2種匹配策略 = 6種組合")
#     print("特徵方法: SIFT, AKAZE, BRISK")
#     print("匹配策略: BruteForce, RANSAC")
#     print(f"資料日期: {data_date}")
#     print(f"疾病類型: {disease}")
#     print(f"影像路徑: {img_path}")
#     print(f"病患資料: {csv_path}")
#     print(f"輸出根目錄: {output_base_path}")
#     print(f"統計檔案: {output_excel_path}")
#     print("=" * 80)
    
#     # 確保輸出目錄存在
#     os.makedirs(os.path.dirname(output_excel_path), exist_ok=True)
    
#     # 執行批次測試
#     start_time = time.time()
#     results_df = optimized_batch_scp_to_cc_alignment_test(csv_path, img_path, output_base_path, output_excel_path)
#     total_time = time.time() - start_time
    
#     if results_df is not None:
#         print(f"\nSCP對位至CC層測試完成！")
#         print(f"處理了 {len(results_df)} 位病患")
#         print(f"總執行時間: {total_time/60:.1f} 分鐘")
#         print(f"結果已儲存至: {output_excel_path}")
#         print(f"CC層對位影像已分別儲存至: {output_base_path}")
        
#         # 顯示CC層對位效果統計
#         combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
#                        'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
        
#         print(f"\nCC層對位效果統計:")
#         print("=" * 120)
#         print(f"{'組合':15s} {'變換成功':8s} {'CC層SSIM改善':12s} {'CC層品質良好%':12s} {'處理時間':8s} {'輸出資料夾':20s}")
#         print("-" * 120)
        
#         for combo in combinations:
#             if f'{combo}_Transformation_Success' in results_df.columns:
#                 success_rate = results_df[f'{combo}_Transformation_Success'].mean() * 100
#                 cc_ssim_improvement = results_df[f'{combo}_CC_SSIM_Improvement'].mean()
#                 cc_good_quality_rate = sum(results_df[f'{combo}_CC_Alignment_Quality'] == '良好') / len(results_df) * 100 if f'{combo}_CC_Alignment_Quality' in results_df.columns else 0
#                 total_time_combo = results_df[f'{combo}_Total_Time'].mean()
                
#                 print(f"{combo:15s} {success_rate:7.1f}% {cc_ssim_improvement:11.4f} {cc_good_quality_rate:11.1f}% "
#                       f"{total_time_combo:7.3f}s {'✓':19s}")
        
#         print("=" * 120)
        
#         # 找出CC層最佳方法
#         print(f"\nCC層對位效果最佳方法:")
        
#         for metric, label in [('CC_SSIM_Improvement', 'SSIM改善'), 
#                              ('CC_NCC_Improvement', 'NCC改善'),
#                              ('CC_PSNR_Improvement', 'PSNR改善')]:
#             best_method = max(combinations, key=lambda c: results_df[f'{c}_{metric}'].mean() 
#                             if f'{c}_{metric}' in results_df.columns else 0)
#             best_value = results_df[f'{best_method}_{metric}'].mean()
#             print(f"   CC層{label}最佳: {best_method} ({best_value:.4f})")
        
#         # CC層品質分布統計
#         print(f"\nCC層對位品質分布:")
#         for combo in combinations:
#             if f'{combo}_CC_Alignment_Quality' in results_df.columns:
#                 quality_counts = results_df[f'{combo}_CC_Alignment_Quality'].value_counts()
#                 good = quality_counts.get('良好', 0)
#                 medium = quality_counts.get('中等', 0)
#                 bad = quality_counts.get('不佳', 0)
#                 print(f"   {combo:15s}: 良好={good:2d} 中等={medium:2d} 不佳={bad:2d}")
        
#         # 輸出資料夾結構說明
#         print(f"\n輸出資料夾結構:")
#         print(f"   {output_base_path}")
#         print(f"   ├── 病患ID_位置/")
#         print(f"   │   ├── SIFT_BruteForce/")
#         print(f"   │   │   ├── 病患ID_位置_日期_pre_CC.png")
#         print(f"   │   │   ├── 病患ID_位置_日期_post_CC_original.png")
#         print(f"   │   │   ├── 病患ID_位置_日期_post_CC_aligned.png")
#         print(f"   │   │   ├── 病患ID_位置_transform_matrix.txt")
#         print(f"   │   │   └── 病患ID_位置_alignment_info.txt")
#         print(f"   │   ├── SIFT_RANSAC/")
#         print(f"   │   ├── AKAZE_BruteForce/")
#         print(f"   │   ├── AKAZE_RANSAC/")
#         print(f"   │   ├── BRISK_BruteForce/")
#         print(f"   │   └── BRISK_RANSAC/")
#         print(f"   └── ...")
        
#         print(f"\n檔案說明:")
#         print(f"   • pre_CC.png: 治療前CC層影像（參考）")
#         print(f"   • post_CC_original.png: 原始治療後CC層影像")
#         print(f"   • post_CC_aligned.png: 對位後CC層影像")
#         print(f"   • transform_matrix.txt: 3x3變換矩陣")
#         print(f"   • alignment_info.txt: 詳細對位資訊和評估結果")
        
#         print(f"\n總結:")
#         print(f"   • 成功將SCP層的對位結果套用至CC層")
#         print(f"   • 六種方法的結果已分別儲存至不同資料夾")
#         print(f"   • 每個病患都有完整的對位檔案和評估報告")
#         print(f"   • Excel統計報告包含詳細的對位效果分析")
        
#     return results_df


# if __name__ == "__main__":
#     # 執行SCP對位結果套用至CC層測試
#     results = run_scp_to_cc_alignment_test()

from alignment import *
import pandas as pd
import os
import cv2
import numpy as np
import time
from datetime import datetime

class OptimizedFeatureMatchingComparator:
    """優化的特徵匹配比較器 - 避免重複計算，包含完整對位流程"""
    
    def __init__(self):
        self.feature_methods = {
            'SIFT': self._create_sift_detector,
            'AKAZE': self._create_akaze_detector, 
            'BRISK': self._create_brisk_detector
        }
        
        self.matching_strategies = {
            'BruteForce': self._brute_force_matching,
            'RANSAC': self._ransac_matching
        }
        
    def _create_sift_detector(self):
        """創建SIFT檢測器和描述子"""
        detector = cv2.SIFT_create()
        return detector, detector, 'L2'
    
    def _create_akaze_detector(self):
        """創建AKAZE檢測器和描述子"""
        detector = cv2.AKAZE_create()
        return detector, detector, 'HAMMING'
    
    def _create_brisk_detector(self):
        """創建BRISK檢測器和描述子"""
        try:
            detector = cv2.BRISK_create()
            return detector, detector, 'HAMMING'
        except Exception as e:
            print(f"BRISK創建失敗: {str(e)}，使用ORB替代")
            detector = cv2.ORB_create()
            return detector, detector, 'HAMMING'
    
    def detect_and_compute_features(self, image, feature_method):
        """
        檢測並計算特徵點和描述子
        
        參數:
            image: 輸入影像
            feature_method: 特徵方法名稱
            
        返回:
            keypoints, descriptors, computation_time, distance_type
        """
        start_time = time.time()
        
        try:
            detector, descriptor, distance_type = self.feature_methods[feature_method]()
            
            # SIFT、AKAZE和BRISK都可以一步完成
            keypoints, descriptors = detector.detectAndCompute(image, None)
            
            computation_time = time.time() - start_time
            
            return keypoints, descriptors, computation_time, distance_type
            
        except Exception as e:
            print(f"{feature_method} 特徵檢測失敗: {str(e)}")
            return [], None, 0.0, 'L2'
    
    def _brute_force_matching(self, desc1, desc2, distance_type, keypoints1, keypoints2):
        """暴力匹配策略：直接使用BF matcher + ratio test，不進行RANSAC過濾"""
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
            print(f"暴力匹配失敗: {str(e)}")
            return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'BruteForce', 'inliers': 0}
    
    def _ransac_matching(self, desc1, desc2, distance_type, keypoints1, keypoints2):
        """RANSAC匹配策略：使用BF matcher + ratio test + RANSAC幾何驗證"""
        start_time = time.time()
        
        if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
            return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'RANSAC', 'inliers': 0}
        
        try:
            # 根據描述子類型選擇匹配器
            if distance_type == 'HAMMING':
                matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            else:
                matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            
            # 進行KNN匹配
            raw_matches = matcher.knnMatch(desc1, desc2, k=2)
            
            # 應用Lowe's ratio test（較嚴格的閾值）
            good_matches = []
            for m in raw_matches:
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
                    good_matches.append(m[0])
            
            # RANSAC策略：使用RANSAC進行幾何驗證
            H = None
            inliers = 0
            if len(good_matches) >= 4:
                try:
                    pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    
                    # 使用RANSAC計算homography
                    H, mask = cv2.findHomography(pts2, pts1, 
                                               cv2.RANSAC, 
                                               ransacReprojThreshold=5.0,
                                               maxIters=2000,
                                               confidence=0.99)
                    
                    if mask is not None:
                        inliers = np.sum(mask)
                    
                except Exception as e:
                    print(f"RANSAC Homography計算失敗: {str(e)}")
                    H = None
                    inliers = 0
            
            matching_time = time.time() - start_time
            
            matching_info = {
                'matching_time': matching_time,
                'raw_matches': len(raw_matches),
                'good_matches': len(good_matches),
                'strategy': 'RANSAC',
                'inliers': inliers
            }
            
            return good_matches, H, matching_info
            
        except Exception as e:
            print(f"RANSAC匹配失敗: {str(e)}")
            return [], None, {'matching_time': 0.0, 'raw_matches': 0, 'good_matches': 0, 'strategy': 'RANSAC', 'inliers': 0}


def optimized_scp_to_cc_alignment_test(pre_scp_path, post_scp_path, pre_cc_path, post_cc_path, 
                                      patient_id, position, clinic_0, clinic_3, output_base_path,
                                      max_translation_pixels=100):
    """
    使用SCP層進行特徵匹配，將對位結果套用至CC層，並分別儲存六種方法的結果
    
    參數:
        pre_scp_path: 治療前SCP影像路徑
        post_scp_path: 治療後SCP影像路徑
        pre_cc_path: 治療前CC影像路徑
        post_cc_path: 治療後CC影像路徑
        patient_id, position, clinic_0, clinic_3: 病患資訊
        output_base_path: 輸出根目錄路徑
        max_translation_pixels: 最大允許平移像素數，預設100像素
        
    返回:
        dict: 包含六種方法組合結果的字典
    """
    try:
        print(f"開始SCP對位至CC層流程...")
        print(f"最大允許平移距離: {max_translation_pixels} 像素")
        
        # === 步驟1: 讀取SCP層影像（用於特徵匹配）===
        pre_scp = cv2.imread(pre_scp_path, cv2.IMREAD_GRAYSCALE)
        post_scp = cv2.imread(post_scp_path, cv2.IMREAD_GRAYSCALE)
        
        # === 步驟2: 讀取CC層影像（套用變換）===
        pre_cc = cv2.imread(pre_cc_path, cv2.IMREAD_GRAYSCALE)
        post_cc = cv2.imread(post_cc_path, cv2.IMREAD_GRAYSCALE)
        
        if pre_scp is None or post_scp is None or pre_cc is None or post_cc is None:
            print(f"無法讀取影像檔案")
            return None
            
        # 確保影像大小一致
        if pre_scp.shape != post_scp.shape:
            post_scp = cv2.resize(post_scp, (pre_scp.shape[1], pre_scp.shape[0]))
        
        if pre_cc.shape != post_cc.shape:
            post_cc = cv2.resize(post_cc, (pre_cc.shape[1], pre_cc.shape[0]))
        
        h, w = pre_cc.shape
        
        # === 步驟3: 計算CC層未對位的指標（基準） ===
        print(f"計算CC層基準指標...")
        unaligned_metrics = compute_metrics_excluding_black_regions(pre_cc, post_cc)
        if not unaligned_metrics:
            return None
        
        # === 步驟4: SCP層影像前處理 ===
        print(f"SCP層影像前處理 (CLAHE增強)...")
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        pre_scp_enhanced = clahe.apply(pre_scp)
        post_scp_enhanced = clahe.apply(post_scp)
        
        # === 步驟5: 在SCP層進行特徵檢測（避免重複計算）===
        print(f"SCP層特徵檢測階段...")
        comparator = OptimizedFeatureMatchingComparator()
        feature_methods = ['SIFT', 'AKAZE', 'BRISK']
        matching_strategies = ['BruteForce', 'RANSAC']
        
        # 預先計算所有特徵方法的特徵點
        feature_data = {}
        total_detection_time = 0
        
        for feature_method in feature_methods:
            print(f"檢測SCP層 {feature_method} 特徵...")
            
            # 在SCP層檢測特徵點
            kp1, desc1, detect_time1, distance_type = comparator.detect_and_compute_features(pre_scp_enhanced, feature_method)
            kp2, desc2, detect_time2, _ = comparator.detect_and_compute_features(post_scp_enhanced, feature_method)
            
            method_detect_time = detect_time1 + detect_time2
            total_detection_time += method_detect_time
            
            print(f"SCP特徵點數: 治療前={len(kp1)}, 治療後={len(kp2)} (耗時:{method_detect_time:.3f}s)")
            
            # 儲存特徵數據
            feature_data[feature_method] = {
                'keypoints1': kp1,
                'keypoints2': kp2,
                'descriptors1': desc1,
                'descriptors2': desc2,
                'detection_time': method_detect_time,
                'distance_type': distance_type
            }
        
        print(f"SCP層特徵檢測完成，總耗時: {total_detection_time:.3f}s")
        
        # === 步驟6: 創建輸出資料夾結構 ===
        combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                       'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
        
        output_folders = {}
        for combo in combinations:
            folder_path = os.path.join(output_base_path, combo)
            os.makedirs(folder_path, exist_ok=True)
            output_folders[combo] = folder_path
            print(f"創建輸出資料夾: {folder_path}")
        
        # === 步驟7: 結果初始化 ===
        results = {
            'PatientID': patient_id,
            'Position': position,
            'PreDate': clinic_0,
            'PostDate': clinic_3,
            'Unaligned_MSE': unaligned_metrics['MSE'],
            'Unaligned_PSNR': unaligned_metrics['PSNR'],
            'Unaligned_SSIM': unaligned_metrics['SSIM'],
            'Unaligned_NCC': unaligned_metrics['NCC'],
            'Total_Detection_Time': total_detection_time,
            'Total_Feature_Methods': len(feature_methods),
            'Total_Combinations': len(feature_methods) * len(matching_strategies),
            'Max_Translation_Limit': max_translation_pixels
        }
        
        # === 步驟8: 測試所有組合並套用至CC層 ===
        print(f"SCP對位並套用至CC層階段...")
        
        combination_count = 0
        successful_combinations = 0
        rejected_by_translation = 0
        
        for feature_method in feature_methods:
            feature_info = feature_data[feature_method]
            
            for matching_strategy in matching_strategies:
                combination_count += 1
                combination_name = f"{feature_method}_{matching_strategy}"
                print(f"[{combination_count}/6] 測試 {combination_name}...")
                
                # === 步驟8.1: 在SCP層進行特徵匹配 ===
                start_matching_time = time.time()
                
                # 執行匹配（使用SCP層的特徵）
                if matching_strategy == 'BruteForce':
                    matches, H, match_info = comparator._brute_force_matching(
                        feature_info['descriptors1'], feature_info['descriptors2'],
                        feature_info['distance_type'], feature_info['keypoints1'], feature_info['keypoints2']
                    )
                else:  # RANSAC
                    matches, H, match_info = comparator._ransac_matching(
                        feature_info['descriptors1'], feature_info['descriptors2'],
                        feature_info['distance_type'], feature_info['keypoints1'], feature_info['keypoints2']
                    )
                
                matching_time = time.time() - start_matching_time
                
                print(f"SCP匹配結果: 原始={match_info['raw_matches']}, "
                      f"良好={match_info['good_matches']}, 內點={match_info['inliers']} "
                      f"(耗時:{matching_time:.3f}s)")
                
                # === 步驟8.2: 計算變換參數並檢查平移距離 ===
                transformation_success = False
                translation = (0.0, 0.0)
                rotation_angle = 0.0
                scale_x = 1.0
                scale_y = 1.0
                rejected_by_translation_limit = False
                
                if H is not None and H.shape == (3, 3):
                    try:
                        # 計算變換參數
                        translation = (float(H[0, 2]), float(H[1, 2]))
                        rotation_angle = float(np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi)
                        scale_x = float(np.linalg.norm(H[:, 0]))
                        scale_y = float(np.linalg.norm(H[:, 1]))
                        
                        # 計算總平移距離
                        total_translation_distance = np.sqrt(translation[0]**2 + translation[1]**2)
                        
                        print(f"SCP變換參數: 平移=({translation[0]:.1f}, {translation[1]:.1f}), "
                              f"總平移距離={total_translation_distance:.1f} pixels, 旋轉={rotation_angle:.1f}°")
                        
                        # 檢查是否超過平移限制
                        if total_translation_distance > max_translation_pixels:
                            print(f"平移距離 {total_translation_distance:.1f} 像素超過限制 {max_translation_pixels} 像素，放棄此次匹配")
                            rejected_by_translation_limit = True
                            rejected_by_translation += 1
                        else:
                            transformation_success = True
                            successful_combinations += 1
                            print(f"SCP變換成功: 平移距離在允許範圍內")
                        
                    except Exception as e:
                        print(f"變換參數計算失敗: {str(e)}")
                
                # === 步驟8.3: 如果變換失敗或超過平移限制，使用單位矩陣 ===
                if not transformation_success or rejected_by_translation_limit:
                    H = np.eye(3, dtype=np.float32)
                    if rejected_by_translation_limit:
                        print(f"因平移超限使用單位矩陣（不進行對位）")
                    else:
                        print(f"因變換失敗使用單位矩陣（不進行對位）")
                
                # === 步驟8.4: 將變換矩陣套用至SCP層（計算SCP層對位效果） ===
                print(f"將變換套用至SCP層...")
                aligned_scp = cv2.warpPerspective(post_scp, H, (pre_scp.shape[1], pre_scp.shape[0]))
                
                # 填補SCP層黑色區域
                scp_black_regions = (aligned_scp == 0)
                filled_aligned_scp = aligned_scp.copy()
                filled_aligned_scp[scp_black_regions] = pre_scp[scp_black_regions]
                
                # === 步驟8.5: 計算SCP層對位後指標 ===
                print(f"計算SCP層對位後指標...")
                aligned_scp_metrics = compute_metrics_excluding_black_regions(pre_scp, filled_aligned_scp)
                if not aligned_scp_metrics:
                    print(f"無法計算SCP層對位後指標")
                    # 設定預設值
                    aligned_scp_metrics = {'MSE': 0, 'PSNR': 0, 'SSIM': 0, 'NCC': 0}
                
                # 計算SCP層改善程度
                scp_unaligned_metrics = compute_metrics_excluding_black_regions(pre_scp, post_scp)
                if scp_unaligned_metrics:
                    scp_mse_improvement = scp_unaligned_metrics['MSE'] - aligned_scp_metrics['MSE']
                    scp_psnr_improvement = aligned_scp_metrics['PSNR'] - scp_unaligned_metrics['PSNR']
                    scp_ssim_improvement = aligned_scp_metrics['SSIM'] - scp_unaligned_metrics['SSIM']
                    scp_ncc_improvement = aligned_scp_metrics['NCC'] - scp_unaligned_metrics['NCC']
                else:
                    scp_mse_improvement = scp_psnr_improvement = scp_ssim_improvement = scp_ncc_improvement = 0
                    scp_unaligned_metrics = {'MSE': 0, 'PSNR': 0, 'SSIM': 0, 'NCC': 0}
                
                print(f"SCP層對位效果: MSE改善={scp_mse_improvement:.2f}, SSIM改善={scp_ssim_improvement:.4f}")
                
                # === 步驟8.6: 將變換矩陣套用至CC層 ===
                print(f"將變換套用至CC層...")
                aligned_cc = cv2.warpPerspective(post_cc, H, (w, h))
                
                # === 步驟8.7: 填補CC層黑色區域 ===
                print(f"填補CC層黑色區域...")
                black_regions = (aligned_cc == 0)
                original_black_count = np.sum(black_regions)
                
                filled_aligned_cc = aligned_cc.copy()
                filled_aligned_cc[black_regions] = pre_cc[black_regions]
                
                remaining_black_count = np.sum(filled_aligned_cc == 0)
                filled_pixels = original_black_count - remaining_black_count
                
                # === 步驟8.8: 儲存對位後的影像（SCP層和CC層） ===
                output_folder = output_folders[combination_name]
                
                # 儲存SCP層影像
                pre_scp_output_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_0}_pre_SCP.png")
                cv2.imwrite(pre_scp_output_path, pre_scp)
                
                post_scp_original_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_3}_post_SCP_original.png")
                cv2.imwrite(post_scp_original_path, post_scp)
                
                post_scp_aligned_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_3}_post_SCP_aligned.png")
                cv2.imwrite(post_scp_aligned_path, filled_aligned_scp)
                
                # 儲存治療前CC層影像（參考）
                pre_cc_output_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_0}_pre_CC.png")
                cv2.imwrite(pre_cc_output_path, pre_cc)
                
                # 儲存原始治療後CC層影像
                post_cc_original_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_3}_post_CC_original.png")
                cv2.imwrite(post_cc_original_path, post_cc)
                
                # 儲存對位後的CC層影像
                post_cc_aligned_path = os.path.join(output_folder, f"{patient_id}_{position}_{clinic_3}_post_CC_aligned.png")
                cv2.imwrite(post_cc_aligned_path, filled_aligned_cc)
                
                # 儲存變換矩陣
                transform_matrix_path = os.path.join(output_folder, f"{patient_id}_{position}_transform_matrix.txt")
                np.savetxt(transform_matrix_path, H, fmt='%.6f')
                
                print(f"    SCP層和CC層結果已儲存至: {output_folder}")
                
                # === 步驟8.9: 計算CC層對位後指標 ===
                print(f"計算CC層對位後指標...")
                aligned_cc_metrics = compute_metrics_excluding_black_regions(pre_cc, filled_aligned_cc)
                if not aligned_cc_metrics:
                    print(f"無法計算CC層對位後指標")
                    continue
                
                # === 步驟8.10: 計算改善程度 ===
                mse_improvement = unaligned_metrics['MSE'] - aligned_cc_metrics['MSE']
                psnr_improvement = aligned_cc_metrics['PSNR'] - unaligned_metrics['PSNR']
                ssim_improvement = aligned_cc_metrics['SSIM'] - unaligned_metrics['SSIM']
                ncc_improvement = aligned_cc_metrics['NCC'] - unaligned_metrics['NCC']
                
                improvements = [mse_improvement > 0, psnr_improvement > 0, ssim_improvement > 0, ncc_improvement > 0]
                improvement_count = sum(improvements)
                
                # === 步驟8.11: 評估CC層對位效果 ===
                if improvement_count >= 3:
                    alignment_quality = "良好"
                elif improvement_count >= 2:
                    alignment_quality = "中等"
                else:
                    alignment_quality = "不佳"
                
                # 如果被平移限制拒絕，特別標註
                if rejected_by_translation_limit:
                    alignment_quality += " (平移超限)"
                
                print(f"        CC層對位品質: {alignment_quality} (改善指標: {improvement_count}/4)")
                
                # === 步驟8.12: 建立結果資訊檔案 ===
                result_info_path = os.path.join(output_folder, f"{patient_id}_{position}_alignment_info.txt")
                with open(result_info_path, 'w', encoding='utf-8') as f:
                    f.write(f"=== {combination_name} 對位結果 ===\n")
                    f.write(f"病患ID: {patient_id}\n")
                    f.write(f"位置: {position}\n")
                    f.write(f"治療前日期: {clinic_0}\n")
                    f.write(f"治療後日期: {clinic_3}\n")
                    f.write(f"特徵方法: {feature_method}\n")
                    f.write(f"匹配策略: {matching_strategy}\n")
                    f.write(f"平移距離限制: {max_translation_pixels} 像素\n")
                    f.write(f"\n=== SCP層特徵匹配結果 ===\n")
                    f.write(f"特徵點數（治療前）: {len(feature_info['keypoints1'])}\n")
                    f.write(f"特徵點數（治療後）: {len(feature_info['keypoints2'])}\n")
                    f.write(f"原始匹配數: {match_info['raw_matches']}\n")
                    f.write(f"良好匹配數: {match_info['good_matches']}\n")
                    f.write(f"內點數: {match_info['inliers']}\n")
                    f.write(f"變換成功: {'是' if transformation_success else '否'}\n")
                    f.write(f"是否被平移限制拒絕: {'是' if rejected_by_translation_limit else '否'}\n")
                    f.write(f"\n=== 變換參數 ===\n")
                    f.write(f"平移X: {translation[0]:.2f} pixels\n")
                    f.write(f"平移Y: {translation[1]:.2f} pixels\n")
                    f.write(f"總平移距離: {np.sqrt(translation[0]**2 + translation[1]**2):.2f} pixels\n")
                    f.write(f"平移距離是否超限: {'是' if np.sqrt(translation[0]**2 + translation[1]**2) > max_translation_pixels else '否'}\n")
                    f.write(f"旋轉角度: {rotation_angle:.2f} 度\n")
                    f.write(f"縮放X: {scale_x:.3f}\n")
                    f.write(f"縮放Y: {scale_y:.3f}\n")
                    f.write(f"\n=== SCP層對位效果評估 ===\n")
                    f.write(f"對位前MSE: {scp_unaligned_metrics['MSE']:.2f}\n")
                    f.write(f"對位後MSE: {aligned_scp_metrics['MSE']:.2f}\n")
                    f.write(f"MSE改善: {scp_mse_improvement:.2f}\n")
                    f.write(f"對位前PSNR: {scp_unaligned_metrics['PSNR']:.2f} dB\n")
                    f.write(f"對位後PSNR: {aligned_scp_metrics['PSNR']:.2f} dB\n")
                    f.write(f"PSNR改善: {scp_psnr_improvement:.2f} dB\n")
                    f.write(f"對位前SSIM: {scp_unaligned_metrics['SSIM']:.4f}\n")
                    f.write(f"對位後SSIM: {aligned_scp_metrics['SSIM']:.4f}\n")
                    f.write(f"SSIM改善: {scp_ssim_improvement:.4f}\n")
                    f.write(f"對位前NCC: {scp_unaligned_metrics['NCC']:.4f}\n")
                    f.write(f"對位後NCC: {aligned_scp_metrics['NCC']:.4f}\n")
                    f.write(f"NCC改善: {scp_ncc_improvement:.4f}\n")
                    f.write(f"\n=== CC層對位效果評估 ===\n")
                    f.write(f"對位前MSE: {unaligned_metrics['MSE']:.2f}\n")
                    f.write(f"對位後MSE: {aligned_cc_metrics['MSE']:.2f}\n")
                    f.write(f"MSE改善: {mse_improvement:.2f}\n")
                    f.write(f"對位前PSNR: {unaligned_metrics['PSNR']:.2f} dB\n")
                    f.write(f"對位後PSNR: {aligned_cc_metrics['PSNR']:.2f} dB\n")
                    f.write(f"PSNR改善: {psnr_improvement:.2f} dB\n")
                    f.write(f"對位前SSIM: {unaligned_metrics['SSIM']:.4f}\n")
                    f.write(f"對位後SSIM: {aligned_cc_metrics['SSIM']:.4f}\n")
                    f.write(f"SSIM改善: {ssim_improvement:.4f}\n")
                    f.write(f"對位前NCC: {unaligned_metrics['NCC']:.4f}\n")
                    f.write(f"對位後NCC: {aligned_cc_metrics['NCC']:.4f}\n")
                    f.write(f"NCC改善: {ncc_improvement:.4f}\n")
                    f.write(f"對位品質: {alignment_quality}\n")
                    f.write(f"改善指標數: {improvement_count}/4\n")
                    f.write(f"填補像素數: {filled_pixels}\n")
                    f.write(f"填補比例: {(filled_pixels / (h * w)) * 100:.2f}%\n")
                
                # === 步驟8.13: 儲存該組合的統計結果 ===
                prefix = combination_name
                total_translation_distance = np.sqrt(translation[0]**2 + translation[1]**2)
                results.update({
                    f'{prefix}_Feature_Points_Pre': len(feature_info['keypoints1']),
                    f'{prefix}_Feature_Points_Post': len(feature_info['keypoints2']),
                    f'{prefix}_Raw_Matches': match_info['raw_matches'],
                    f'{prefix}_Good_Matches': match_info['good_matches'],
                    f'{prefix}_Inliers': match_info['inliers'],
                    f'{prefix}_Detection_Time': feature_info['detection_time'],
                    f'{prefix}_Matching_Time': match_info['matching_time'],
                    f'{prefix}_Total_Time': feature_info['detection_time'] + match_info['matching_time'],
                    f'{prefix}_Matching_Strategy': match_info['strategy'],
                    f'{prefix}_Transformation_Success': transformation_success,
                    f'{prefix}_Rejected_By_Translation': rejected_by_translation_limit,
                    f'{prefix}_Translation_X': translation[0],
                    f'{prefix}_Translation_Y': translation[1],
                    f'{prefix}_Total_Translation': total_translation_distance,
                    f'{prefix}_Translation_Within_Limit': total_translation_distance <= max_translation_pixels,
                    f'{prefix}_Rotation_Angle': rotation_angle,
                    f'{prefix}_Scale_X': scale_x,
                    f'{prefix}_Scale_Y': scale_y,
                    # SCP層對位結果
                    f'{prefix}_SCP_Unaligned_MSE': scp_unaligned_metrics['MSE'],
                    f'{prefix}_SCP_Unaligned_PSNR': scp_unaligned_metrics['PSNR'],
                    f'{prefix}_SCP_Unaligned_SSIM': scp_unaligned_metrics['SSIM'],
                    f'{prefix}_SCP_Unaligned_NCC': scp_unaligned_metrics['NCC'],
                    f'{prefix}_SCP_Aligned_MSE': aligned_scp_metrics['MSE'],
                    f'{prefix}_SCP_Aligned_PSNR': aligned_scp_metrics['PSNR'],
                    f'{prefix}_SCP_Aligned_SSIM': aligned_scp_metrics['SSIM'],
                    f'{prefix}_SCP_Aligned_NCC': aligned_scp_metrics['NCC'],
                    f'{prefix}_SCP_MSE_Improvement': scp_mse_improvement,
                    f'{prefix}_SCP_PSNR_Improvement': scp_psnr_improvement,
                    f'{prefix}_SCP_SSIM_Improvement': scp_ssim_improvement,
                    f'{prefix}_SCP_NCC_Improvement': scp_ncc_improvement,
                    # CC層對位結果
                    f'{prefix}_CC_Aligned_MSE': aligned_cc_metrics['MSE'],
                    f'{prefix}_CC_Aligned_PSNR': aligned_cc_metrics['PSNR'],
                    f'{prefix}_CC_Aligned_SSIM': aligned_cc_metrics['SSIM'],
                    f'{prefix}_CC_Aligned_NCC': aligned_cc_metrics['NCC'],
                    f'{prefix}_CC_MSE_Improvement': mse_improvement,
                    f'{prefix}_CC_PSNR_Improvement': psnr_improvement,
                    f'{prefix}_CC_SSIM_Improvement': ssim_improvement,
                    f'{prefix}_CC_NCC_Improvement': ncc_improvement,
                    f'{prefix}_CC_Improvement_Count': improvement_count,
                    f'{prefix}_CC_Alignment_Quality': alignment_quality,
                    f'{prefix}_CC_Filled_Pixels': filled_pixels,
                    f'{prefix}_CC_Filling_Ratio': (filled_pixels / (h * w)) * 100 if h * w > 0 else 0,
                    f'{prefix}_Output_Folder': output_folders[combination_name]
                })
        
        # === 步驟9: 完成總結 ===
        results['Successful_Combinations'] = successful_combinations
        results['Rejected_By_Translation_Combinations'] = rejected_by_translation
        results['Success_Rate'] = (successful_combinations / 6) * 100
        results['Translation_Rejection_Rate'] = (rejected_by_translation / 6) * 100
        
        print(f"    完成SCP對位至CC層的六種組合測試")
        print(f"    成功組合: {successful_combinations}/6 ({(successful_combinations/6)*100:.1f}%)")
        print(f"    平移超限拒絕: {rejected_by_translation}/6 ({(rejected_by_translation/6)*100:.1f}%)")
        
        return results
        
    except Exception as e:
        print(f"  處理錯誤: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def optimized_batch_scp_to_cc_alignment_test(csv_path, img_path, output_base_path, 
                                           output_excel_path="scp_to_cc_alignment_results.xlsx",
                                           max_translation_pixels=100):
    """
    批次執行SCP對位至CC層的測試
    
    參數:
        csv_path: 病患資料Excel檔案路徑
        img_path: 影像根目錄路徑
        output_base_path: 對位結果輸出根目錄
        output_excel_path: 統計Excel檔案路徑
        max_translation_pixels: 最大允許平移像素數，預設100像素
        
    返回:
        DataFrame: 包含所有病患結果的統計資料
    """
    print("=== SCP對位結果套用至CC層的批次測試 ===")
    print(f"工作流程:")
    print(f"  1. 在SCP層進行特徵檢測和匹配")
    print(f"  2. 計算變換矩陣")
    print(f"  3. 檢查平移距離限制（{max_translation_pixels} 像素）")
    print(f"  4. 將變換矩陣套用至SCP層並評估SCP層對位效果")
    print(f"  5. 將變換矩陣套用至CC層並評估CC層對位效果")
    print(f"  6. 六種方法分別存放在不同資料夾")
    print(f"  7. 同時儲存SCP層和CC層的對位影像")
    print(f"比較組合: 3種特徵方法 × 2種匹配策略 = 6種組合")
    print(f"特徵方法: SIFT, AKAZE, BRISK")
    print(f"匹配策略: BruteForce, RANSAC")
    print(f"平移距離限制: {max_translation_pixels} 像素")
    print(f"讀取病患資料: {csv_path}")
    print(f"影像路徑: {img_path}")
    print(f"輸出根目錄: {output_base_path}")
    print(f"統計檔案: {output_excel_path}")
    
    # 創建輸出目錄
    os.makedirs(output_base_path, exist_ok=True)
    
    # 讀取病患資料
    try:
        patient_list, position_list, clinic_0_list, clinic_3_list = get_patient_data(csv_path)
        print(f"成功讀取 {len(patient_list)} 位病患資料")
    except Exception as e:
        print(f"錯誤: 無法讀取病患資料 - {str(e)}")
        return None
    
    results = []
    successful_count = 0
    failed_count = 0
    total_processing_time = 0
    total_rejected_by_translation = 0
    
    print(f"\n開始處理病患...")
    print("=" * 100)
    
    start_time = time.time()
    
    for i in range(len(patient_list)):
        patient_id = patient_list[i]
        position = position_list[i]
        clinic_0 = clinic_0_list[i]
        clinic_3 = clinic_3_list[i]
        
        patient_start_time = time.time()
        print(f"[{i+1:3d}/{len(patient_list)}] 處理病患: {patient_id}_{position}")
        
        # 建構SCP層影像路徑
        pre_scp_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
        post_scp_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        
        # 建構CC層影像路徑
        pre_cc_path = os.path.join(img_path, "ALL/4", f"{patient_id}_{position}_{clinic_0}.png")
        post_cc_path = os.path.join(img_path, "ALL/4", f"{patient_id}_{position}_{clinic_3}.png")
        
        # 檢查檔案是否存在
        missing_files = []
        if not os.path.exists(pre_scp_path):
            missing_files.append("治療前SCP影像")
        if not os.path.exists(post_scp_path):
            missing_files.append("治療後SCP影像")
        if not os.path.exists(pre_cc_path):
            missing_files.append("治療前CC影像")
        if not os.path.exists(post_cc_path):
            missing_files.append("治療後CC影像")
        
        if missing_files:
            print(f"  找不到檔案: {', '.join(missing_files)}")
            failed_count += 1
            continue
        
        try:
            # 創建該病患的輸出目錄
            patient_output_path = os.path.join(output_base_path, f"{patient_id}_{position}")
            
            # 執行SCP對位至CC層測試（加入平移距離限制）
            result = optimized_scp_to_cc_alignment_test(
                pre_scp_path, post_scp_path, pre_cc_path, post_cc_path,
                patient_id, position, clinic_0, clinic_3, patient_output_path,
                max_translation_pixels
            )
            
            if result:
                results.append(result)
                successful_count += 1
                
                patient_time = time.time() - patient_start_time
                total_processing_time += patient_time
                
                print(f"  SCP對位至CC層測試成功 (耗時: {patient_time:.2f}s)")
                print(f"    成功組合: {result.get('Successful_Combinations', 0)}/6")
                print(f"    平移超限拒絕: {result.get('Rejected_By_Translation_Combinations', 0)}/6")
                
                total_rejected_by_translation += result.get('Rejected_By_Translation_Combinations', 0)
                
                # 顯示CC層最佳改善
                best_cc_method = None
                best_cc_ssim = -1
                for method in ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                              'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']:
                    if f'{method}_CC_SSIM_Improvement' in result:
                        cc_ssim = result[f'{method}_CC_SSIM_Improvement']
                        if cc_ssim > best_cc_ssim:
                            best_cc_ssim = cc_ssim
                            best_cc_method = method
                
                if best_cc_method:
                    print(f"    CC層最佳改善: {best_cc_method} (SSIM改善: {best_cc_ssim:.4f})")
                
            else:
                print(f"  處理失敗")
                failed_count += 1
                
        except Exception as e:
            print(f"  錯誤: {str(e)}")
            failed_count += 1
        
        # 進度報告
        if (i + 1) % 10 == 0:
            elapsed_time = time.time() - start_time
            avg_time_per_patient = elapsed_time / (i + 1)
            estimated_remaining = avg_time_per_patient * (len(patient_list) - i - 1)
            
            print(f"  進度報告: {i+1}/{len(patient_list)} 完成")
            print(f"     平均處理時間: {avg_time_per_patient:.2f}s/病患")
            print(f"     預估剩餘時間: {estimated_remaining/60:.1f} 分鐘")
    
    print("=" * 100)
    print(f"處理完成!")
    print(f"成功處理: {successful_count}/{len(patient_list)} ({successful_count/len(patient_list)*100:.1f}%)")
    print(f"失敗: {failed_count}")
    print(f"總處理時間: {total_processing_time/60:.1f} 分鐘")
    print(f"平均每位病患: {total_processing_time/successful_count:.2f} 秒" if successful_count > 0 else "")
    print(f"平移超限限制總計: {total_rejected_by_translation} 次組合被拒絕")
    print(f"平移超限拒絕率: {(total_rejected_by_translation/(successful_count*6))*100:.1f}%" if successful_count > 0 else "N/A")
    
    if not results:
        print("沒有成功處理任何病患，無法生成Excel檔案")
        return None
    
    # 轉換為DataFrame並創建報告
    df = pd.DataFrame(results)
    
    # 創建SCP對位至CC層的報告
    create_scp_to_cc_report(df, output_excel_path, successful_count, failed_count, len(patient_list))
    
    return df


def create_scp_to_cc_report(df, output_excel_path, successful_count, failed_count, total_count):
    """
    創建SCP對位至CC層的Excel報告
    """
    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        
        # === 工作表1: 原始資料 ===
        df.to_excel(writer, sheet_name='原始資料', index=False)
        
        # === 工作表2: CC層對位效果統計 ===
        create_cc_alignment_summary_sheet(df, writer, successful_count, failed_count, total_count)
        
        # === 工作表3: SCP層對位效果統計 ===
        create_scp_alignment_summary_sheet(df, writer)
        
        # === 工作表4: SCP層六種方法指標統計 ===
        create_scp_methods_metrics_summary_sheet(df, writer)
        
        # === 工作表5: CC層六種方法指標統計 ===
        create_six_methods_metrics_summary_sheet(df, writer)
        
        # === 工作表6: SCP特徵匹配統計 ===
        create_scp_feature_matching_summary_sheet(df, writer)
        
        # === 工作表7: 六種方法CC層表現比較 ===
        create_cc_method_comparison_sheet(df, writer)
        
        # === 工作表8: 平移距離限制統計 ===
        create_translation_limit_summary_sheet(df, writer)
        
        # === 工作表9: 輸出檔案路徑索引 ===
        create_output_file_index_sheet(df, writer)
    
    print(f"SCP對位至CC層的完整報告已儲存至: {output_excel_path}")


def create_scp_alignment_summary_sheet(df, writer):
    """創建SCP層對位效果統計工作表"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    summary_data = {
        '項目': ['SCP層對位效果統計', ''],
        '數值': ['', '']
    }
    
    # 為每個組合添加SCP層統計
    for combination in combinations:
        if f'{combination}_SCP_Aligned_MSE' in df.columns:
            scp_summary = {
                '項目': [
                    f'{combination} - SCP層對位統計',
                    f'{combination} - 平均SCP層MSE改善',
                    f'{combination} - 平均SCP層PSNR改善 (dB)',
                    f'{combination} - 平均SCP層SSIM改善',
                    f'{combination} - 平均SCP層NCC改善',
                    f'{combination} - SCP層對位前平均MSE',
                    f'{combination} - SCP層對位後平均MSE',
                    f'{combination} - SCP層對位前平均SSIM',
                    f'{combination} - SCP層對位後平均SSIM',
                    ''
                ],
                '數值': [
                    '',
                    f"{df[f'{combination}_SCP_MSE_Improvement'].mean():.2f}",
                    f"{df[f'{combination}_SCP_PSNR_Improvement'].mean():.2f}",
                    f"{df[f'{combination}_SCP_SSIM_Improvement'].mean():.4f}",
                    f"{df[f'{combination}_SCP_NCC_Improvement'].mean():.4f}",
                    f"{df[f'{combination}_SCP_Unaligned_MSE'].mean():.2f}",
                    f"{df[f'{combination}_SCP_Aligned_MSE'].mean():.2f}",
                    f"{df[f'{combination}_SCP_Unaligned_SSIM'].mean():.4f}",
                    f"{df[f'{combination}_SCP_Aligned_SSIM'].mean():.4f}",
                    ''
                ]
            }
            
            summary_data['項目'].extend(scp_summary['項目'])
            summary_data['數值'].extend(scp_summary['數值'])
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='SCP層對位效果統計', index=False)


def create_scp_methods_metrics_summary_sheet(df, writer):
    """創建SCP層六種方法指標統計工作表（NCC、SSIM、PSNR的平均值±標準差）"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    metrics_data = []
    
    for combo in combinations:
        if f'{combo}_SCP_Aligned_NCC' in df.columns:
            # 計算NCC統計
            ncc_mean = df[f'{combo}_SCP_Aligned_NCC'].mean()
            ncc_std = df[f'{combo}_SCP_Aligned_NCC'].std()
            
            # 計算SSIM統計
            ssim_mean = df[f'{combo}_SCP_Aligned_SSIM'].mean()
            ssim_std = df[f'{combo}_SCP_Aligned_SSIM'].std()
            
            # 計算PSNR統計
            psnr_mean = df[f'{combo}_SCP_Aligned_PSNR'].mean()
            psnr_std = df[f'{combo}_SCP_Aligned_PSNR'].std()
            
            metrics_data.append({
                '方法名稱': combo,
                'NCC': f"{ncc_mean:.4f} ± {ncc_std:.4f}",
                'SSIM': f"{ssim_mean:.4f} ± {ssim_std:.4f}",
                'PSNR': f"{psnr_mean:.4f} ± {psnr_std:.4f}"
            })
    
    metrics_df = pd.DataFrame(metrics_data)
    metrics_df.to_excel(writer, sheet_name='SCP層六種方法指標統計', index=False)


def create_six_methods_metrics_summary_sheet(df, writer):
    """創建CC層六種方法指標統計工作表（NCC、SSIM、PSNR的平均值±標準差）"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    metrics_data = []
    
    for combo in combinations:
        if f'{combo}_CC_Aligned_NCC' in df.columns:
            # 計算NCC統計
            ncc_mean = df[f'{combo}_CC_Aligned_NCC'].mean()
            ncc_std = df[f'{combo}_CC_Aligned_NCC'].std()
            
            # 計算SSIM統計
            ssim_mean = df[f'{combo}_CC_Aligned_SSIM'].mean()
            ssim_std = df[f'{combo}_CC_Aligned_SSIM'].std()
            
            # 計算PSNR統計
            psnr_mean = df[f'{combo}_CC_Aligned_PSNR'].mean()
            psnr_std = df[f'{combo}_CC_Aligned_PSNR'].std()
            
            metrics_data.append({
                '方法名稱': combo,
                'NCC': f"{ncc_mean:.4f} ± {ncc_std:.4f}",
                'SSIM': f"{ssim_mean:.4f} ± {ssim_std:.4f}",
                'PSNR': f"{psnr_mean:.4f} ± {psnr_std:.4f}"
            })
    
    metrics_df = pd.DataFrame(metrics_data)
    metrics_df.to_excel(writer, sheet_name='CC層六種方法指標統計', index=False)


def create_cc_alignment_summary_sheet(df, writer, successful_count, failed_count, total_count):
    """創建CC層對位效果統計工作表"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    summary_data = {
        '項目': [
            'CC層對位效果統計', '',
            '總病患數', '成功處理數', '失敗數', '處理成功率 (%)', 
            '平移距離限制 (像素)', '總平移超限拒絕次數', '平移超限拒絕率 (%)', ''
        ],
        '數值': [
            '', '',
            total_count, successful_count, failed_count, f"{successful_count/total_count*100:.1f}",
            df['Max_Translation_Limit'].iloc[0] if 'Max_Translation_Limit' in df.columns else 100,
            df['Rejected_By_Translation_Combinations'].sum() if 'Rejected_By_Translation_Combinations' in df.columns else 0,
            f"{(df['Rejected_By_Translation_Combinations'].sum()/(successful_count*6))*100:.1f}" if successful_count > 0 and 'Rejected_By_Translation_Combinations' in df.columns else "N/A",
            ''
        ]
    }
    
    # 為每個組合添加CC層統計
    for combination in combinations:
        if f'{combination}_CC_Aligned_MSE' in df.columns:
            # 計算平移超限的情況
            translation_within_limit_count = df[f'{combination}_Translation_Within_Limit'].sum() if f'{combination}_Translation_Within_Limit' in df.columns else len(df)
            translation_within_limit_rate = (translation_within_limit_count / len(df)) * 100
            
            cc_summary = {
                '項目': [
                    f'{combination} - CC層對位統計',
                    f'{combination} - 平移距離在限制內率 (%)',
                    f'{combination} - 平均CC層MSE改善',
                    f'{combination} - 平均CC層PSNR改善 (dB)',
                    f'{combination} - 平均CC層SSIM改善',
                    f'{combination} - 平均CC層NCC改善',
                    f'{combination} - CC層良好對位率 (%)',
                    f'{combination} - 平均填補像素數',
                    f'{combination} - 平均填補比例 (%)',
                    ''
                ],
                '數值': [
                    '',
                    f"{translation_within_limit_rate:.1f}",
                    f"{df[f'{combination}_CC_MSE_Improvement'].mean():.2f}",
                    f"{df[f'{combination}_CC_PSNR_Improvement'].mean():.2f}",
                    f"{df[f'{combination}_CC_SSIM_Improvement'].mean():.4f}",
                    f"{df[f'{combination}_CC_NCC_Improvement'].mean():.4f}",
                    f"{sum(df[f'{combination}_CC_Alignment_Quality'].str.contains('良好'))}/{len(df)} ({sum(df[f'{combination}_CC_Alignment_Quality'].str.contains('良好'))/len(df)*100:.1f}%)" if f'{combination}_CC_Alignment_Quality' in df.columns else "N/A",
                    f"{df[f'{combination}_CC_Filled_Pixels'].mean():.0f}",
                    f"{df[f'{combination}_CC_Filling_Ratio'].mean():.2f}",
                    ''
                ]
            }
            
            summary_data['項目'].extend(cc_summary['項目'])
            summary_data['數值'].extend(cc_summary['數值'])
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='CC層對位效果統計', index=False)


def create_translation_limit_summary_sheet(df, writer):
    """創建平移距離限制統計工作表"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    translation_data = []
    
    for combo in combinations:
        if f'{combo}_Total_Translation' in df.columns:
            avg_translation = df[f'{combo}_Total_Translation'].mean()
            max_translation = df[f'{combo}_Total_Translation'].max()
            min_translation = df[f'{combo}_Total_Translation'].min()
            within_limit_count = df[f'{combo}_Translation_Within_Limit'].sum() if f'{combo}_Translation_Within_Limit' in df.columns else len(df)
            within_limit_rate = (within_limit_count / len(df)) * 100
            rejected_count = df[f'{combo}_Rejected_By_Translation'].sum() if f'{combo}_Rejected_By_Translation' in df.columns else 0
            rejected_rate = (rejected_count / len(df)) * 100
            
            translation_data.append({
                '組合': combo,
                '平均平移距離(像素)': f"{avg_translation:.2f}",
                '最大平移距離(像素)': f"{max_translation:.2f}",
                '最小平移距離(像素)': f"{min_translation:.2f}",
                '在限制內數量': within_limit_count,
                '在限制內比例(%)': f"{within_limit_rate:.1f}",
                '被拒絕數量': rejected_count,
                '被拒絕比例(%)': f"{rejected_rate:.1f}",
                '變換成功率(%)': f"{df[f'{combo}_Transformation_Success'].mean()*100:.1f}"
            })
    
    translation_df = pd.DataFrame(translation_data)
    translation_df.to_excel(writer, sheet_name='平移距離限制統計', index=False)


def create_scp_feature_matching_summary_sheet(df, writer):
    """創建SCP特徵匹配統計工作表"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    scp_data = []
    
    for combo in combinations:
        if f'{combo}_Feature_Points_Pre' in df.columns:
            scp_data.append({
                '組合': combo,
                'SCP特徵點數（治療前）': f"{df[f'{combo}_Feature_Points_Pre'].mean():.0f}",
                'SCP特徵點數（治療後）': f"{df[f'{combo}_Feature_Points_Post'].mean():.0f}",
                '原始匹配數': f"{df[f'{combo}_Raw_Matches'].mean():.0f}",
                '良好匹配數': f"{df[f'{combo}_Good_Matches'].mean():.0f}",
                '內點數': f"{df[f'{combo}_Inliers'].mean():.0f}",
                '檢測時間(秒)': f"{df[f'{combo}_Detection_Time'].mean():.3f}",
                '匹配時間(秒)': f"{df[f'{combo}_Matching_Time'].mean():.3f}",
                '總時間(秒)': f"{df[f'{combo}_Total_Time'].mean():.3f}",
                '變換成功率(%)': f"{df[f'{combo}_Transformation_Success'].mean()*100:.1f}",
                '平移超限拒絕率(%)': f"{df[f'{combo}_Rejected_By_Translation'].mean()*100:.1f}" if f'{combo}_Rejected_By_Translation' in df.columns else "0.0"
            })
    
    scp_df = pd.DataFrame(scp_data)
    scp_df.to_excel(writer, sheet_name='SCP特徵匹配統計', index=False)


def create_cc_method_comparison_sheet(df, writer):
    """創建六種方法CC層表現比較工作表"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    cc_comparison_data = []
    
    for combo in combinations:
        if f'{combo}_CC_Aligned_MSE' in df.columns:
            # 計算良好、中等、不佳的比例（排除平移超限的情況）
            quality_values = df[f'{combo}_CC_Alignment_Quality']
            good_count = sum(quality_values.str.contains('良好', na=False))
            medium_count = sum(quality_values.str.contains('中等', na=False) & ~quality_values.str.contains('平移超限', na=False))
            poor_count = sum(quality_values.str.contains('不佳', na=False) & ~quality_values.str.contains('平移超限', na=False))
            
            cc_comparison_data.append({
                '方法組合': combo,
                'CC層MSE改善': f"{df[f'{combo}_CC_MSE_Improvement'].mean():.2f}",
                'CC層PSNR改善': f"{df[f'{combo}_CC_PSNR_Improvement'].mean():.2f}",
                'CC層SSIM改善': f"{df[f'{combo}_CC_SSIM_Improvement'].mean():.4f}",
                'CC層NCC改善': f"{df[f'{combo}_CC_NCC_Improvement'].mean():.4f}",
                'CC層良好率(%)': f"{good_count/len(df)*100:.1f}",
                'CC層中等率(%)': f"{medium_count/len(df)*100:.1f}",
                'CC層不佳率(%)': f"{poor_count/len(df)*100:.1f}",
                '平移超限率(%)': f"{df[f'{combo}_Rejected_By_Translation'].mean()*100:.1f}" if f'{combo}_Rejected_By_Translation' in df.columns else "0.0",
                '總處理時間(秒)': f"{df[f'{combo}_Total_Time'].mean():.3f}",
                '變換成功率(%)': f"{df[f'{combo}_Transformation_Success'].mean()*100:.1f}"
            })
    
    cc_comparison_df = pd.DataFrame(cc_comparison_data)
    cc_comparison_df.to_excel(writer, sheet_name='六種方法CC層表現比較', index=False)


def create_output_file_index_sheet(df, writer):
    """創建輸出檔案路徑索引工作表"""
    
    combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                   'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
    
    file_index_data = []
    
    for idx, row in df.iterrows():
        patient_id = row['PatientID']
        position = row['Position']
        
        for combo in combinations:
            if f'{combo}_Output_Folder' in row:
                translation_distance = row[f'{combo}_Total_Translation'] if f'{combo}_Total_Translation' in row else 0
                within_limit = row[f'{combo}_Translation_Within_Limit'] if f'{combo}_Translation_Within_Limit' in row else True
                
                file_index_data.append({
                    '病患ID': patient_id,
                    '位置': position,
                    '方法組合': combo,
                    '平移距離(像素)': f"{translation_distance:.2f}",
                    '在限制內': "是" if within_limit else "否",
                    '輸出資料夾': row[f'{combo}_Output_Folder'],
                    '治療前SCP': f"{patient_id}_{position}_{row['PreDate']}_pre_SCP.png",
                    '治療後SCP原始': f"{patient_id}_{position}_{row['PostDate']}_post_SCP_original.png",
                    '治療後SCP對位': f"{patient_id}_{position}_{row['PostDate']}_post_SCP_aligned.png",
                    '治療前CC': f"{patient_id}_{position}_{row['PreDate']}_pre_CC.png",
                    '治療後CC原始': f"{patient_id}_{position}_{row['PostDate']}_post_CC_original.png",
                    '治療後CC對位': f"{patient_id}_{position}_{row['PostDate']}_post_CC_aligned.png",
                    '變換矩陣': f"{patient_id}_{position}_transform_matrix.txt",
                    '對位資訊': f"{patient_id}_{position}_alignment_info.txt"
                })
    
    file_index_df = pd.DataFrame(file_index_data)
    file_index_df.to_excel(writer, sheet_name='輸出檔案路徑索引', index=False)


def run_scp_to_cc_alignment_test(max_translation_pixels=100):
    """
    執行SCP對位結果套用至CC層測試的主要函式
    
    參數:
        max_translation_pixels: 最大允許平移像素數，預設100像素
    """
    
    # === 請修改以下路徑設定 ===
    data_date = '20250622'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_" + data_date
    img_path = PATH + FILE + "/"
    csv_path = f"../../Data/{data_date}_keep_list.xlsx"
    
    # 輸出檔案路徑
    output_base_path = f"../../Data/PCV_{data_date}/CC_Alignment_Results/"
    output_excel_path = f"../../Data/PCV_{data_date}/scp_to_cc_alignment_results.xlsx"
    
    print("=== SCP對位結果套用至CC層測試（加入平移距離限制）===")
    print("工作流程說明:")
    print("   1. 在SCP層（層1）進行特徵檢測和匹配")
    print("   2. 計算變換矩陣")
    print("   3. 檢查平移距離是否超過限制")
    print("   4. 如果平移超限，放棄該次匹配（使用單位矩陣）")
    print("   5. 將變換矩陣套用至SCP層並評估SCP層對位效果")
    print("   6. 將變換矩陣套用至CC層（層4）並評估CC層對位效果")
    print("   7. 六種方法分別存放在不同資料夾")
    print("   8. 每個病患都有詳細的對位資訊檔案（包含SCP層和CC層效果）")
    print("比較組合: 3種特徵方法 × 2種匹配策略 = 6種組合")
    print("特徵方法: SIFT, AKAZE, BRISK")
    print("匹配策略: BruteForce, RANSAC")
    print(f"平移距離限制: {max_translation_pixels} 像素")
    print(f"資料日期: {data_date}")
    print(f"疾病類型: {disease}")
    print(f"影像路徑: {img_path}")
    print(f"病患資料: {csv_path}")
    print(f"輸出根目錄: {output_base_path}")
    print(f"統計檔案: {output_excel_path}")
    print("=" * 80)
    
    # 確保輸出目錄存在
    os.makedirs(os.path.dirname(output_excel_path), exist_ok=True)
    
    # 執行批次測試
    start_time = time.time()
    results_df = optimized_batch_scp_to_cc_alignment_test(csv_path, img_path, output_base_path, 
                                                        output_excel_path, max_translation_pixels)
    total_time = time.time() - start_time
    
    if results_df is not None:
        print(f"\nSCP對位至CC層測試完成！")
        print(f"處理了 {len(results_df)} 位病患")
        print(f"總執行時間: {total_time/60:.1f} 分鐘")
        print(f"結果已儲存至: {output_excel_path}")
        print(f"CC層對位影像已分別儲存至: {output_base_path}")
        
        # 顯示平移距離限制統計
        total_rejected = results_df['Rejected_By_Translation_Combinations'].sum() if 'Rejected_By_Translation_Combinations' in results_df.columns else 0
        total_combinations = len(results_df) * 6
        rejection_rate = (total_rejected / total_combinations) * 100 if total_combinations > 0 else 0
        
        print(f"\n平移距離限制效果:")
        print(f"  平移距離限制: {max_translation_pixels} 像素")
        print(f"  總組合數: {total_combinations}")
        print(f"  平移超限拒絕: {total_rejected} 次")
        print(f"  平移超限拒絕率: {rejection_rate:.1f}%")
        
        # 顯示CC層對位效果統計
        combinations = ['SIFT_BruteForce', 'SIFT_RANSAC', 'AKAZE_BruteForce', 
                       'AKAZE_RANSAC', 'BRISK_BruteForce', 'BRISK_RANSAC']
        
        print(f"\nCC層對位效果統計:")
        print("=" * 140)
        print(f"{'組合':15s} {'變換成功':8s} {'平移超限':8s} {'CC層SSIM改善':12s} {'CC層品質良好%':12s} {'處理時間':8s} {'輸出資料夾':20s}")
        print("-" * 140)
        
        for combo in combinations:
            if f'{combo}_Transformation_Success' in results_df.columns:
                success_rate = results_df[f'{combo}_Transformation_Success'].mean() * 100
                rejection_rate_combo = results_df[f'{combo}_Rejected_By_Translation'].mean() * 100 if f'{combo}_Rejected_By_Translation' in results_df.columns else 0
                cc_ssim_improvement = results_df[f'{combo}_CC_SSIM_Improvement'].mean()
                cc_good_quality_rate = sum(results_df[f'{combo}_CC_Alignment_Quality'].str.contains('良好', na=False)) / len(results_df) * 100 if f'{combo}_CC_Alignment_Quality' in results_df.columns else 0
                total_time_combo = results_df[f'{combo}_Total_Time'].mean()
                
                print(f"{combo:15s} {success_rate:7.1f}% {rejection_rate_combo:7.1f}% {cc_ssim_improvement:11.4f} {cc_good_quality_rate:11.1f}% "
                      f"{total_time_combo:7.3f}s {'✓':19s}")
        
        print("=" * 140)
        
        # 顯示六種方法的NCC、SSIM、PSNR統計表
        print(f"\n六種方法CC層指標統計 (平均值 ± 標準差):")
        print("=" * 100)
        print(f"{'方法名稱':20s} {'NCC':20s} {'SSIM':20s} {'PSNR':20s}")
        print("-" * 100)
        
        for combo in combinations:
            if f'{combo}_CC_Aligned_NCC' in results_df.columns:
                # 計算NCC統計
                ncc_mean = results_df[f'{combo}_CC_Aligned_NCC'].mean()
                ncc_std = results_df[f'{combo}_CC_Aligned_NCC'].std()
                
                # 計算SSIM統計
                ssim_mean = results_df[f'{combo}_CC_Aligned_SSIM'].mean()
                ssim_std = results_df[f'{combo}_CC_Aligned_SSIM'].std()
                
                # 計算PSNR統計
                psnr_mean = results_df[f'{combo}_CC_Aligned_PSNR'].mean()
                psnr_std = results_df[f'{combo}_CC_Aligned_PSNR'].std()
                
                print(f"{combo:20s} {ncc_mean:.4f} ± {ncc_std:.4f}     {ssim_mean:.4f} ± {ssim_std:.4f}     {psnr_mean:.4f} ± {psnr_std:.4f}")
        
        print("=" * 100)
        
        # 找出CC層最佳方法
        print(f"\nCC層對位效果最佳方法:")
        
        for metric, label in [('CC_SSIM_Improvement', 'SSIM改善'), 
                             ('CC_NCC_Improvement', 'NCC改善'),
                             ('CC_PSNR_Improvement', 'PSNR改善')]:
            best_method = max(combinations, key=lambda c: results_df[f'{c}_{metric}'].mean() 
                            if f'{c}_{metric}' in results_df.columns else 0)
            best_value = results_df[f'{best_method}_{metric}'].mean()
            print(f"   CC層{label}最佳: {best_method} ({best_value:.4f})")
        
        # CC層品質分布統計
        print(f"\nCC層對位品質分布:")
        for combo in combinations:
            if f'{combo}_CC_Alignment_Quality' in results_df.columns:
                quality_values = results_df[f'{combo}_CC_Alignment_Quality']
                good = sum(quality_values.str.contains('良好', na=False))
                medium = sum(quality_values.str.contains('中等', na=False) & ~quality_values.str.contains('平移超限', na=False))
                bad = sum(quality_values.str.contains('不佳', na=False) & ~quality_values.str.contains('平移超限', na=False))
                rejected = sum(quality_values.str.contains('平移超限', na=False))
                print(f"   {combo:15s}: 良好={good:2d} 中等={medium:2d} 不佳={bad:2d} 平移超限={rejected:2d}")
        
        print(f"\n輸出資料夾結構:")
        print(f"   {output_base_path}")
        print(f"   ├── 病患ID_位置/")
        print(f"   │   ├── SIFT_BruteForce/")
        print(f"   │   │   ├── 病患ID_位置_日期_pre_SCP.png")
        print(f"   │   │   ├── 病患ID_位置_日期_post_SCP_original.png")
        print(f"   │   │   ├── 病患ID_位置_日期_post_SCP_aligned.png")
        print(f"   │   │   ├── 病患ID_位置_日期_pre_CC.png")
        print(f"   │   │   ├── 病患ID_位置_日期_post_CC_original.png")
        print(f"   │   │   ├── 病患ID_位置_日期_post_CC_aligned.png")
        print(f"   │   │   ├── 病患ID_位置_transform_matrix.txt")
        print(f"   │   │   └── 病患ID_位置_alignment_info.txt")
        print(f"   │   ├── SIFT_RANSAC/")
        print(f"   │   ├── AKAZE_BruteForce/")
        print(f"   │   ├── AKAZE_RANSAC/")
        print(f"   │   ├── BRISK_BruteForce/")
        print(f"   │   └── BRISK_RANSAC/")
        print(f"   └── ...")
        
        print(f"\n檔案說明:")
        print(f"   • pre_SCP.png: 治療前SCP層影像（用於特徵匹配）")
        print(f"   • post_SCP_original.png: 原始治療後SCP層影像")
        print(f"   • post_SCP_aligned.png: 對位後SCP層影像")
        print(f"   • pre_CC.png: 治療前CC層影像（參考）")
        print(f"   • post_CC_original.png: 原始治療後CC層影像")
        print(f"   • post_CC_aligned.png: 對位後CC層影像")
        print(f"   • transform_matrix.txt: 3x3變換矩陣")
        print(f"   • alignment_info.txt: 詳細對位資訊和評估結果（包含SCP層和CC層對位效果）")
        
        print(f"\n總結:")
        print(f"   • 成功在SCP層進行特徵匹配並評估SCP層對位效果")
        print(f"   • 將SCP層的對位結果套用至CC層並評估CC層對位效果")
        print(f"   • 加入平移距離限制（{max_translation_pixels} 像素），避免過度對位")
        print(f"   • 六種方法的結果已分別儲存至不同資料夾")
        print(f"   • 每個病患都有完整的SCP層和CC層對位檔案和評估報告")
        print(f"   • Excel統計報告包含SCP層和CC層的詳細對位效果分析")
        
    return results_df


if __name__ == "__main__":
    # 執行SCP對位結果套用至CC層測試（可調整平移距離限制）
    max_translation_limit = 100  # 可修改此值來調整平移距離限制
    results = run_scp_to_cc_alignment_test(max_translation_pixels=max_translation_limit)