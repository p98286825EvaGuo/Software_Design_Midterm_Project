from alignment import *
import pandas as pd
import os
import cv2
import numpy as np
from datetime import datetime

def pure_feature_matching_alignment(pre_img_path, post_img_path, patient_id, position, clinic_0, clinic_3):
    """
    純特徵匹配對位測試（不做任何限制）
    
    參數:
        pre_img_path: 治療前影像路徑
        post_img_path: 治療後影像路徑
        patient_id, position, clinic_0, clinic_3: 病患資訊
        
    返回:
        dict: 包含所有結果的字典
    """
    try:
        # 讀取影像
        pre_img = cv2.imread(pre_img_path, cv2.IMREAD_GRAYSCALE)
        post_img = cv2.imread(post_img_path, cv2.IMREAD_GRAYSCALE)
        
        if pre_img is None or post_img is None:
            return None
            
        # 確保影像大小一致
        if pre_img.shape != post_img.shape:
            post_img = cv2.resize(post_img, (pre_img.shape[1], pre_img.shape[0]))
        
        h, w = pre_img.shape
        
        # 計算未對位的指標
        unaligned_metrics = compute_metrics_excluding_black_regions(pre_img, post_img)
        if not unaligned_metrics:
            return None
        
        # === 純特徵匹配流程 ===
        
        # 1. CLAHE增強
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        pre_enhanced = clahe.apply(pre_img)
        post_enhanced = clahe.apply(post_img)
        
        # 2. SIFT特徵檢測（全影像，不分區域）
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(pre_enhanced, None)
        kp2, des2 = sift.detectAndCompute(post_enhanced, None)
        
        print(f"  檢測到特徵點: 治療前={len(kp1)}, 治療後={len(kp2)}")
        
        # 3. 特徵匹配（使用更寬鬆的條件）
        bf = cv2.BFMatcher()
        matches = []
        
        if des1 is not None and des2 is not None and len(des1) > 0 and len(des2) > 0:
            raw_matches = bf.knnMatch(des1, des2, k=2)
            
            # 使用比較寬鬆的Lowe's ratio test
            for m in raw_matches:
                if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:  # 更寬鬆的閾值
                    matches.append(m[0])
        
        print(f"  匹配的特徵點數: {len(matches)}")
        
        # 4. 計算變換矩陣（不做任何限制）
        H = None
        method_used = 'PureFeatureMatching'
        transformation_success = False
        
        if len(matches) >= 4:  # Homography最少需要4個點
            # 提取匹配點
            pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            
            # 直接計算Homography（不做任何檢查或限制）
            try:
                H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
                
                if H is not None and H.shape == (3, 3):
                    transformation_success = True
                    print(f"  ✅ 成功計算Homography矩陣")
                    
                    # 計算變換參數（僅用於記錄）
                    translation = (float(H[0, 2]), float(H[1, 2]))
                    rotation_angle = float(np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi)
                    scale_x = float(np.linalg.norm(H[:, 0]))
                    scale_y = float(np.linalg.norm(H[:, 1]))
                    
                    print(f"  變換參數: 平移=({translation[0]:.2f}, {translation[1]:.2f}), "
                          f"旋轉={rotation_angle:.2f}°, 縮放=({scale_x:.2f}, {scale_y:.2f})")
                    
                else:
                    print(f"  ❌ Homography計算失敗")
                    
            except Exception as e:
                print(f"  ❌ Homography計算異常: {str(e)}")
        
        else:
            print(f"  ❌ 特徵點不足，無法計算Homography (需要≥4個，實際{len(matches)}個)")
        
        # 5. 如果特徵匹配失敗，使用單位矩陣（不對位）
        if not transformation_success:
            H = np.eye(3, dtype=np.float32)
            method_used = 'NoAlignment'
            translation = (0.0, 0.0)
            rotation_angle = 0.0
            scale_x = 1.0
            scale_y = 1.0
            print(f"  使用單位矩陣（不進行對位）")
        
        # 6. 應用變換
        aligned_post = cv2.warpPerspective(post_img, H, (w, h))
        
        # 7. 填補黑色區域
        black_regions = (aligned_post == 0)
        original_black_count = np.sum(black_regions)
        
        filled_aligned_post = aligned_post.copy()
        filled_aligned_post[black_regions] = pre_img[black_regions]
        
        remaining_black_count = np.sum(filled_aligned_post == 0)
        filled_pixels = original_black_count - remaining_black_count
        
        print(f"  填補像素數: {filled_pixels}")
        
        # 8. 計算對位後指標
        aligned_metrics = compute_metrics_excluding_black_regions(pre_img, filled_aligned_post)
        if not aligned_metrics:
            return None
        
        # 9. 計算改善程度
        mse_improvement = unaligned_metrics['MSE'] - aligned_metrics['MSE']
        psnr_improvement = aligned_metrics['PSNR'] - unaligned_metrics['PSNR']
        ssim_improvement = aligned_metrics['SSIM'] - unaligned_metrics['SSIM']
        ncc_improvement = aligned_metrics['NCC'] - unaligned_metrics['NCC']
        
        improvements = [mse_improvement > 0, psnr_improvement > 0, ssim_improvement > 0, ncc_improvement > 0]
        improvement_count = sum(improvements)
        
        # 評估對位效果
        if improvement_count >= 3:
            alignment_quality = "良好"
        elif improvement_count >= 2:
            alignment_quality = "中等"
        else:
            alignment_quality = "不佳"
        
        # 返回結果
        return {
            'PatientID': patient_id,
            'Position': position,
            'PreDate': clinic_0,
            'PostDate': clinic_3,
            'Method': method_used,
            'Feature_Points_Pre': len(kp1) if kp1 else 0,
            'Feature_Points_Post': len(kp2) if kp2 else 0,
            'Matched_Features': len(matches),
            'Transformation_Success': transformation_success,
            'Translation_X': translation[0],
            'Translation_Y': translation[1], 
            'Total_Translation': np.sqrt(translation[0]**2 + translation[1]**2),
            'Rotation_Angle': rotation_angle,
            'Scale_X': scale_x,
            'Scale_Y': scale_y,
            'Unaligned_MSE': unaligned_metrics['MSE'],
            'Unaligned_PSNR': unaligned_metrics['PSNR'],
            'Unaligned_SSIM': unaligned_metrics['SSIM'],
            'Unaligned_NCC': unaligned_metrics['NCC'],
            'Aligned_MSE': aligned_metrics['MSE'],
            'Aligned_PSNR': aligned_metrics['PSNR'],
            'Aligned_SSIM': aligned_metrics['SSIM'],
            'Aligned_NCC': aligned_metrics['NCC'],
            'Valid_Pixels_Ratio': 100.0,
            'MSE_Improvement': mse_improvement,
            'PSNR_Improvement': psnr_improvement,
            'SSIM_Improvement': ssim_improvement,
            'NCC_Improvement': ncc_improvement,
            'Improvement_Count': improvement_count,
            'Alignment_Quality': alignment_quality,
            'Filled_Pixels': filled_pixels,
            'Original_Black_Pixels': original_black_count,
            'Filling_Ratio': (filled_pixels / (h * w)) * 100 if h * w > 0 else 0
        }
        
    except Exception as e:
        print(f"  ❌ 處理錯誤: {str(e)}")
        return None


def batch_pure_feature_matching_test(csv_path, img_path, output_excel_path="pure_feature_matching_results.xlsx"):
    """
    批次測試純特徵匹配對位效果
    
    參數:
        csv_path: 病患資料Excel檔案路徑
        img_path: 影像根目錄路徑
        output_excel_path: 輸出Excel檔案路徑
        
    返回:
        DataFrame: 包含所有病患結果的統計資料
    """
    print("=== 純特徵匹配對位批次測試 ===")
    print(f"讀取病患資料: {csv_path}")
    print(f"影像路徑: {img_path}")
    print(f"輸出檔案: {output_excel_path}")
    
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
    transformation_success_count = 0
    
    print(f"\n開始處理病患...")
    print("=" * 80)
    
    for i in range(len(patient_list)):
        patient_id = patient_list[i]
        position = position_list[i]
        clinic_0 = clinic_0_list[i]
        clinic_3 = clinic_3_list[i]
        
        print(f"[{i+1:3d}/{len(patient_list)}] 處理病患: {patient_id}_{position}")
        
        # 建構影像路徑
        pre_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
        post_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        
        # 檢查檔案是否存在
        if not os.path.exists(pre_SCP_path):
            print(f"  ❌ 找不到治療前影像")
            failed_count += 1
            continue
            
        if not os.path.exists(post_SCP_path):
            print(f"  ❌ 找不到治療後影像") 
            failed_count += 1
            continue
        
        try:
            # 執行純特徵匹配測試
            result = pure_feature_matching_alignment(
                pre_SCP_path, post_SCP_path, patient_id, position, clinic_0, clinic_3
            )
            
            if result:
                results.append(result)
                successful_count += 1
                
                if result['Transformation_Success']:
                    transformation_success_count += 1
                    status = "✅ 特徵匹配成功"
                else:
                    status = "⚠️  特徵匹配失敗（使用單位矩陣）"
                    
                print(f"  {status}")
                print(f"    匹配特徵: {result['Matched_Features']}, "
                      f"填補像素: {result['Filled_Pixels']}, "
                      f"品質: {result['Alignment_Quality']}")
            else:
                print(f"  ❌ 處理失敗")
                failed_count += 1
                
        except Exception as e:
            print(f"  ❌ 錯誤: {str(e)}")
            failed_count += 1
    
    print("=" * 80)
    print(f"處理完成!")
    print(f"成功處理: {successful_count}/{len(patient_list)} ({successful_count/len(patient_list)*100:.1f}%)")
    print(f"特徵匹配成功: {transformation_success_count}/{successful_count} ({transformation_success_count/successful_count*100:.1f}%)")
    print(f"失敗: {failed_count}")
    
    if not results:
        print("沒有成功處理任何病患，無法生成Excel檔案")
        return None
    
    # 轉換為DataFrame
    df = pd.DataFrame(results)
    
    # 創建綜合Excel報告
    create_pure_feature_matching_report(df, output_excel_path, successful_count, failed_count, 
                                       transformation_success_count, len(patient_list))
    
    return df


def add_statistics_rows(df):
    """
    為DataFrame添加平均值和標準差行
    
    參數:
        df: 原始DataFrame
        
    返回:
        DataFrame: 包含統計行的新DataFrame
    """
    # 確定哪些欄位是數值型
    numeric_columns = []
    non_numeric_columns = []
    
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64'] or col in [
            'Feature_Points_Pre', 'Feature_Points_Post', 'Matched_Features',
            'Translation_X', 'Translation_Y', 'Total_Translation', 'Rotation_Angle',
            'Scale_X', 'Scale_Y', 'Unaligned_MSE', 'Unaligned_PSNR', 'Unaligned_SSIM',
            'Unaligned_NCC', 'Aligned_MSE', 'Aligned_PSNR', 'Aligned_SSIM', 'Aligned_NCC',
            'Valid_Pixels_Ratio', 'MSE_Improvement', 'PSNR_Improvement', 'SSIM_Improvement',
            'NCC_Improvement', 'Improvement_Count', 'Filled_Pixels', 'Original_Black_Pixels',
            'Filling_Ratio'
        ]:
            numeric_columns.append(col)
        else:
            non_numeric_columns.append(col)
    
    # 創建平均值行
    mean_row = {}
    for col in df.columns:
        if col in numeric_columns:
            if col == 'Transformation_Success':
                # 布林值特殊處理：計算成功率
                mean_row[col] = f"{df[col].sum()}/{len(df)} ({df[col].mean()*100:.1f}%)"
            else:
                mean_row[col] = df[col].mean()
        elif col == 'PatientID':
            mean_row[col] = '平均值'
        else:
            mean_row[col] = ''
    
    # 創建標準差行
    std_row = {}
    for col in df.columns:
        if col in numeric_columns:
            if col == 'Transformation_Success':
                # 布林值標準差意義不大
                std_row[col] = ''
            else:
                std_row[col] = df[col].std()
        elif col == 'PatientID':
            std_row[col] = '標準差'
        else:
            std_row[col] = ''
    
    # 創建新的DataFrame並添加統計行
    df_with_stats = df.copy()
    df_with_stats = pd.concat([df_with_stats, pd.DataFrame([mean_row])], ignore_index=True)
    df_with_stats = pd.concat([df_with_stats, pd.DataFrame([std_row])], ignore_index=True)
    
    return df_with_stats


def create_pure_feature_matching_report(df, output_excel_path, successful_count, failed_count, 
                                       transformation_success_count, total_count):
    """
    創建純特徵匹配的綜合Excel報告
    """
    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        
        # === 工作表1: 原始資料（含統計） ===
        df_with_stats = add_statistics_rows(df)
        df_with_stats.to_excel(writer, sheet_name='原始資料', index=False)
        
        # === 工作表2: 統計摘要 ===
        create_pure_feature_summary_sheet(df, writer, successful_count, failed_count, 
                                         transformation_success_count, total_count)
        
        # === 工作表3: 特徵匹配分析 ===
        create_feature_matching_analysis_sheet(df, writer)
        
        # === 工作表4: 變換參數分析 ===
        create_transformation_analysis_sheet(df, writer)
        
        # === 工作表5: 指標改善分析 ===
        create_metrics_improvement_analysis_sheet(df, writer)
        
        # === 工作表6: 對位品質分析 ===
        create_alignment_quality_analysis_sheet(df, writer)
    
    print(f"✅ 純特徵匹配測試報告已儲存至: {output_excel_path}")


def create_pure_feature_summary_sheet(df, writer, successful_count, failed_count, 
                                     transformation_success_count, total_count):
    """創建統計摘要工作表"""
    
    # 篩選成功進行變換的資料
    successful_df = df[df['Transformation_Success'] == True]
    
    summary_data = {
        '項目': [
            '總病患數', '成功處理數', '失敗數', '處理成功率 (%)',
            '特徵匹配成功數', '特徵匹配成功率 (%)', '',
            '平均特徵點數（治療前）', '平均特徵點數（治療後）', '平均匹配特徵數', '',
            '平均平移距離 (pixels)', '平移距離標準差', '最大平移距離', '最小平移距離', '',
            '平均旋轉角度 (度)', '旋轉角度標準差', '最大旋轉角度', '最小旋轉角度', '',
            '平均縮放比例X', '平均縮放比例Y', '',
            '未對位平均MSE', '對位後平均MSE', 'MSE平均改善', '',
            '未對位平均PSNR (dB)', '對位後平均PSNR (dB)', 'PSNR平均改善 (dB)', '',
            '未對位平均SSIM', '對位後平均SSIM', 'SSIM平均改善', '',
            '未對位平均NCC', '對位後平均NCC', 'NCC平均改善',
        ],
        '數值': [
            total_count, successful_count, failed_count, f"{successful_count/total_count*100:.1f}",
            transformation_success_count, f"{transformation_success_count/successful_count*100:.1f}" if successful_count > 0 else "0.0", '',
            f"{df['Feature_Points_Pre'].mean():.0f}", f"{df['Feature_Points_Post'].mean():.0f}", f"{df['Matched_Features'].mean():.0f}", '',
            f"{successful_df['Total_Translation'].mean():.2f}" if len(successful_df) > 0 else "N/A",
            f"{successful_df['Total_Translation'].std():.2f}" if len(successful_df) > 0 else "N/A",
            f"{successful_df['Total_Translation'].max():.2f}" if len(successful_df) > 0 else "N/A",
            f"{successful_df['Total_Translation'].min():.2f}" if len(successful_df) > 0 else "N/A", '',
            f"{successful_df['Rotation_Angle'].mean():.2f}" if len(successful_df) > 0 else "N/A",
            f"{successful_df['Rotation_Angle'].std():.2f}" if len(successful_df) > 0 else "N/A",
            f"{successful_df['Rotation_Angle'].max():.2f}" if len(successful_df) > 0 else "N/A",
            f"{successful_df['Rotation_Angle'].min():.2f}" if len(successful_df) > 0 else "N/A", '',
            f"{successful_df['Scale_X'].mean():.2f}" if len(successful_df) > 0 else "N/A",
            f"{successful_df['Scale_Y'].mean():.2f}" if len(successful_df) > 0 else "N/A", '',
            f"{df['Unaligned_MSE'].mean():.2f}", f"{df['Aligned_MSE'].mean():.2f}", f"{df['MSE_Improvement'].mean():.2f}", '',
            f"{df['Unaligned_PSNR'].mean():.2f}", f"{df['Aligned_PSNR'].mean():.2f}", f"{df['PSNR_Improvement'].mean():.2f}", '',
            f"{df['Unaligned_SSIM'].mean():.4f}", f"{df['Aligned_SSIM'].mean():.4f}", f"{df['SSIM_Improvement'].mean():.4f}", '',
            f"{df['Unaligned_NCC'].mean():.4f}", f"{df['Aligned_NCC'].mean():.4f}", f"{df['NCC_Improvement'].mean():.4f}",
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='統計摘要', index=False)


def create_feature_matching_analysis_sheet(df, writer):
    """創建特徵匹配分析工作表"""
    
    # 特徵點數量分析
    feature_ranges = [
        ("0-50", sum((df['Matched_Features'] >= 0) & (df['Matched_Features'] < 50))),
        ("50-100", sum((df['Matched_Features'] >= 50) & (df['Matched_Features'] < 100))),
        ("100-200", sum((df['Matched_Features'] >= 100) & (df['Matched_Features'] < 200))),
        ("200-500", sum((df['Matched_Features'] >= 200) & (df['Matched_Features'] < 500))),
        ("500+", sum(df['Matched_Features'] >= 500))
    ]
    
    feature_analysis = {
        '匹配特徵數範圍': [r[0] for r in feature_ranges],
        '病患數': [r[1] for r in feature_ranges],
        '比例 (%)': [f"{r[1]/len(df)*100:.1f}" for r in feature_ranges]
    }
    
    feature_df = pd.DataFrame(feature_analysis)
    feature_df.to_excel(writer, sheet_name='特徵匹配分析', index=False)


def create_transformation_analysis_sheet(df, writer):
    """創建變換參數分析工作表"""
    
    # 只分析成功變換的資料
    successful_df = df[df['Transformation_Success'] == True]
    
    if len(successful_df) == 0:
        # 如果沒有成功的變換，創建空表
        empty_df = pd.DataFrame({'說明': ['沒有成功的特徵匹配變換']})
        empty_df.to_excel(writer, sheet_name='變換參數分析', index=False)
        return
    
    # 平移距離分析
    translation_ranges = [
        ("0-10 pixels", sum((successful_df['Total_Translation'] >= 0) & (successful_df['Total_Translation'] < 10))),
        ("10-30 pixels", sum((successful_df['Total_Translation'] >= 10) & (successful_df['Total_Translation'] < 30))),
        ("30-50 pixels", sum((successful_df['Total_Translation'] >= 30) & (successful_df['Total_Translation'] < 50))),
        ("50-100 pixels", sum((successful_df['Total_Translation'] >= 50) & (successful_df['Total_Translation'] < 100))),
        ("100+ pixels", sum(successful_df['Total_Translation'] >= 100))
    ]
    
    # 旋轉角度分析
    rotation_ranges = [
        ("0-5°", sum((successful_df['Rotation_Angle'].abs() >= 0) & (successful_df['Rotation_Angle'].abs() < 5))),
        ("5-15°", sum((successful_df['Rotation_Angle'].abs() >= 5) & (successful_df['Rotation_Angle'].abs() < 15))),
        ("15-30°", sum((successful_df['Rotation_Angle'].abs() >= 15) & (successful_df['Rotation_Angle'].abs() < 30))),
        ("30-45°", sum((successful_df['Rotation_Angle'].abs() >= 30) & (successful_df['Rotation_Angle'].abs() < 45))),
        ("45°+", sum(successful_df['Rotation_Angle'].abs() >= 45))
    ]
    
    transformation_analysis = {
        '變換類型': ['平移距離'] * 5 + ['旋轉角度'] * 5,
        '範圍': [r[0] for r in translation_ranges] + [r[0] for r in rotation_ranges],
        '病患數': [r[1] for r in translation_ranges] + [r[1] for r in rotation_ranges],
        '比例 (%)': [f"{r[1]/len(successful_df)*100:.1f}" for r in translation_ranges] + 
                   [f"{r[1]/len(successful_df)*100:.1f}" for r in rotation_ranges]
    }
    
    transformation_df = pd.DataFrame(transformation_analysis)
    transformation_df.to_excel(writer, sheet_name='變換參數分析', index=False)


def create_metrics_improvement_analysis_sheet(df, writer):
    """創建指標改善分析工作表"""
    
    improvement_stats = {
        '指標': ['MSE', 'PSNR', 'SSIM', 'NCC'],
        '改善病患數': [
            sum(df['MSE_Improvement'] > 0),
            sum(df['PSNR_Improvement'] > 0),
            sum(df['SSIM_Improvement'] > 0),
            sum(df['NCC_Improvement'] > 0)
        ],
        '改善比例 (%)': [
            f"{sum(df['MSE_Improvement'] > 0)/len(df)*100:.1f}",
            f"{sum(df['PSNR_Improvement'] > 0)/len(df)*100:.1f}",
            f"{sum(df['SSIM_Improvement'] > 0)/len(df)*100:.1f}",
            f"{sum(df['NCC_Improvement'] > 0)/len(df)*100:.1f}"
        ],
        '平均改善量': [
            f"{df['MSE_Improvement'].mean():.2f}",
            f"{df['PSNR_Improvement'].mean():.2f}",
            f"{df['SSIM_Improvement'].mean():.4f}",
            f"{df['NCC_Improvement'].mean():.4f}"
        ],
        '最大改善量': [
            f"{df['MSE_Improvement'].max():.2f}",
            f"{df['PSNR_Improvement'].max():.2f}",
            f"{df['SSIM_Improvement'].max():.2f}",
            f"{df['NCC_Improvement'].max():.2f}"
        ]
    }
    
    improvement_df = pd.DataFrame(improvement_stats)
    improvement_df.to_excel(writer, sheet_name='指標改善分析', index=False)


def create_alignment_quality_analysis_sheet(df, writer):
    """創建對位品質分析工作表"""
    
    quality_counts = df['Alignment_Quality'].value_counts()
    
    quality_analysis = {
        '對位品質': quality_counts.index.tolist(),
        '病患數': quality_counts.values.tolist(),
        '比例 (%)': [f"{count/len(df)*100:.1f}" for count in quality_counts.values]
    }
    
    quality_df = pd.DataFrame(quality_analysis)
    quality_df.to_excel(writer, sheet_name='對位品質分析', index=False)


def run_pure_feature_matching_test():
    """
    執行純特徵匹配測試的主要函式
    """
    
    # === 請修改以下路徑設定 ===
    data_date = '20250622'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_" + data_date
    img_path = PATH + FILE + "/"
    csv_path = f"../../Data/{data_date}_keep_list.xlsx"
    
    # 輸出檔案路徑
    output_excel_path = f"../../Data/PCV_{data_date}/pure_feature_matching_test_results.xlsx"
    
    print("=== 純特徵匹配對位測試 ===")
    print("⚠️  注意: 此測試不做任何變換限制，可能產生極端的變換結果")
    print(f"資料日期: {data_date}")
    print(f"疾病類型: {disease}")
    print(f"影像路徑: {img_path}")
    print(f"病患資料: {csv_path}")
    print(f"輸出檔案: {output_excel_path}")
    print("=" * 60)
    
    # 確保輸出目錄存在
    os.makedirs(os.path.dirname(output_excel_path), exist_ok=True)
    
    # 執行批次測試
    results_df = batch_pure_feature_matching_test(csv_path, img_path, output_excel_path)
    
    if results_df is not None:
        print(f"\n✅ 測試完成！")
        print(f"📊 處理了 {len(results_df)} 位病患")
        print(f"📁 結果已儲存至: {output_excel_path}")
        
        # 顯示簡要統計
        successful_transformations = results_df[results_df['Transformation_Success'] == True]
        
        print(f"\n📈 快速統計:")
        print(f"   特徵匹配成功率: {len(successful_transformations)}/{len(results_df)} ({len(successful_transformations)/len(results_df)*100:.1f}%)")
        
        if len(successful_transformations) > 0:
            print(f"   平均平移距離: {successful_transformations['Total_Translation'].mean():.2f} pixels")
            print(f"   平均旋轉角度: {successful_transformations['Rotation_Angle'].mean():.2f}°")
            print(f"   平均匹配特徵數: {successful_transformations['Matched_Features'].mean():.0f}")
        
        print(f"   MSE平均改善: {results_df['MSE_Improvement'].mean():.2f}")
        print(f"   PSNR平均改善: {results_df['PSNR_Improvement'].mean():.2f} dB")
        print(f"   SSIM平均改善: {results_df['SSIM_Improvement'].mean():.4f}")
        print(f"   NCC平均改善: {results_df['NCC_Improvement'].mean():.4f}")
        
        # 對位品質分布
        quality_counts = results_df['Alignment_Quality'].value_counts()
        print(f"\n🎯 對位品質分布:")
        for quality, count in quality_counts.items():
            print(f"   {quality}: {count} 位 ({count/len(results_df)*100:.1f}%)")
        
        # NCC負值檢查
        ncc_negative_count = sum(results_df['Aligned_NCC'] < 0)
        if ncc_negative_count > 0:
            print(f"\n⚠️  NCC負值警告: {ncc_negative_count} 位病患的對位後NCC為負值")
        else:
            print(f"\n✅ NCC正常: 沒有病患的NCC為負值")
    
    return results_df


# 為模板匹配函式也添加統計功能
def create_comprehensive_excel_report_with_filling_and_stats(df, output_excel_path, successful_count, failed_count, total_count):
    """
    創建包含填補統計分析和統計摘要的綜合Excel報告
    """
    from datetime import datetime
    import pandas as pd
    
    # 準備要寫入Excel的多個工作表
    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        
        # === 工作表1: 原始資料（含統計） ===
        df_with_stats = add_statistics_rows(df)
        df_with_stats.to_excel(writer, sheet_name='原始資料', index=False)
        
        # === 工作表2: 統計摘要（包含填補統計） ===
        create_summary_sheet_with_filling(df, writer, successful_count, failed_count, total_count)
        
        # === 工作表3: 改善分析 ===
        create_improvement_analysis_sheet(df, writer)
        
        # === 工作表4: 位移分析 ===
        create_shift_analysis_sheet(df, writer)
        
        # === 工作表5: 對位品質分析 ===
        create_quality_analysis_sheet(df, writer)
        
        # === 工作表6: 填補效果分析 ===
        create_filling_analysis_sheet(df, writer)
    
    print(f"✅ Excel報告已儲存至: {output_excel_path}")


# 同時為原來的函式添加統計功能選項
def create_comprehensive_excel_report_with_filling(df, output_excel_path, successful_count, failed_count, total_count, add_stats=True):
    """
    創建包含填補統計分析的綜合Excel報告
    
    參數:
        add_stats: 是否添加統計行（平均值和標準差）
    """
    from datetime import datetime
    import pandas as pd
    
    # 準備要寫入Excel的多個工作表
    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        
        # === 工作表1: 原始資料 ===
        if add_stats:
            df_with_stats = add_statistics_rows(df)
            df_with_stats.to_excel(writer, sheet_name='原始資料', index=False)
        else:
            df.to_excel(writer, sheet_name='原始資料', index=False)
        
        # === 其他工作表保持不變 ===
        create_summary_sheet_with_filling(df, writer, successful_count, failed_count, total_count)
        create_improvement_analysis_sheet(df, writer)
        create_shift_analysis_sheet(df, writer)
        create_quality_analysis_sheet(df, writer)
        create_filling_analysis_sheet(df, writer)
    
    print(f"✅ Excel報告已儲存至: {output_excel_path}")


def print_quick_statistics(df, title="統計摘要"):
    """
    在控制台快速顯示統計資訊
    """
    print(f"\n📊 {title}")
    print("=" * 60)
    
    # 數值欄位統計
    numeric_cols = ['Unaligned_MSE', 'Unaligned_PSNR', 'Unaligned_SSIM', 'Unaligned_NCC',
                   'Aligned_MSE', 'Aligned_PSNR', 'Aligned_SSIM', 'Aligned_NCC',
                   'MSE_Improvement', 'PSNR_Improvement', 'SSIM_Improvement', 'NCC_Improvement']
    
    available_cols = [col for col in numeric_cols if col in df.columns]
    
    for col in available_cols:
        mean_val = df[col].mean()
        std_val = df[col].std()
        
        if 'MSE' in col:
            print(f"{col:20s}: {mean_val:8.2f} ± {std_val:6.2f}")
        elif 'PSNR' in col:
            print(f"{col:20s}: {mean_val:8.2f} ± {std_val:6.2f} dB")
        elif 'SSIM' in col or 'NCC' in col:
            print(f"{col:20s}: {mean_val:8.4f} ± {std_val:6.4f}")
    
    print("=" * 60)


# 添加統計功能的函式
if __name__ == "__main__":
    # 執行純特徵匹配測試
    results = run_pure_feature_matching_test()