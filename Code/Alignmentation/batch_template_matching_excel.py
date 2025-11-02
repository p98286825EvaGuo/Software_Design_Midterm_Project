from alignment import *
import pandas as pd
import os
import cv2
import numpy as np
from datetime import datetime

def get_patient_data(csv_path):
    """
    從Excel檔案讀取病患資料
    """
    try:
        df = pd.read_excel(csv_path, engine='openpyxl', dtype=str)
        patient_list = df['RecordNumber'].astype(str).tolist()
        position_list = df['position'].astype(str).tolist()
        clinic_0_list = df['clinic_0'].astype(str).tolist()
        clinic_3_list = df['clinic_3'].astype(str).tolist()
        return patient_list, position_list, clinic_0_list, clinic_3_list
    except Exception as e:
        print(f"讀取病患資料時發生錯誤: {str(e)}")
        raise e

def process_single_patient_template_matching_with_filling(pre_img_path, post_img_path, patient_id, position, clinic_0, clinic_3):
    """
    處理單一病患的模板匹配對位比較（使用治療前影像填補黑色區域）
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
        
        # 使用模板匹配計算位移
        center_point = (w // 2, h // 2)
        shift_x, shift_y = pointMatch_direct(pre_img, post_img, center_point, method=cv2.TM_CCOEFF_NORMED)
        
        # 計算總位移距離
        total_shift = np.sqrt(shift_x**2 + shift_y**2)
        
        # 創建平移變換矩陣
        translation_matrix = np.array([[1.0, 0.0, shift_x], 
                                     [0.0, 1.0, shift_y], 
                                     [0.0, 0.0, 1.0]], dtype=np.float32)
        
        # 應用變換得到對位後的影像
        aligned_post = cv2.warpPerspective(post_img, translation_matrix, (w, h))
        
        # === 關鍵改進：用治療前影像填補黑色區域 ===
        # 找到對位後影像中的黑色區域（變換產生的空白區域）
        black_regions = (aligned_post == 0)
        
        # 記錄原始的黑色區域數量
        original_black_count = np.sum(black_regions)
        
        # 用治療前影像的相對位置填補黑色區域
        filled_aligned_post = aligned_post.copy()
        filled_aligned_post[black_regions] = pre_img[black_regions]
        
        # 驗證填補效果
        remaining_black_count = np.sum(filled_aligned_post == 0)
        filled_pixels = original_black_count - remaining_black_count
        
        # 計算對位後的指標（使用填補後的影像，不需要掩碼）
        aligned_metrics = compute_metrics_excluding_black_regions(pre_img, filled_aligned_post)
        if not aligned_metrics:
            return None
        
        # 計算改善程度
        mse_improvement = unaligned_metrics['MSE'] - aligned_metrics['MSE']
        psnr_improvement = aligned_metrics['PSNR'] - unaligned_metrics['PSNR']
        ssim_improvement = aligned_metrics['SSIM'] - unaligned_metrics['SSIM']
        ncc_improvement = aligned_metrics['NCC'] - unaligned_metrics['NCC']
        
        # 計算改善指標數量
        improvements = [mse_improvement > 0, psnr_improvement > 0, ssim_improvement > 0, ncc_improvement > 0]
        improvement_count = sum(improvements)
        
        # 評估對位效果
        if improvement_count >= 3:
            alignment_quality = "良好"
        elif improvement_count >= 2:
            alignment_quality = "中等"
        else:
            alignment_quality = "不佳"
        
        # 返回完整結果
        return {
            'PatientID': patient_id,
            'Position': position,
            'PreDate': clinic_0,
            'PostDate': clinic_3,
            'Shift_X': shift_x,
            'Shift_Y': shift_y,
            'Total_Shift': total_shift,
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
        print(f"處理錯誤: {str(e)}")
        return None

def create_improvement_analysis_sheet(df, writer):
    """創建改善分析工作表"""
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
        ]
    }
    improvement_df = pd.DataFrame(improvement_stats)
    improvement_df.to_excel(writer, sheet_name='改善分析', index=False)

def create_shift_analysis_sheet(df, writer):
    """創建位移分析工作表"""
    shift_ranges = [
        ("0-5 pixels", sum((df['Total_Shift'] >= 0) & (df['Total_Shift'] < 5))),
        ("5-10 pixels", sum((df['Total_Shift'] >= 5) & (df['Total_Shift'] < 10))),
        ("10-20 pixels", sum((df['Total_Shift'] >= 10) & (df['Total_Shift'] < 20))),
        ("20-30 pixels", sum((df['Total_Shift'] >= 20) & (df['Total_Shift'] < 30))),
        ("30+ pixels", sum(df['Total_Shift'] >= 30))
    ]
    shift_analysis = {
        '位移範圍': [r[0] for r in shift_ranges],
        '病患數': [r[1] for r in shift_ranges],
        '比例 (%)': [f"{r[1]/len(df)*100:.1f}" for r in shift_ranges]
    }
    shift_df = pd.DataFrame(shift_analysis)
    shift_df.to_excel(writer, sheet_name='位移分析', index=False)

def create_quality_analysis_sheet(df, writer):
    """創建對位品質分析工作表"""
    quality_counts = df['Alignment_Quality'].value_counts()
    quality_analysis = {
        '對位品質': quality_counts.index.tolist(),
        '病患數': quality_counts.values.tolist(),
        '比例 (%)': [f"{count/len(df)*100:.1f}" for count in quality_counts.values]
    }
    quality_df = pd.DataFrame(quality_analysis)
    quality_df.to_excel(writer, sheet_name='對位品質分析', index=False)

def create_filling_analysis_sheet(df, writer):
    """創建填補效果分析工作表"""
    filling_ranges = [
        ("0-1%", sum((df['Filling_Ratio'] >= 0) & (df['Filling_Ratio'] < 1))),
        ("1-5%", sum((df['Filling_Ratio'] >= 1) & (df['Filling_Ratio'] < 5))),
        ("5-10%", sum((df['Filling_Ratio'] >= 5) & (df['Filling_Ratio'] < 10))),
        ("10-20%", sum((df['Filling_Ratio'] >= 10) & (df['Filling_Ratio'] < 20))),
        ("20%+", sum(df['Filling_Ratio'] >= 20))
    ]
    filling_analysis = {
        '填補比例範圍': [r[0] for r in filling_ranges],
        '病患數': [r[1] for r in filling_ranges],
        '比例 (%)': [f"{r[1]/len(df)*100:.1f}" for r in filling_ranges]
    }
    filling_df = pd.DataFrame(filling_analysis)
    filling_df.to_excel(writer, sheet_name='填補效果分析', index=False)

def create_summary_sheet_with_filling(df, writer, successful_count, failed_count, total_count):
    """創建包含填補統計的統計摘要工作表"""
    summary_data = {
        '項目': [
            '總病患數', '成功處理數', '失敗數', '成功率 (%)', '',
            '平均位移距離 (pixels)', '位移距離標準差 (pixels)', '最大位移距離 (pixels)', '最小位移距離 (pixels)', '',
            '平均填補像素數', '填補比例平均 (%)', '最大填補比例 (%)', '最小填補比例 (%)', '',
            '未對位平均MSE', '對位後平均MSE', 'MSE平均改善', '',
            '未對位平均PSNR (dB)', '對位後平均PSNR (dB)', 'PSNR平均改善 (dB)', '',
            '未對位平均SSIM', '對位後平均SSIM', 'SSIM平均改善', '',
            '未對位平均NCC', '對位後平均NCC', 'NCC平均改善',
        ],
        '數值': [
            total_count, successful_count, failed_count, f"{successful_count/total_count*100:.1f}", '',
            f"{df['Total_Shift'].mean():.2f}", f"{df['Total_Shift'].std():.2f}", f"{df['Total_Shift'].max():.2f}", f"{df['Total_Shift'].min():.2f}", '',
            f"{df['Filled_Pixels'].mean():.0f}", f"{df['Filling_Ratio'].mean():.2f}", f"{df['Filling_Ratio'].max():.2f}", f"{df['Filling_Ratio'].min():.2f}", '',
            f"{df['Unaligned_MSE'].mean():.2f}", f"{df['Aligned_MSE'].mean():.2f}", f"{df['MSE_Improvement'].mean():.2f}", '',
            f"{df['Unaligned_PSNR'].mean():.2f}", f"{df['Aligned_PSNR'].mean():.2f}", f"{df['PSNR_Improvement'].mean():.2f}", '',
            f"{df['Unaligned_SSIM'].mean():.4f}", f"{df['Aligned_SSIM'].mean():.4f}", f"{df['SSIM_Improvement'].mean():.4f}", '',
            f"{df['Unaligned_NCC'].mean():.4f}", f"{df['Aligned_NCC'].mean():.4f}", f"{df['NCC_Improvement'].mean():.4f}",
        ]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='統計摘要', index=False)

def create_comprehensive_excel_report_with_filling(df, output_excel_path, successful_count, failed_count, total_count):
    """創建包含填補統計分析的綜合Excel報告"""
    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='原始資料', index=False)
        create_summary_sheet_with_filling(df, writer, successful_count, failed_count, total_count)
        create_improvement_analysis_sheet(df, writer)
        create_shift_analysis_sheet(df, writer)
        create_quality_analysis_sheet(df, writer)
        create_filling_analysis_sheet(df, writer)
    print(f"✅ Excel報告已儲存至: {output_excel_path}")

def batch_template_matching_with_filling_to_excel(csv_path, img_path, output_excel_path="template_matching_filled_results.xlsx"):
    """批次處理所有病患的模板匹配對位比較（使用填補方法），並將結果輸出至Excel"""
    print(f"開始批次處理模板匹配對位比較（填補黑色區域方法）...")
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
    
    print(f"\n開始處理病患...")
    print("=" * 80)
    
    for i in range(len(patient_list)):
        patient_id = patient_list[i]
        position = position_list[i]
        clinic_0 = clinic_0_list[i]
        clinic_3 = clinic_3_list[i]
        
        print(f"[{i+1:3d}/{len(patient_list)}] 處理病患: {patient_id}_{position}", end=" ... ")
        
        # 建構影像路徑
        pre_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
        post_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        
        # 檢查檔案是否存在
        if not os.path.exists(pre_SCP_path):
            print(f"❌ 找不到治療前影像")
            failed_count += 1
            continue
            
        if not os.path.exists(post_SCP_path):
            print(f"❌ 找不到治療後影像")
            failed_count += 1
            continue
        
        try:
            # 執行模板匹配對位比較（使用填補方法）
            result = process_single_patient_template_matching_with_filling(
                pre_SCP_path, post_SCP_path, patient_id, position, clinic_0, clinic_3
            )
            
            if result:
                results.append(result)
                successful_count += 1
                print(f"✅ 成功 (填補{result['Filled_Pixels']}像素)")
            else:
                print(f"❌ 處理失敗")
                failed_count += 1
                
        except Exception as e:
            print(f"❌ 錯誤: {str(e)}")
            failed_count += 1
    
    print("=" * 80)
    print(f"處理完成! 成功: {successful_count}, 失敗: {failed_count}")
    
    if not results:
        print("沒有成功處理任何病患，無法生成Excel檔案")
        return None
    
    # 轉換為DataFrame
    df = pd.DataFrame(results)
    
    # 計算統計資訊並創建完整的Excel檔案
    create_comprehensive_excel_report_with_filling(df, output_excel_path, successful_count, failed_count, len(patient_list))
    
    return df

def run_improved_template_matching_analysis():
    """執行改進版模板匹配分析的主要函式"""
    # === 請修改以下路徑設定 ===
    data_date = '20250622'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_" + data_date
    img_path = PATH + FILE + "/"
    csv_path = f"../../Data/{data_date}_keep_list.xlsx"
    
    # 輸出檔案路徑
    output_excel_path = f"../../Data/PCV_{data_date}/template_matching_filled_analysis_results.xlsx"
    
    print("=== 改進版模板匹配對位批次分析（填補黑色區域）===")
    print(f"資料日期: {data_date}")
    print(f"疾病類型: {disease}")
    print(f"影像路徑: {img_path}")
    print(f"病患資料: {csv_path}")
    print(f"輸出檔案: {output_excel_path}")
    print("=" * 60)
    
    # 確保輸出目錄存在
    os.makedirs(os.path.dirname(output_excel_path), exist_ok=True)
    
    # 執行批次分析
    results_df = batch_template_matching_with_filling_to_excel(csv_path, img_path, output_excel_path)
    
    if results_df is not None:
        print(f"\n✅ 分析完成！")
        print(f"📊 處理了 {len(results_df)} 位病患")
        print(f"📁 結果已儲存至: {output_excel_path}")
        
        # 顯示簡要統計
        print(f"\n📈 快速統計:")
        print(f"   平均位移距離: {results_df['Total_Shift'].mean():.2f} pixels")
        print(f"   平均填補比例: {results_df['Filling_Ratio'].mean():.2f}%")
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

# 執行分析
if __name__ == "__main__":
    results = run_improved_template_matching_analysis()