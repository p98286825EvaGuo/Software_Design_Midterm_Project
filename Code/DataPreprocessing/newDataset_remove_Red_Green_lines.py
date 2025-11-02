import pandas as pd
import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

def remove_lines_and_symbols_batch(image_path, output_path=None, show_progress=False):
    """
    批次處理版本的線條移除函數
    """
    try:
        # 讀取影像
        image = cv2.imread(image_path)
        if image is None:
            if show_progress:
                print(f"Unable to read image: {image_path}")
            return False
        
        # 轉換為RGB格式
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 轉換為HSV色彩空間，更容易檢測特定顏色
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        
        # 紅色範圍（HSV）
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        
        red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = red_mask1 + red_mask2
        
        # 綠色範圍（HSV）
        lower_green = np.array([40, 50, 50])
        upper_green = np.array([80, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # 合併紅綠遮罩
        color_mask = red_mask + green_mask
        # 直接向外擴展3像素，不使用膨脹
        # 找到所有非零像素的位置
        nonzero_coords = np.nonzero(color_mask)
        if len(nonzero_coords[0]) > 0:
            # 創建新的遮罩
            expanded_mask = np.zeros_like(color_mask)
            
            # 對每個檢測到的像素，在其周圍1像素範圍內設為255
            for y, x in zip(nonzero_coords[0], nonzero_coords[1]):
                y_min = max(0, y-1)
                y_max = min(color_mask.shape[0], y+2)  # +2因為range不包含結束值
                x_min = max(0, x-1)
                x_max = min(color_mask.shape[1], x+2)
                
                expanded_mask[y_min:y_max, x_min:x_max] = 255
            
            color_mask = expanded_mask

        # 檢測亮線（可能是白色或很亮的線）
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        bright_mask = (gray > 200).astype(np.uint8) * 255
        
        # 使用形態學操作檢測線條
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        horizontal_lines = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel_h)
        
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        vertical_lines = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel_v)
        
        # 合併所有檢測到的線條
        lines_mask = horizontal_lines + vertical_lines
        
        # 最終遮罩
        final_mask = color_mask + lines_mask
        final_mask = np.clip(final_mask, 0, 255).astype(np.uint8)
        
        # 使用inpainting填補
        result = cv2.inpaint(image_rgb, final_mask, 5, cv2.INPAINT_TELEA)
        
        # 保存結果
        if output_path:
            # 確保輸出目錄存在
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, result_bgr)
        
        return True
        
    except Exception as e:
        if show_progress:
            print(f"Error processing {image_path}: {e}")
        return False

def process_octa_dataset_batch(excel_path, data_folder, output_folder, show_sample_results=True):
    """
    批次處理OCTA資料集
    
    Args:
        excel_path: Excel檔案路徑
        data_folder: 資料資料夾路徑
        output_folder: 輸出資料夾路徑
        show_sample_results: 是否顯示部分處理結果
    """
    print("Starting batch processing of OCTA images...")
    
    # 檢查檔案和資料夾是否存在
    if not os.path.exists(excel_path):
        print(f"Excel檔案不存在: {excel_path}")
        return
    
    if not os.path.exists(data_folder):
        print(f"資料夾不存在: {data_folder}")
        return
    
    # 讀取Excel檔案
    try:
        df = pd.read_excel(excel_path, engine='openpyxl', dtype=str)
        print(f"讀取Excel檔案成功，共 {len(df)} 筆資料")
        print(f"欄位: {list(df.columns)}")
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return
    
    # 創建輸出資料夾
    os.makedirs(output_folder, exist_ok=True)
    
    # 統計變數
    processed_count = 0
    failed_count = 0
    total_count = 0
    sample_results = []
    
    # 計算總檔案數量
    for index, row in df.iterrows():
        record_number = str(row['RecordNumber'])
        position = str(row['position'])
        clinic_0 = str(row['clinic_0'])
        clinic_3 = str(row['clinic_3'])
        
        for date in [clinic_0, clinic_3]:
            for img_num in ['1', '4']:
                input_path = os.path.join(data_folder, record_number, date, position, f"{img_num}.png")
                if os.path.exists(input_path):
                    total_count += 1
    
    print(f"Expected to process {total_count} images")
    
    # 使用進度條處理影像
    with tqdm(total=total_count, desc="Processing images", unit="images") as pbar:
        for index, row in df.iterrows():
            record_number = str(row['RecordNumber'])
            position = str(row['position'])
            clinic_0 = str(row['clinic_0'])
            clinic_3 = str(row['clinic_3'])
            
            # 處理兩個時間點的影像
            for date, clinic_type in [(clinic_0, 'clinic_0'), (clinic_3, 'clinic_3')]:
                # 處理1.png和4.png
                for img_num in ['1', '4']:
                    # 構建輸入路徑
                    input_path = os.path.join(data_folder, record_number, date, position, f"{img_num}.png")
                    
                    if os.path.exists(input_path):
                        # 構建輸出路徑
                        output_subdir = os.path.join(output_folder, record_number, date, position)
                        output_path = os.path.join(output_subdir, f"{img_num}.png")
                        
                        # 處理影像
                        success = remove_lines_and_symbols_batch(input_path, output_path)
                        
                        if success:
                            processed_count += 1
                            # 記錄前幾個處理結果作為樣本
                            if len(sample_results) < 3:
                                sample_results.append((input_path, output_path))
                        else:
                            failed_count += 1
                        
                        pbar.update(1)
                        pbar.set_postfix({
                            'Success': processed_count,
                            'Failed': failed_count
                        })
    
    # 顯示處理結果統計
    print(f"\nProcessing completed!")
    print(f"Successfully processed: {processed_count} images")
    print(f"Failed to process: {failed_count} images")
    print(f"Success rate: {processed_count/total_count*100:.1f}%")
    
    # 顯示樣本結果
    if show_sample_results and sample_results:
        print(f"\nShowing first {len(sample_results)} processing results:")
        
        fig, axes = plt.subplots(len(sample_results), 2, figsize=(12, 4*len(sample_results)))
        if len(sample_results) == 1:
            axes = axes.reshape(1, -1)
        
        for i, (input_path, output_path) in enumerate(sample_results):
            # 讀取原始影像
            original = cv2.imread(input_path)
            original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            
            # 讀取處理後影像
            processed = cv2.imread(output_path)
            processed_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            
            axes[i, 0].imshow(original_rgb)
            axes[i, 0].set_title(f'Original Image {i+1}')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(processed_rgb)
            axes[i, 1].set_title(f'Processed Image {i+1}')
            axes[i, 1].axis('off')
        
        plt.tight_layout()
        plt.show()

def create_quality_report(excel_path, data_folder, output_folder, sample_size=10):
    """
    創建處理品質報告
    """
    print(f"Creating quality report (sample size: {sample_size})...")
    
    # 讀取Excel檔案
    df = pd.read_excel(excel_path, engine='openpyxl', dtype=str)
    
    # 隨機選擇樣本
    import random
    all_files = []
    
    for index, row in df.iterrows():
        record_number = str(row['RecordNumber'])
        position = str(row['position'])
        clinic_0 = str(row['clinic_0'])
        clinic_3 = str(row['clinic_3'])
        
        for date in [clinic_0, clinic_3]:
            for img_num in ['1', '4']:
                input_path = os.path.join(data_folder, record_number, date, position, f"{img_num}.png")
                output_path = os.path.join(output_folder, record_number, date, position, f"{img_num}.png")
                if os.path.exists(input_path) and os.path.exists(output_path):
                    all_files.append((input_path, output_path))
    
    # 隨機選擇樣本
    if len(all_files) > sample_size:
        samples = random.sample(all_files, sample_size)
    else:
        samples = all_files
    
    # 創建品質報告圖
    cols = 4
    rows = (len(samples) + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 5*rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, (input_path, output_path) in enumerate(samples):
        row = i // cols
        col = i % cols
        
        if rows > 1:
            ax = axes[row, col]
        else:
            ax = axes[col]
        
        # 讀取並合併影像
        original = cv2.imread(input_path)
        processed = cv2.imread(output_path)
        
        if original is not None and processed is not None:
            original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            processed_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            
            # 創建左右對比圖
            combined = np.hstack([original_rgb, processed_rgb])
            ax.imshow(combined)
            ax.set_title(f'Sample {i+1}\nLeft: Original, Right: Processed', fontsize=10)
        else:
            ax.text(0.5, 0.5, f'Cannot Read\nSample {i+1}', ha='center', va='center')
        
        ax.axis('off')
    
    # 隱藏多餘的子圖
    for i in range(len(samples), rows * cols):
        row = i // cols
        col = i % cols
        if rows > 1:
            axes[row, col].axis('off')
        else:
            axes[col].axis('off')
    
    plt.tight_layout()
    plt.suptitle(f'OCTA Image Processing Quality Report ({len(samples)} samples)', fontsize=16, y=1.02)
    plt.show()

# 主程式
if __name__ == "__main__":
    # 設定路徑
    excel_path = "../../Data/20250613_keep_list.xlsx"
    data_folder = "../../Data/0613_crop_OCTA"
    output_folder = "../../Data/0613_crop_OCTA_processed"
    
    print("=" * 60)
    print("OCTA影像批次處理程式")
    print("=" * 60)
    
    # 選擇執行模式
    print("\n請選擇執行模式:")
    print("1. 批次處理所有影像")
    print("2. 創建品質報告（隨機抽樣檢查）")
    print("3. 兩者都執行")
    
    choice = input("請輸入選擇 (1/2/3): ").strip()
    
    if choice in ['1', '3']:
        print("\n開始批次處理...")
        start_time = time.time()
        process_octa_dataset_batch(excel_path, data_folder, output_folder)
        end_time = time.time()
        print(f"批次處理耗時: {end_time - start_time:.2f} 秒")
    
    if choice in ['2', '3']:
        print("\n創建品質報告...")
        create_quality_report(excel_path, data_folder, output_folder, sample_size=12)
    
    print("\n程式執行完成！")