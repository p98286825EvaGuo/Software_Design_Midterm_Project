import os
import shutil
import pandas as pd
from pathlib import Path

def move_clinic_0_images(excel_path, source_dir, target_dir):
    """
    將臨床前（clinic_0）的影像從來源資料夾移動到目標資料夾
    
    參數:
    excel_path (str): success_paired_images.xlsx的路徑
    source_dir (str): 來源影像資料夾路徑
    target_dir (str): 目標影像資料夾路徑
    """
    
    # 確保目標資料夾存在
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    
    # 讀取 Excel 檔案
    df = pd.read_excel(excel_path, engine='openpyxl', dtype=str)
    
    # 計數器
    moved_count = 0
    errors = []
    
    # 遍歷每一行資料
    for index, row in df.iterrows():
        file_pattern = None
        try:
            # 確保必要的欄位存在且不為空
            if 'RecordNumber' not in row or 'position' not in row or 'clinic_0' not in row:
                raise KeyError(f"找不到必要的欄位 'RecordNumber' 或 'position' 或 'clinic_0' 在第 {index + 1} 行")
            
            if pd.isna(row['RecordNumber']) or pd.isna(row['position']):
                raise ValueError(f"第 {index + 1} 行中有空值")
            
            # 構建檔案名稱
            file_pattern = f"{row['RecordNumber']}_{row['position']}_{row['clinic_0']}"
            
            # 在來源資料夾中尋找符合模式的檔案
            source_files = []
            for file in os.listdir(source_dir):
                if file.startswith(file_pattern):
                    source_files.append(file)
            
            # 如果沒有找到符合的檔案，記錄錯誤
            if not source_files:
                errors.append(f"找不到符合模式的檔案: {file_pattern}")
                continue
            
            # 移動找到的檔案
            for file in source_files:
                source_path = os.path.join(source_dir, file)
                target_path = os.path.join(target_dir, file)
                
                # 檢查來源檔案是否存在
                if not os.path.exists(source_path):
                    errors.append(f"來源檔案不存在: {source_path}")
                    continue
                
                # 檢查目標路徑是否已有同名檔案
                if os.path.exists(target_path):
                    print(f"警告: 目標檔案已存在，將被覆蓋: {file}")
                
                # 執行移動
                shutil.move(source_path, target_path)
                moved_count += 1
                # print(f"已移動: {file}")
                
        except Exception as e:
            error_msg = f"處理時發生錯誤: {str(e)}"
            if file_pattern:
                error_msg = f"處理 {file_pattern} 時發生錯誤: {str(e)}"
            errors.append(error_msg)
    
    # 輸出結果報告
    print("\n=== 移動完成報告 ===")
    print(f"成功移動的檔案數: {moved_count}")
    
    if errors:
        print("\n發生的錯誤:")
        for error in errors:
            print(error)

import os

import os

def move_leaf_folders_only(excel_path, exp_date):
    base_source_dir = f"../../Data/PCV_{exp_date}/have_label_dataset"
    base_target_dir = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC"
    
    try:
        if not os.path.exists(base_source_dir):
            print(f"錯誤：找不到來源資料夾 {base_source_dir}")
            return
        
        leaf_folders = []
        
        # 找出所有葉子節點（沒有子資料夾的資料夾）
        for root, dirs, files in os.walk(base_source_dir):
            if not dirs:  # 沒有子資料夾
                leaf_folders.append(root)
        
        print(f"找到 {len(leaf_folders)} 個葉子資料夾:")
        for folder in leaf_folders:
            rel_path = os.path.relpath(folder, base_source_dir)
            print(f"  - {rel_path}")
        
        # 處理每個葉子資料夾
        for source_dir in leaf_folders:
            rel_path = os.path.relpath(source_dir, base_source_dir)
            target_dir = os.path.join(base_target_dir, rel_path)
            
            print(f"正在處理葉子資料夾: {rel_path}")
            move_clinic_0_images(excel_path, source_dir, target_dir)
        
        print("所有葉子資料夾處理完成")
        
    except Exception as e:
        print(f"執行過程中發生錯誤: {e}")



# 使用範例
if __name__ == "__main__":
    # 設定路徑
    data_date = "20250520"
    exp_date = '20250520'
    # # excel_path = "../../Data/paired_images_list.xlsx"
    excel_path = f"../../Data/{data_date}_keep_list.xlsx"
    # # source_dir = "../../Data/PCV_20241115/PCV_20241115_bil31010_clah0712_CC/images"
    # # target_dir = "../../Data/PCV_20241115/PCV_20241115_bil31010_clah0712_preCC/images"
    # img_source_dir = f"../../Data/PCV_{exp_date}/have_label_dataset/images"
    # img_target_dir = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/images"
    # mask_source_dir = f"../../Data/PCV_{exp_date}/have_label_dataset/masks"
    # mask_target_dir = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/masks"
    # and_source_dir = f"../../Data/PCV_{exp_date}/have_label_dataset/and_images"
    # and_target_dir = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/and_images"
    
    # # 執行移動
    # move_clinic_0_images(excel_path, img_source_dir, img_target_dir)
    # move_clinic_0_images(excel_path, mask_source_dir, mask_target_dir)
    # move_clinic_0_images(excel_path, and_source_dir, and_target_dir)

    # 使用方式
    move_all_subfolders(excel_path, exp_date)