import os
import cv2
import numpy as np
from PIL import Image
import glob

def resize_images_in_folder(input_folder, target_width=1248, target_height=807):
    """
    遍歷資料夾中的所有影像並調整尺寸
    
    參數:
    input_folder: 輸入資料夾路徑
    target_width: 目標寬度 (預設: 1248)
    target_height: 目標高度 (預設: 807)
    """
    
    # 支援的影像格式
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.tif']
    
    # 統計資訊
    total_processed = 0
    total_failed = 0
    
    print(f"開始處理資料夾: {input_folder}")
    print(f"目標尺寸: {target_width} x {target_height}")
    print("-" * 50)
    
    # 遞迴遍歷所有子資料夾
    for root, dirs, files in os.walk(input_folder):
        print(f"正在處理資料夾: {root}")
        
        # 收集該資料夾中的所有影像檔案
        image_files = []
        for extension in image_extensions:
            pattern = os.path.join(root, extension)
            image_files.extend(glob.glob(pattern))
            # 也搜尋大寫副檔名
            pattern_upper = os.path.join(root, extension.upper())
            image_files.extend(glob.glob(pattern_upper))
        
        if not image_files:
            print(f"  未找到影像檔案")
            continue
            
        print(f"  找到 {len(image_files)} 個影像檔案")
        
        # 處理每個影像檔案
        for image_path in image_files:
            try:
                # 使用PIL讀取影像
                with Image.open(image_path) as img:
                    # 獲取原始尺寸
                    original_width, original_height = img.size
                    
                    # 檢查是否需要調整尺寸
                    if original_width == target_width and original_height == target_height:
                        print(f"    {os.path.basename(image_path)}: 已是目標尺寸，跳過")
                        continue
                    
                    # 調整尺寸 - 使用高品質的重採樣方法
                    resized_img = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
                    
                    # 保存調整後的影像 (覆蓋原檔案)
                    resized_img.save(image_path, quality=95, optimize=True)
                    
                    print(f"    ✓ {os.path.basename(image_path)}: {original_width}x{original_height} → {target_width}x{target_height}")
                    total_processed += 1
                    
            except Exception as e:
                print(f"    ✗ 處理失敗 {os.path.basename(image_path)}: {str(e)}")
                total_failed += 1
    
    print("-" * 50)
    print(f"處理完成!")
    print(f"成功處理: {total_processed} 個檔案")
    print(f"處理失敗: {total_failed} 個檔案")

def resize_images_with_backup(input_folder, backup_folder=None, target_width=1248, target_height=807):
    """
    調整影像尺寸並可選擇性建立備份
    
    參數:
    input_folder: 輸入資料夾路徑
    backup_folder: 備份資料夾路徑 (如果為None則不備份)
    target_width: 目標寬度
    target_height: 目標高度
    """
    
    if backup_folder:
        print(f"將原始檔案備份到: {backup_folder}")
        # 創建備份資料夾
        os.makedirs(backup_folder, exist_ok=True)
    
    # 支援的影像格式
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.tif']
    
    total_processed = 0
    total_failed = 0
    
    print(f"開始處理資料夾: {input_folder}")
    print(f"目標尺寸: {target_width} x {target_height}")
    print("-" * 50)
    
    for root, dirs, files in os.walk(input_folder):
        print(f"正在處理資料夾: {root}")
        
        # 收集影像檔案
        image_files = []
        for extension in image_extensions:
            pattern = os.path.join(root, extension)
            image_files.extend(glob.glob(pattern))
            pattern_upper = os.path.join(root, extension.upper())
            image_files.extend(glob.glob(pattern_upper))
        
        if not image_files:
            continue
            
        print(f"  找到 {len(image_files)} 個影像檔案")
        
        for image_path in image_files:
            try:
                # 備份原始檔案
                if backup_folder:
                    relative_path = os.path.relpath(image_path, input_folder)
                    backup_path = os.path.join(backup_folder, relative_path)
                    backup_dir = os.path.dirname(backup_path)
                    os.makedirs(backup_dir, exist_ok=True)
                    
                    # 複製到備份位置
                    import shutil
                    shutil.copy2(image_path, backup_path)
                
                # 讀取並調整影像尺寸
                with Image.open(image_path) as img:
                    original_width, original_height = img.size
                    
                    if original_width == target_width and original_height == target_height:
                        print(f"    {os.path.basename(image_path)}: 已是目標尺寸")
                        continue
                    
                    resized_img = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
                    resized_img.save(image_path, quality=95, optimize=True)
                    
                    print(f"    ✓ {os.path.basename(image_path)}: {original_width}x{original_height} → {target_width}x{target_height}")
                    total_processed += 1
                    
            except Exception as e:
                print(f"    ✗ 處理失敗 {os.path.basename(image_path)}: {str(e)}")
                total_failed += 1
    
    print("-" * 50)
    print(f"處理完成!")
    print(f"成功處理: {total_processed} 個檔案")
    print(f"處理失敗: {total_failed} 個檔案")

# 主程式
if __name__ == "__main__":
    # 設定資料夾路徑
    input_folder = "../../Data/0612_OCTA"
    
    # 檢查資料夾是否存在
    if not os.path.exists(input_folder):
        print(f"錯誤: 找不到資料夾 {input_folder}")
        exit(1)
    
    # 詢問是否需要備份
    print("是否需要在調整尺寸前備份原始檔案？")
    print("1. 是，建立備份")
    print("2. 否，直接覆蓋原檔案")
    
    choice = input("請選擇 (1/2): ").strip()
    
    if choice == "1":
        backup_folder = "../../Data/0612_OCTA_backup"
        print(f"將備份原始檔案到: {backup_folder}")
        resize_images_with_backup(input_folder, backup_folder)
    else:
        print("將直接覆蓋原檔案")
        resize_images_in_folder(input_folder)
    
    print("\n程式執行完畢!")