#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import glob

def combine_images(excel_path, images_dir, masks_dir, output_dir):
    """
    讀取Excel檔案，根據RecordNumber、position和clinics信息找到對應影像，
    然後將四張影像組合成一張新影像（2x2排列）並保存
    
    Args:
        excel_path: 包含RecordNumber等資訊的Excel檔案路徑
        images_dir: 存放原始影像的資料夾路徑
        masks_dir: 存放mask影像的資料夾路徑
        output_dir: 輸出組合影像的資料夾路徑
    """
    # 確保輸出資料夾存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 讀取Excel資料
    print(f"正在讀取Excel檔案: {excel_path}")
    df = pd.read_excel(excel_path)
    
    # 檢查必要的欄位
    required_columns = ['RecordNumber', 'position', 'clinic_0', 'clinic_3']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Excel檔案缺少以下欄位: {', '.join(missing_columns)}")
    
    # 處理每一筆記錄
    processed_count = 0
    failed_count = 0
    skipped_count = 0
    
    for _, row in df.iterrows():
        record_num = str(row['RecordNumber']).zfill(8)  # 確保有8位數
        position = row['position']
        clinic_0 = str(row['clinic_0'])
        clinic_3 = str(row['clinic_3'])
        
        # 構建檔案名稱模式
        pattern_c0_img = f"{record_num}_{position}_{clinic_0}.*"
        pattern_c3_img = f"{record_num}_{position}_{clinic_3}.*"
        
        # 在路徑中搜尋匹配的檔案
        c0_img_files = glob.glob(os.path.join(images_dir, pattern_c0_img))
        c3_img_files = glob.glob(os.path.join(images_dir, pattern_c3_img))
        c0_mask_files = glob.glob(os.path.join(masks_dir, pattern_c0_img))
        c3_mask_files = glob.glob(os.path.join(masks_dir, pattern_c3_img))
        
        # 檢查是否找到所有四張影像
        if not (c0_img_files and c3_img_files and c0_mask_files and c3_mask_files):
            print(f"警告: 無法找到記錄 {record_num}_{position} 的所有四張影像")
            if not c0_img_files:
                print(f"  找不到影像: {pattern_c0_img} in {images_dir}")
            if not c3_img_files:
                print(f"  找不到影像: {pattern_c3_img} in {images_dir}")
            if not c0_mask_files:
                print(f"  找不到遮罩: {pattern_c0_img} in {masks_dir}")
            if not c3_mask_files:
                print(f"  找不到遮罩: {pattern_c3_img} in {masks_dir}")
            failed_count += 1
            continue
        
        try:
            # 開啟四張影像
            img_c0 = Image.open(c0_img_files[0])
            img_c3 = Image.open(c3_img_files[0])
            mask_c0 = Image.open(c0_mask_files[0])
            mask_c3 = Image.open(c3_mask_files[0])
            
            # 確保所有影像都是相同大小
            width, height = img_c0.size
            
            # 檢查其他影像尺寸
            for img, img_name in [(img_c3, "img_c3"), (mask_c0, "mask_c0"), (mask_c3, "mask_c3")]:
                if img.size != (width, height):
                    print(f"警告: {img_name} 尺寸 {img.size} 與 img_c0 尺寸 {(width, height)} 不符")
                    img = img.resize((width, height))
            
            # 創建一個新的白色背景影像，大小是原來的2倍加上間隔
            margin = 10  # 白色間隔大小
            combined_width = width * 2 + margin
            combined_height = height * 2 + margin
            combined_img = Image.new('RGB', (combined_width, combined_height), color='white')
            
            # 組合四張影像
            combined_img.paste(img_c0, (0, 0))  # 左上
            combined_img.paste(img_c3, (width + margin, 0))  # 右上
            combined_img.paste(mask_c0, (0, height + margin))  # 左下
            combined_img.paste(mask_c3, (width + margin, height + margin))  # 右下
            
            # 儲存組合影像
            output_filename = f"{record_num}_{position}_combined.png"
            output_path = os.path.join(output_dir, output_filename)
            combined_img.save(output_path)
            
            processed_count += 1
            if processed_count % 10 == 0:
                print(f"已處理 {processed_count} 筆記錄")
                
        except Exception as e:
            print(f"處理記錄 {record_num}_{position} 時發生錯誤: {str(e)}")
            failed_count += 1
    
    print(f"\n處理完成！")
    print(f"成功處理: {processed_count} 筆")
    print(f"處理失敗: {failed_count} 筆")
    print(f"已跳過: {skipped_count} 筆")
    
    return processed_count

if __name__ == "__main__":
    # 設定路徑
    excel_path = "common_records_result.xlsx"
    images_dir = "../../Data/PCV_20250309/CC/images"
    masks_dir = "../../Data/PCV_20250309/CC/masks"
    output_dir = "./combined_images"
    
    # 確認Excel檔案是否存在
    if not os.path.exists(excel_path):
        print(f"錯誤: 找不到Excel檔案 {excel_path}")
        exit(1)
    
    # 執行主要功能
    try:
        count = combine_images(excel_path, images_dir, masks_dir, output_dir)
        print(f"已將 {count} 筆記錄的影像組合並儲存到 {output_dir}")
    except Exception as e:
        print(f"程式執行過程中發生錯誤: {str(e)}")