import cv2
import json
import os
import pandas as pd
from pathlib import Path
import argparse

class OCTABatchProcessor:
    def __init__(self, coordinates_file, data_excel_file, input_dir, output_dir):
        """
        OCTA影像批次裁切處理器
        
        Args:
            coordinates_file: 座標JSON檔案路徑
            data_excel_file: 病患資料Excel檔案路徑 (0612_OCTA.xlsx)
            input_dir: 輸入影像目錄 (../../Data/0612_OCTA)
            output_dir: 輸出影像目錄 (../../Data/0612_OCTA_crop)
        """
        self.coordinates_file = coordinates_file
        self.data_excel_file = data_excel_file
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
        # 載入座標
        self.load_coordinates()
        
        # 載入病患資料
        self.load_patient_data()
        
        # 建立輸出目錄
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_coordinates(self):
        """載入座標資訊"""
        try:
            with open(self.coordinates_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.regions = data.get("regions", [])
                
            if len(self.regions) != 2:
                raise ValueError("座標檔案必須包含exactly 2個區域")
                
            print(f"載入座標成功: {len(self.regions)} 個區域")
            for i, (x1, y1, x2, y2) in enumerate(self.regions):
                print(f"  區域 {i+1}: ({x1}, {y1}, {x2}, {y2}) 大小: {x2-x1}x{y2-y1}")
                
        except Exception as e:
            raise Exception(f"載入座標檔案失敗: {str(e)}")
            
    def load_patient_data(self):
        """載入病患資料"""
        try:
            self.df = pd.read_excel(self.data_excel_file, engine='openpyxl', dtype=str)
            print(f"載入病患資料成功: {len(self.df)} 筆記錄")
            print(f"欄位: {list(self.df.columns)}")
            
        except Exception as e:
            raise Exception(f"載入病患資料失敗: {str(e)}")
            
    def crop_and_resize(self, image, region_coords):
        """
        裁切並縮放影像
        
        Args:
            image: 輸入影像 (1248x807)
            region_coords: 區域座標 (x1, y1, x2, y2)
            
        Returns:
            縮放至314x314的裁切影像
        """
        x1, y1, x2, y2 = region_coords
        
        # 檢查座標是否在影像範圍內
        h, w = image.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(x1, min(x2, w))
        y2 = max(y1, min(y2, h))
        
        # 裁切
        crop = image[y1:y2, x1:x2]
        
        # 縮放至314x314
        resized = cv2.resize(crop, (314, 314))
        
        return resized
        
    def process_single_image(self, image_path):
        """
        處理單張影像
        
        Args:
            image_path: 影像檔案路徑 (例如: ../../Data/0612_OCTA/05655586/20210929/L_0.png)
            
        Returns:
            成功處理的區域數量
        """
        try:
            # 讀取影像 - 支援中文路徑
            try:
                # 方法1: 使用numpy讀取二進制數據 (支援中文路徑)
                import numpy as np
                with open(str(image_path), 'rb') as f:
                    image_data = f.read()
                image_array = np.frombuffer(image_data, np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                
                if image is None:
                    print(f"無法解碼影像: {image_path}")
                    return 0
                    
            except Exception as e:
                print(f"讀取影像失敗: {image_path}, 錯誤: {str(e)}")
                return 0
                
            # 檢查影像尺寸
            h, w = image.shape[:2]
            print(f"處理影像: {image_path.name} (尺寸: {w}x{h})")
            
            # 解析路徑結構: ../../Data/0612_OCTA/病歷號碼/治療日期/眼別_0.png
            parts = image_path.parts
            patient_id = parts[-3]  # 病歷號碼
            treatment_date = parts[-2]  # 治療日期
            filename = image_path.stem  # L_0 或 R_0
            eye_position = filename.split('_')[0]  # L 或 R
            
            print(f"  病患ID: {patient_id}, 日期: {treatment_date}, 眼別: {eye_position}")
            
            # 建立輸出目錄結構
            patient_output_dir = self.output_dir / patient_id / treatment_date / eye_position
            patient_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 處理兩個區域
            processed_count = 0
            region_filenames = ["1.png", "4.png"]  # 第一個區域->1.png, 第二個區域->4.png
            
            for region_idx, region_coords in enumerate(self.regions):
                try:
                    # 裁切並縮放
                    cropped = self.crop_and_resize(image, region_coords)
                    
                    # 建立輸出檔案路徑
                    output_filename = region_filenames[region_idx]
                    output_path = patient_output_dir / output_filename
                    
                    # 保存影像 - 支援中文路徑
                    try:
                        # 使用cv2.imencode來支援中文路徑
                        success, encoded_img = cv2.imencode('.png', cropped)
                        if success:
                            with open(str(output_path), 'wb') as f:
                                f.write(encoded_img.tobytes())
                            print(f"    區域 {region_idx+1} -> {output_path}")
                            processed_count += 1
                        else:
                            print(f"    編碼失敗: {output_path}")
                    except Exception as save_error:
                        print(f"    保存失敗: {output_path}, 錯誤: {str(save_error)}")
                    
                except Exception as e:
                    print(f"    處理區域 {region_idx+1} 時發生錯誤: {str(e)}")
                    
            return processed_count
            
        except Exception as e:
            print(f"處理影像 {image_path} 時發生錯誤: {str(e)}")
            return 0
            
    def scan_and_process_all_images(self):
        """掃描並批次處理所有影像"""
        print("開始掃描和批次處理...")
        print(f"輸入目錄: {self.input_dir}")
        print(f"輸出目錄: {self.output_dir}")
        
        # 掃描所有影像檔案
        # 模式: ../../Data/0612_OCTA/*/*/[LR]_0.png
        image_files = []
        
        # 遍歷病患目錄
        for patient_dir in self.input_dir.iterdir():
            if not patient_dir.is_dir():
                continue
                
            # 遍歷治療日期目錄
            for date_dir in patient_dir.iterdir():
                if not date_dir.is_dir():
                    continue
                    
                # 尋找 L_0.png 和 R_0.png
                for eye_file in ['L_0.png', 'R_0.png']:
                    image_path = date_dir / eye_file
                    if image_path.exists():
                        image_files.append(image_path)
                        
        if not image_files:
            print(f"在 {self.input_dir} 中找不到符合格式的影像檔案")
            print("預期格式: 病歷號碼/治療日期/[L|R]_0.png")
            return
            
        print(f"找到 {len(image_files)} 個影像檔案")
        
        # 統計變數
        total_processed = 0
        successful_images = 0
        failed_images = []
        
        # 處理每個影像檔案
        for i, image_file in enumerate(image_files, 1):
            print(f"\n處理 ({i}/{len(image_files)}): {image_file.relative_to(self.input_dir)}")
            
            processed_regions = self.process_single_image(image_file)
            if processed_regions > 0:
                successful_images += 1
                total_processed += processed_regions
            else:
                failed_images.append(str(image_file.relative_to(self.input_dir)))
                
        # 顯示統計結果
        print("\n" + "="*60)
        print("批次處理完成!")
        print(f"總影像數: {len(image_files)}")
        print(f"成功處理: {successful_images}")
        print(f"失敗數量: {len(failed_images)}")
        print(f"總裁切區域數: {total_processed}")
        print(f"輸出目錄: {self.output_dir}")
        
        if failed_images:
            print(f"\n失敗的影像:")
            for failed in failed_images[:10]:  # 只顯示前10個
                print(f"  {failed}")
            if len(failed_images) > 10:
                print(f"  ... 還有 {len(failed_images)-10} 個失敗")
        
        # 顯示輸出目錄結構範例
        print(f"\n輸出目錄結構範例:")
        sample_dirs = list(self.output_dir.rglob("*/*/L"))[:3]  # 顯示3個範例
        for sample_dir in sample_dirs:
            files = list(sample_dir.glob("*.png"))
            print(f"  {sample_dir.relative_to(self.output_dir)}/")
            for file in files:
                print(f"    {file.name}")
                
    def validate_output_structure(self):
        """驗證輸出目錄結構"""
        print("\n驗證輸出目錄結構...")
        
        total_patients = 0
        total_dates = 0
        total_eyes = 0
        total_images = 0
        missing_regions = []
        
        # 遍歷輸出目錄
        for patient_dir in self.output_dir.iterdir():
            if not patient_dir.is_dir():
                continue
            total_patients += 1
            
            for date_dir in patient_dir.iterdir():
                if not date_dir.is_dir():
                    continue
                total_dates += 1
                
                for eye_dir in date_dir.iterdir():
                    if not eye_dir.is_dir() or eye_dir.name not in ['L', 'R']:
                        continue
                    total_eyes += 1
                    
                    # 檢查是否有 1.png 和 4.png
                    has_1 = (eye_dir / "1.png").exists()
                    has_4 = (eye_dir / "4.png").exists()
                    
                    if has_1:
                        total_images += 1
                    if has_4:
                        total_images += 1
                        
                    if not has_1 or not has_4:
                        missing_info = {
                            'path': str(eye_dir.relative_to(self.output_dir)),
                            'missing_1': not has_1,
                            'missing_4': not has_4
                        }
                        missing_regions.append(missing_info)
                        
        print(f"總病患數: {total_patients}")
        print(f"總治療日期數: {total_dates}")
        print(f"總眼別目錄數: {total_eyes}")
        print(f"總影像數: {total_images}")
        
        if missing_regions:
            print(f"\n缺少區域的目錄 ({len(missing_regions)} 個):")
            for missing in missing_regions[:10]:
                missing_files = []
                if missing['missing_1']:
                    missing_files.append("1.png")
                if missing['missing_4']:
                    missing_files.append("4.png")
                print(f"  {missing['path']} - 缺少: {', '.join(missing_files)}")
            if len(missing_regions) > 10:
                print(f"  ... 還有 {len(missing_regions)-10} 個目錄有缺少的區域")

def main():
    parser = argparse.ArgumentParser(description='OCTA影像批次裁切處理器')
    parser.add_argument('--coordinates', required=True, help='座標JSON檔案路徑')
    parser.add_argument('--data', default='0612_OCTA.xlsx', help='病患資料Excel檔案路徑')
    parser.add_argument('--input', default='../../Data/0612_OCTA', help='輸入影像目錄')
    parser.add_argument('--output', default='0613_crop_OCTA', help='輸出影像目錄')
    
    args = parser.parse_args()
    
    try:
        processor = OCTABatchProcessor(
            coordinates_file=args.coordinates,
            data_excel_file=args.data,
            input_dir=args.input,
            output_dir=args.output
        )
        
        processor.scan_and_process_all_images()
        processor.validate_output_structure()
        
    except Exception as e:
        print(f"錯誤: {str(e)}")

if __name__ == "__main__":
    # 如果直接執行，提供簡單的互動式介面
    print("OCTA影像批次裁切處理器")
    print("-" * 40)
    coordinates_file = "crop_position.json"  # 預設座標檔案
    data_file = "../../Data/20250613_AMD_OCTA_keep.xlsx"
    input_dir = "../../Data/20250613_download_OCTA/0613_OCTA(AMD)"
    output_dir = "../../Data/0613_OCTA(AMD)_crop"

    try:
        processor = OCTABatchProcessor(
            coordinates_file=coordinates_file,
            data_excel_file=data_file,
            input_dir=input_dir,
            output_dir=output_dir
        )
        
        processor.scan_and_process_all_images()
        processor.validate_output_structure()
        
    except Exception as e:
        print(f"錯誤: {str(e)}")
        input("按Enter鍵退出...")