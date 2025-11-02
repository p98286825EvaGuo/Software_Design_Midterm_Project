import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os
from pathlib import Path

def load_patient_data(excel_path):
    """讀取病患資料Excel檔案"""
    try:
        df = pd.read_excel(excel_path, engine='openpyxl', dtype=str)
        print(f"成功讀取 {len(df)} 筆病患資料")
        return df
    except Exception as e:
        print(f"讀取Excel檔案時發生錯誤: {e}")
        return None

def load_image(image_path):
    """讀取影像檔案"""
    try:
        if os.path.exists(image_path):
            img = cv2.imread(image_path)
            if img is not None:
                # 轉換BGR到RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return img
            else:
                return None
        else:
            return None
    except Exception as e:
        return None

def process_all_patients_auto(excel_path, data_root="../../Data/0613_crop_OCTA"):
    """自動處理所有病患的影像並儲存，不需確認步驟"""
    # 讀取病患資料
    df = load_patient_data(excel_path)
    if df is None:
        return
    
    print(f"\n開始自動處理 {len(df)} 位病患的影像...")
    
    # 建立輸出資料夾
    output_dir = Path("0613_AMD_combined_image")
    output_dir.mkdir(exist_ok=True)
    print(f"輸出資料夾: {output_dir.absolute()}")
    
    successful_saves = 0
    failed_saves = 0
    
    # 關閉互動模式以提高處理速度
    plt.ioff()
    
    # 逐一處理每位病患
    for idx, row in df.iterrows():
        try:
            record_number = row['RecordNumber']
            position = row['position']
            clinic_0 = row['clinic_0']
            clinic_3 = row['clinic_3']
            
            print(f"處理第 {idx+1}/{len(df)} 位病患: {record_number}", end=" ... ")
            
            # 建構影像路徑
            base_path_pre = Path(data_root) / str(record_number) / str(clinic_0) / position
            base_path_post = Path(data_root) / str(record_number) / str(clinic_3) / position
            print(f"路徑: {base_path_pre}, {base_path_post}")
            # 定義影像路徑
            image_paths = {
                'pre_SCP': base_path_pre / "1.png",
                'pre_CC': base_path_pre / "4.png",
                'post_SCP': base_path_post / "1.png",
                'post_CC': base_path_post / "4.png"
            }
            
            # 讀取影像
            images = {}
            missing_images = []
            for key, path in image_paths.items():
                img = load_image(str(path))
                images[key] = img
                if img is None:
                    missing_images.append(key)
            
            # 如果有影像缺失，跳過這位病患
            if missing_images:
                print(f"跳過 (缺失: {', '.join(missing_images)})")
                failed_saves += 1
                continue
            
            # 建立子圖
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(f'{record_number}', fontsize=16, fontweight='bold')
            
            # 調整子圖間距
            plt.subplots_adjust(hspace=0.3, wspace=0.3)
            
            # 定義子圖標題和位置
            subplot_info = [
                ('pre_SCP', 0, 0),
                ('pre_CC', 0, 1),
                ('post_SCP', 1, 0),
                ('post_CC', 1, 1)
            ]
            
            # 顯示影像
            for title, row_idx, col_idx in subplot_info:
                ax = axes[row_idx, col_idx]
                ax.imshow(images[title])
                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.axis('off')  # 隱藏座標軸
            
            plt.tight_layout()
            
            # 建立檔名並儲存
            filename = f"{record_number}_{position}_{clinic_0}_{clinic_3}.png"
            output_path = output_dir / filename
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()  # 關閉圖形以釋放記憶體
            
            print("完成")
            successful_saves += 1
            
        except Exception as e:
            print(f"錯誤: {e}")
            failed_saves += 1
            continue
    
    # 重新開啟互動模式
    plt.ion()
    
    print(f"\n=" * 50)
    print(f"批次處理完成!")
    print(f"成功儲存: {successful_saves} 張影像")
    print(f"處理失敗: {failed_saves} 張影像")
    print(f"成功率: {successful_saves/(successful_saves+failed_saves)*100:.1f}%")
    print(f"影像儲存位置: {output_dir.absolute()}")

# 主程式
if __name__ == "__main__":
    # excel_file = "../../Data/0613_OCTA.xlsx"
    # data_directory = "../../Data/0613_crop_OCTA"
    excel_file = "../../Data/20250613_keep_list.xlsx"
    data_directory = "../../Data/0613_crop_OCTA_processed"
    
    print("OCTA影像自動處理程式")
    print("=" * 50)
    
    # 檢查檔案是否存在
    if not os.path.exists(excel_file):
        print(f"錯誤: Excel檔案 '{excel_file}' 不存在")
        print("請確認檔案路徑是否正確")
    else:
        # 直接開始處理，不需要選擇
        process_all_patients_auto(excel_file, data_directory)