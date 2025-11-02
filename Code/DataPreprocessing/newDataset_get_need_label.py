import pandas as pd
import os
import shutil
from pathlib import Path

def process_octa_images():
    """
    根據Excel資料將需要label的OCTA影像，重新命名並儲存到指定資料夾中，再用matlab進行標註。
    """
    
    # 讀取Excel檔案
    excel_path = "../../Data/20250613_AMD_OCTA_keep.xlsx"
    source_folder = "../../Data/0613_OCTA(AMD)_crop"
    output_folder = "../../Data/0613_AMD_need_label"
    
    try:
        # 讀取Excel資料
        df = pd.read_excel(excel_path, engine='openpyxl', dtype=str)
        print(f"成功讀取Excel檔案，共有 {len(df)} 筆資料")
        
        # 建立輸出資料夾
        os.makedirs(output_folder, exist_ok=True)
        print(f"輸出資料夾已建立: {output_folder}")
        
        # 統計變數
        success_count = 0
        error_count = 0
        error_details = []
        
        # 處理每一筆資料
        for index, row in df.iterrows():
            record_number = str(row['RecordNumber']).zfill(8)  # 確保為8位數字
            position = str(row['position'])
            clinic_0 = str(row['clinic_0'])
            clinic_3 = str(row['clinic_3'])
            
            print(f"\n處理第 {index + 1} 筆資料:")
            print(f"  RecordNumber: {record_number}")
            print(f"  Position: {position}")
            print(f"  Clinic_0 (治療前): {clinic_0}")
            print(f"  Clinic_3 (治療後): {clinic_3}")
            
            # 處理治療前影像
            source_path_0 = os.path.join(source_folder, record_number, clinic_0, position, "4.png")
            target_filename_0 = f"{record_number}_{position}_{clinic_0}.png"
            target_path_0 = os.path.join(output_folder, target_filename_0)
            
            if os.path.exists(source_path_0):
                try:
                    shutil.copy2(source_path_0, target_path_0)
                    print(f"  ✓ 治療前影像已複製: {target_filename_0}")
                    success_count += 1
                except Exception as e:
                    print(f"  ✗ 治療前影像複製失败: {e}")
                    error_count += 1
                    error_details.append(f"治療前 {record_number}_{position}: {e}")
            else:
                print(f"  ✗ 找不到治療前影像: {source_path_0}")
                error_count += 1
                error_details.append(f"治療前 {record_number}_{position}: 檔案不存在")
            
            # 處理治療後影像
            source_path_3 = os.path.join(source_folder, record_number, clinic_3, position, "4.png")
            target_filename_3 = f"{record_number}_{position}_{clinic_3}.png"
            target_path_3 = os.path.join(output_folder, target_filename_3)
            
            if os.path.exists(source_path_3):
                try:
                    shutil.copy2(source_path_3, target_path_3)
                    print(f"  ✓ 治療後影像已複製: {target_filename_3}")
                    success_count += 1
                except Exception as e:
                    print(f"  ✗ 治療後影像複製失败: {e}")
                    error_count += 1
                    error_details.append(f"治療後 {record_number}_{position}: {e}")
            else:
                print(f"  ✗ 找不到治療後影像: {source_path_3}")
                error_count += 1
                error_details.append(f"治療後 {record_number}_{position}: 檔案不存在")
        
        # 顯示處理結果摘要
        print(f"\n=== 處理結果摘要 ===")
        print(f"成功處理的影像數量: {success_count}")
        print(f"處理失敗的影像數量: {error_count}")
        print(f"總共處理的病患數量: {len(df)}")
        
        if error_details:
            print(f"\n=== 錯誤詳情 ===")
            for error in error_details:
                print(f"  - {error}")
        
        # 列出輸出資料夾中的檔案
        output_files = os.listdir(output_folder)
        print(f"\n輸出資料夾中共有 {len(output_files)} 個檔案")
        
        return success_count, error_count
        
    except FileNotFoundError as e:
        print(f"錯誤: 找不到檔案 - {e}")
        return 0, 1
    except Exception as e:
        print(f"發生未預期的錯誤: {e}")
        return 0, 1

def verify_file_structure():
    """
    驗證檔案結構，檢查必要的資料夾和檔案是否存在
    """
    print("=== 檔案結構驗證 ===")
    
    excel_path = "../../Data/20250613_AMD_OCTA_keep.xlsx"
    source_folder = "../../Data/0613_OCTA(AMD)_crop"
    
    # 檢查Excel檔案
    if os.path.exists(excel_path):
        print(f"✓ Excel檔案存在: {excel_path}")
    else:
        print(f"✗ Excel檔案不存在: {excel_path}")
        return False
    
    # 檢查來源資料夾
    if os.path.exists(source_folder):
        print(f"✓ 來源資料夾存在: {source_folder}")
        
        # 列出來源資料夾中的子資料夾
        subdirs = [d for d in os.listdir(source_folder) if os.path.isdir(os.path.join(source_folder, d))]
        print(f"  來源資料夾中有 {len(subdirs)} 個子資料夾")
        if len(subdirs) > 0:
            print(f"  前幾個子資料夾: {subdirs[:5]}")
    else:
        print(f"✗ 來源資料夾不存在: {source_folder}")
        return False
    
    return True

if __name__ == "__main__":
    print("開始OCTA影像處理程序")
    
    # 先驗證檔案結構
    if verify_file_structure():
        # 執行主要處理程序
        success, error = process_octa_images()
        
        if success > 0:
            print(f"\n程序執行完成！成功處理 {success} 個影像檔案。")
        else:
            print(f"\n程序執行完成，但沒有成功處理任何檔案。請檢查錯誤訊息。")
    else:
        print("檔案結構驗證失敗，請檢查必要的檔案和資料夾是否存在。")