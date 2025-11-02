import os
import pandas as pd
from pathlib import Path

# 找出csv中所有病歷號碼在OCTA資料夾中是否存在，並檢查clinic_0和clinic_3子資料夾是否完整

def check_patients_in_octa_folder(csv_file_path, octa_folder_path):
    """
    檢查CSV檔案中的病歷號碼是否存在於OCTA資料夾中，並驗證是否包含clinic_0和clinic_3子資料夾
    
    Args:
        csv_file_path (str): CSV檔案路徑
        octa_folder_path (str): OCTA資料夾路徑
    
    Returns:
        tuple: (完整存在的病歷號碼列表, 不存在或不完整的病歷號碼列表, 詳細資訊字典)
    """
    
    # 讀取CSV檔案
    try:
        df = pd.read_csv(csv_file_path)
        print(f"成功讀取CSV檔案，共 {len(df)} 筆記錄")
    except Exception as e:
        print(f"讀取CSV檔案時發生錯誤: {e}")
        return [], [], {}
    
    # 取得CSV中的病歷號碼
    patient_ids = df['RecordNumber'].astype(str).tolist()
    print(f"CSV中的病歷號碼數量: {len(patient_ids)}")
    
    # 檢查OCTA資料夾是否存在
    octa_path = Path(octa_folder_path)
    if not octa_path.exists():
        print(f"OCTA資料夾不存在: {octa_folder_path}")
        return [], patient_ids, {}
    
    # 取得OCTA資料夾中的所有子資料夾名稱
    try:
        octa_folders = [folder.name for folder in octa_path.iterdir() if folder.is_dir()]
        print(f"OCTA資料夾中找到 {len(octa_folders)} 個子資料夾")
    except Exception as e:
        print(f"讀取OCTA資料夾時發生錯誤: {e}")
        return [], patient_ids, {}
    
    # 建立OCTA資料夾名稱的集合以便快速查找
    octa_folders_set = set(octa_folders)
    
    # 檢查每個病歷號碼是否存在於OCTA資料夾中，並檢查子資料夾
    complete_patients = []
    incomplete_patients = []
    patient_details = {}
    
    for patient_id in patient_ids:
        if patient_id in octa_folders_set:
            # 檢查該病歷號碼資料夾內是否包含clinic_0和clinic_3
            patient_folder_path = octa_path / patient_id
            clinic_0_exists = (patient_folder_path / "clinic_0").exists()
            clinic_3_exists = (patient_folder_path / "clinic_3").exists()
            
            # 取得該資料夾內的所有子資料夾
            try:
                subfolders = [subfolder.name for subfolder in patient_folder_path.iterdir() if subfolder.is_dir()]
            except:
                subfolders = []
            
            patient_details[patient_id] = {
                'folder_exists': True,
                'clinic_0_exists': clinic_0_exists,
                'clinic_3_exists': clinic_3_exists,
                'subfolders': subfolders,
                'is_complete': clinic_0_exists and clinic_3_exists
            }
            
            if clinic_0_exists and clinic_3_exists:
                complete_patients.append(patient_id)
            else:
                incomplete_patients.append(patient_id)
        else:
            patient_details[patient_id] = {
                'folder_exists': False,
                'clinic_0_exists': False,
                'clinic_3_exists': False,
                'subfolders': [],
                'is_complete': False
            }
            incomplete_patients.append(patient_id)
    
    return complete_patients, incomplete_patients, patient_details

def main():
    # 設定檔案路徑
    csv_file = "../../Data/0612_OCTA.csv"  # 您的CSV檔案名稱
    octa_folder = "../../Data/OCTA"
    
    print("=== 檢查OCTA資料夾中的病歷號碼及clinic子資料夾 ===")
    print(f"CSV檔案: {csv_file}")
    print(f"OCTA資料夾: {octa_folder}")
    print("-" * 60)
    
    # 執行檢查
    complete, incomplete, details = check_patients_in_octa_folder(csv_file, octa_folder)
    
    # 顯示結果
    print(f"\n=== 檢查結果 ===")
    print(f"完整存在的病歷號碼 (包含clinic_0和clinic_3): {len(complete)} 個")
    print(f"不完整或不存在的病歷號碼: {len(incomplete)} 個")
    
    if complete:
        print(f"\n✓ 完整存在的病歷號碼 (包含clinic_0和clinic_3):")
        for i, patient_id in enumerate(complete, 1):
            subfolders = details[patient_id]['subfolders']
            print(f"{i:2d}. {patient_id} (子資料夾: {', '.join(subfolders)})")
    
    if incomplete:
        print(f"\n✗ 不完整或不存在的病歷號碼:")
        for i, patient_id in enumerate(incomplete, 1):
            detail = details[patient_id]
            if not detail['folder_exists']:
                status = "資料夾不存在"
            else:
                missing_folders = []
                if not detail['clinic_0_exists']:
                    missing_folders.append("clinic_0")
                if not detail['clinic_3_exists']:
                    missing_folders.append("clinic_3")
                status = f"缺少: {', '.join(missing_folders)}"
                if detail['subfolders']:
                    status += f" (現有: {', '.join(detail['subfolders'])})"
            print(f"{i:2d}. {patient_id} - {status}")
    
    # 分類詳細統計
    folder_not_exist = [pid for pid in incomplete if not details[pid]['folder_exists']]
    missing_clinic_0 = [pid for pid in incomplete if details[pid]['folder_exists'] and not details[pid]['clinic_0_exists']]
    missing_clinic_3 = [pid for pid in incomplete if details[pid]['folder_exists'] and not details[pid]['clinic_3_exists']]
    
    print(f"\n=== 詳細統計 ===")
    print(f"資料夾完全不存在: {len(folder_not_exist)} 個")
    print(f"缺少clinic_0資料夾: {len(missing_clinic_0)} 個")
    print(f"缺少clinic_3資料夾: {len(missing_clinic_3)} 個")
    
    # 創建包含備註的CSV結果
    try:
        # 重新讀取原始CSV以保留所有欄位
        df_original = pd.read_csv(csv_file)
        
        # 為每個病歷號碼添加備註
        remarks = []
        for _, row in df_original.iterrows():
            patient_id = str(row['RecordNumber'])
            if patient_id in details:
                detail = details[patient_id]
                if detail['is_complete']:
                    # 完整存在的情況
                    remark = f"完整 (現有: {', '.join(detail['subfolders'])})"
                elif not detail['folder_exists']:
                    # 資料夾不存在
                    remark = "資料夾不存在"
                else:
                    # 部分存在的情況
                    missing_folders = []
                    if not detail['clinic_0_exists']:
                        missing_folders.append("clinic_0")
                    if not detail['clinic_3_exists']:
                        missing_folders.append("clinic_3")
                    
                    if detail['subfolders']:
                        remark = f"缺少: {', '.join(missing_folders)} (現有: {', '.join(detail['subfolders'])})"
                    else:
                        remark = f"缺少: {', '.join(missing_folders)} (無子資料夾)"
            else:
                remark = "未檢查"
            
            remarks.append(remark)
        
        # 添加備註欄位
        df_original['備註'] = remarks
        
        # 儲存到新的CSV檔案
        output_csv = "排除病患詳細資訊_含OCTA檢查結果.csv"
        df_original.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"\n✅ 包含OCTA檢查結果的CSV已儲存到: {output_csv}")
        
    except Exception as e:
        print(f"生成CSV時發生錯誤: {e}")
    
    # 將結果儲存到文字檔案
    if complete:
        with open("完整存在於OCTA的病歷號碼.txt", "w", encoding="utf-8") as f:
            f.write("完整存在於OCTA資料夾中的病歷號碼 (包含clinic_0和clinic_3):\n")
            f.write("-" * 60 + "\n")
            for patient_id in complete:
                subfolders = details[patient_id]['subfolders']
                f.write(f"{patient_id} (子資料夾: {', '.join(subfolders)})\n")
        print(f"完整存在的病歷號碼已儲存到: 完整存在於OCTA的病歷號碼.txt")
    
    if incomplete:
        with open("不完整或不存在於OCTA的病歷號碼.txt", "w", encoding="utf-8") as f:
            f.write("不完整或不存在於OCTA資料夾中的病歷號碼:\n")
            f.write("-" * 60 + "\n")
            for patient_id in incomplete:
                detail = details[patient_id]
                if not detail['folder_exists']:
                    status = "資料夾不存在"
                else:
                    missing_folders = []
                    if not detail['clinic_0_exists']:
                        missing_folders.append("clinic_0")
                    if not detail['clinic_3_exists']:
                        missing_folders.append("clinic_3")
                    status = f"缺少: {', '.join(missing_folders)}"
                    if detail['subfolders']:
                        status += f" (現有: {', '.join(detail['subfolders'])})"
                f.write(f"{patient_id} - {status}\n")
        print(f"不完整的病歷號碼已儲存到: 不完整或不存在於OCTA的病歷號碼.txt")

if __name__ == "__main__":
    main()