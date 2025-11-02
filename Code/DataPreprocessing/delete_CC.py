import os
import pandas as pd
from pathlib import Path
# 讀取 Excel 文件
def read_csv(file_path):
    df = pd.read_csv(file_path, dtype=str)
    return df

# 生成要刪除的文件名列表
def generate_filenames(df):
    filenames = set()
    for _, row in df.iterrows():
        patient_id = row['patient_id']
        position = row['position']
        clinic_0 = row['clinic_0']
        clinic_3 = row['clinic_3']
        
        # 生成兩個日期的文件名
        filenames.add(f"{patient_id}_{position}_{clinic_0}.png")
        filenames.add(f"{patient_id}_{position}_{clinic_3}.png")
    
    return filenames

# 刪除文件
def delete_files(directory, filenames):
    deleted_count = 0
    for filename in filenames:
        file_path = directory / filename
        if file_path.exists():
            file_path.unlink()
            deleted_count += 1
    return deleted_count

# 主函數
def main(excel_path, cc_folder):
    # 讀取 Excel
    df = read_csv(excel_path)
    
    # 生成要刪除的文件名
    filenames_to_delete = generate_filenames(df)
    # print(filenames_to_delete)
    
    # 設定 images 和 masks 資料夾路徑
    images_dir = Path(cc_folder) / 'images'
    masks_dir = Path(cc_folder) / 'masks'
    
    # 刪除文件
    images_deleted = delete_files(images_dir, filenames_to_delete)
    masks_deleted = delete_files(masks_dir, filenames_to_delete)
    
    print(f"從 images 資料夾刪除了 {images_deleted} 個文件")
    print(f"從 masks 資料夾刪除了 {masks_deleted} 個文件")

# 使用示例
excel_path = 'success_add.csv'  # 後續有成對的1,3次影像的病患名單，須將這些刪除模型才不會有偷看嫌疑
cc_folder = '../../Data/PCV_20241101/CC'
main(excel_path, cc_folder)




##### 看有多少個病患 #####
# file_names = os.listdir(cc_folder)

# # 創建一個集合來儲存不重複的 patient_id
# unique_patient_ids = set()

# # 遍歷所有檔案名稱
# for file_name in file_names:
#     # 分割檔案名稱
#     print(file_name)
#     parts = file_name.split('_')
#     if len(parts) >= 3:  # 確保檔案名稱符合預期格式
#         patient_id = parts[0]
#         unique_patient_ids.add(patient_id)

# # 計算不同的 patient_id 數量
# num_unique_patients = len(unique_patient_ids)

# print(f"資料夾中有 {num_unique_patients} 個不同的 patient_id")