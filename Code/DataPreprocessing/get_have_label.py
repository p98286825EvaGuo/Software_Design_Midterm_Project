import os
import shutil
import pandas as pd

### 找出所有治療前後都有標記的資料 ###

# 設定路徑 
# source_dir = '../../Data/PCV_20241130/PCV_20241130_connectedComponent_bil31010_clah0712_CC'
# target_dir = '../../Data/PCV_20241130/have_label_dataset'
# excel_path = '../../Data/paired_images_list.xlsx'  # 請替換成實際的 Excel 檔案路徑

data_date = '20250520'
exp_date = '20250520'
source_dir = f'../../Data/PCV_{exp_date}/PCV_{exp_date}_connectedComponent_bil31010_clah0712_0_CC'
target_dir = f'../../Data/PCV_{exp_date}/have_label_dataset'
excel_path = f'../../Data/{data_date}_keep_list.xlsx'  # 請替換成實際的 Excel 檔案路徑 50302

def get_have_label_dataset(source_dir, target_dir, excel_path):
    """
    從 source_dir 中複製符合條件的影像和遮罩到 target_dir。
    """
    # 建立目標資料夾結構
    os.makedirs(os.path.join(target_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, 'masks'), exist_ok=True)

    # 讀取 Excel 檔案
    df = pd.read_excel(excel_path, dtype=str, engine='openpyxl')

    # 建立新的 DataFrame 來儲存符合條件的資料
    valid_records = []
    invalid_records = []

    # 遍歷每一筆紀錄
    for _, row in df.iterrows():
        # 建構檔案名稱
        file_0 = f"{row['RecordNumber']}_{row['position']}_{row['clinic_0']}.png"
        file_3 = f"{row['RecordNumber']}_{row['position']}_{row['clinic_3']}.png"
        
        # 檢查兩個檔案是否都存在於 masks 資料夾
        mask_0_exists = os.path.exists(os.path.join(source_dir, 'masks', file_0))
        mask_3_exists = os.path.exists(os.path.join(source_dir, 'masks', file_3))
        
        if mask_0_exists and mask_3_exists:
            # 複製 images 檔案
            for file_name in [file_0, file_3]:
                shutil.copy2(
                    os.path.join(source_dir, 'images', file_name),
                    os.path.join(target_dir, 'images', file_name)
                )
                shutil.copy2(
                    os.path.join(source_dir, 'masks', file_name),
                    os.path.join(target_dir, 'masks', file_name)
                )
            
            # 記錄符合條件的資料
            valid_records.append({
                'RecordNumber': row['RecordNumber'],
                'position': row['position'],
                'clinic_0': row['clinic_0'],
                'clinic_3': row['clinic_3']
            })
        
        else:
            invalid_records.append({
                'RecordNumber': row['RecordNumber'],
                'position': row['position'],
                'clinic_0': row['clinic_0'],
                'clinic_3': row['clinic_3']
            })

    # 將符合條件的資料儲存到新的 Excel 檔案
    print("have_label:", len(valid_records))
    print("invalid_label:", len(invalid_records))
    pd.DataFrame(valid_records).to_excel(os.path.join(target_dir, f'{data_date}_have_label.xlsx'), index=False)
    pd.DataFrame(invalid_records).to_excel(os.path.join(target_dir, f'{data_date}_invalid_label.xlsx'), index=False)
    print("處裡完成")

if __name__ == "__main__":
    get_have_label_dataset(source_dir, target_dir, excel_path)
    print("已完成處理，符合條件的影像和遮罩已複製到目標資料夾。")