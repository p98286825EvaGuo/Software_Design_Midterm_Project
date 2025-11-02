#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import os

def find_common_records(file1_path, file2_path, output_path):
    """
    找出兩個Excel檔案中共同存在的RecordNumber記錄，
    並儲存相應的RecordNumber、position、clinic_0、clinic_3到新的Excel檔案
    
    Args:
        file1_path: 第一個Excel檔案的路徑
        file2_path: 第二個Excel檔案的路徑
        output_path: 輸出Excel檔案的路徑
    """
    print(f"正在讀取第一個檔案: {file1_path}")
    df1 = pd.read_excel(file1_path, engine='openpyxl', dtype=str)
    
    print(f"正在讀取第二個檔案: {file2_path}")
    df2 = pd.read_excel(file2_path, engine='openpyxl', dtype=str)
    
    # 確保兩個檔案都有必要的欄位
    required_columns = ['RecordNumber', 'position', 'clinic_0', 'clinic_3']
    for df, file_path in [(df1, file1_path), (df2, file2_path)]:
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"檔案 {file_path} 缺少以下欄位: {', '.join(missing_columns)}")
    
    # 找出共同的RecordNumber
    common_records = set(df1['RecordNumber']).intersection(set(df2['RecordNumber']))
    print(f"找到 {len(common_records)} 個共同的 RecordNumber")
    
    # 從第一個檔案中提取這些記錄
    # 如果有重複的RecordNumber，保留所有記錄
    result_df = df1[df1['RecordNumber'].isin(common_records)].copy()
    
    # 按RecordNumber排序
    result_df = result_df.sort_values('RecordNumber')
    
    # 只保留所需的欄位
    result_df = result_df[required_columns]
    
    # 儲存結果
    print(f"正在將結果儲存到: {output_path}")
    result_df.to_excel(output_path, index=False)
    print(f"已成功儲存 {len(result_df)} 筆記錄")
    
    return len(result_df)

if __name__ == "__main__":
    # 設定檔案路徑
    file1_path = r"../../Data/20250217_have_label.xlsx"
    file2_path = r"../../Data/20250309_keep_list.xlsx"
    output_path = "common_records_result.xlsx"
    
    # 確認檔案是否存在
    for path in [file1_path, file2_path]:
        if not os.path.exists(path):
            print(f"錯誤: 找不到檔案 {path}")
            exit(1)
    
    try:
        # 執行主要功能
        count = find_common_records(file1_path, file2_path, output_path)
        print(f"處理完成！共有 {count} 筆記錄被儲存到 {output_path}")
    except Exception as e:
        print(f"處理過程中發生錯誤: {str(e)}")