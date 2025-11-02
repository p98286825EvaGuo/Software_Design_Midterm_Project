import pandas as pd
import numpy as np

def format_percentage_with_std(avg_val, std_val):
    """將數值轉換為百分比格式並保留兩位小數點"""
    avg_percent = float(avg_val) * 100
    std_percent = float(std_val) * 100
    return f"{avg_percent:.2f}±{std_percent:.2f}"

def format_decimal_with_std(avg_val, std_val):
    """保留兩位小數點格式"""
    avg_decimal = float(avg_val)
    std_decimal = float(std_val)
    return f"{avg_decimal:.2f}±{std_decimal:.2f}"

def process_excel_data(input_file_path, output_file_path):
    """
    處理Excel檔案，按照指定格式轉換資料
    
    Args:
        input_file_path (str): 輸入檔案路徑
        output_file_path (str): 輸出檔案路徑
    """
    
    # 讀取Excel檔案
    print(f"正在讀取檔案: {input_file_path}")
    df = pd.read_excel(input_file_path)
    
    # 顯示原始資料資訊
    print(f"原始資料筆數: {len(df)}")
    print(f"原始欄位: {list(df.columns)}")
    
    # 創建新的資料框架
    processed_data = []
    
    for _, row in df.iterrows():
        # 處理實驗名稱（移除冗長的欄位名稱）
        experiment_name = row['experiment_name(dice,per,con,vessel,vd)']
        
        # 將accuracy相關欄位轉換為百分比格式
        vd_accuracy = format_percentage_with_std(
            row['avg_binary_trend_accuracy'], 
            row['std_binary_trend_accuracy']
        )
        
        # 將precision相關欄位轉換為百分比格式
        vd_precision = format_percentage_with_std(
            row['avg_vd_precision'], 
            row['std_vd_precision_']
        )
        
        # 將recall相關欄位轉換為百分比格式
        vd_recall = format_percentage_with_std(
            row['avg_vd_recall'], 
            row['std_vd_recall']
        )
        
        # 將f1_score相關欄位轉換為百分比格式
        vd_f1_score = format_percentage_with_std(
            row['avg_vd_f1_score'], 
            row['std_vd_f1_score']
        )
        
        # 將correlation相關欄位格式化為兩位小數點
        vd_correlation = format_decimal_with_std(
            row['avg_vessel_density_correlation'], 
            row['std_vessel_density_correlation']
        )
        
        # 直接使用fractal相關欄位（已經是正確格式）
        fractal_accuracy = row['fractal_accuracy']
        fractal_precision = row['fractal_precision']
        fractal_recall = row['fractal_recall']
        
        # 組合新的資料列
        processed_row = {
            'experiment_name': experiment_name,
            'vd_accuracy': vd_accuracy,
            'vd_precision': vd_precision,
            'vd_recall': vd_recall,
            'vd_f1_score': vd_f1_score,
            'vd_correlation': vd_correlation,
            'fractal_accuracy': fractal_accuracy,
            'fractal_precision': fractal_precision,
            'fractal_recall': fractal_recall
        }
        
        processed_data.append(processed_row)
    
    # 創建新的DataFrame
    new_df = pd.DataFrame(processed_data)
    
    # 儲存為新的Excel檔案
    print(f"正在儲存處理後的資料到: {output_file_path}")
    new_df.to_excel(output_file_path, index=False)
    
    print("處理完成！")
    print(f"新檔案包含 {len(new_df)} 筆資料")
    print("欄位順序:")
    for i, col in enumerate(new_df.columns, 1):
        print(f"  {i}. {col}")
    
    # 顯示前幾筆處理結果
    print("\n前5筆處理結果預覽:")
    for i, (_, row) in enumerate(new_df.head().iterrows()):
        print(f"{i+1}. {row['experiment_name']}")
        print(f"   vd_accuracy: {row['vd_accuracy']}%")
        print(f"   vd_precision: {row['vd_precision']}%")
        print(f"   vd_correlation: {row['vd_correlation']}")
        print()
    
    return new_df

# 主程式執行
if __name__ == "__main__":
    # 設定檔案路徑
    input_file = r"C:\SynologyDrive\NCKU\Buslab\論文\論文圖片\論文數據\dynamic_weights_總表.xlsx"
    output_file = "processed_dynamic_weights.xlsx"
    
    try:
        # 執行資料處理
        result_df = process_excel_data(input_file, output_file)
        
        print("=" * 50)
        print("處理完成！新檔案已儲存為:", output_file)
        print("=" * 50)
        
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 '{input_file}'")
        print("請確認檔案名稱和路徑是否正確")
    except Exception as e:
        print(f"處理過程中發生錯誤: {str(e)}")