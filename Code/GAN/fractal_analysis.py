import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

def calculate_fractal_metrics(df):
    """
    計算fractal維度變化的分類指標
    """
    # 計算變化量
    generated_change = df['generated_fractal_dimension'] - df['before_fractal_dimension']
    gt_change = df['gt_fractal_dimension'] - df['before_fractal_dimension']
    
    # 將變化轉換為二元分類標籤
    # > 0: positive (增加), <= 0: negative (減少或不變)
    gt_labels = (gt_change > 0).astype(int)
    generated_labels = (generated_change > 0).astype(int)
    
    # 計算指標
    accuracy = accuracy_score(gt_labels, generated_labels)
    precision = precision_score(gt_labels, generated_labels, zero_division=0)
    recall = recall_score(gt_labels, generated_labels, zero_division=0)
    
    # 計算混淆矩陣以獲得更詳細的資訊
    cm = confusion_matrix(gt_labels, generated_labels)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm,
        'total_samples': len(df)
    }

def analyze_fractal_folds(root_folder):
    """
    分析三個fold的fractal維度變化準確性
    """
    fold_names = ['fold_1', 'fold_2', 'fold_3']
    results = {}
    
    print("開始分析各個fold的fractal維度變化準確性...")
    print("=" * 60)
    
    for fold_name in fold_names:
        csv_path = os.path.join(root_folder, fold_name, 'evaluation_results_enhanced.csv')
        
        if not os.path.exists(csv_path):
            print(f"警告: 找不到檔案 {csv_path}")
            continue
            
        # 讀取CSV檔案
        df = pd.read_csv(csv_path)
        
        # 檢查必要的欄位是否存在
        required_columns = ['before_fractal_dimension', 'generated_fractal_dimension', 'gt_fractal_dimension']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"錯誤: {fold_name} 缺少必要欄位: {missing_columns}")
            continue
        
        # 計算指標
        metrics = calculate_fractal_metrics(df)
        results[fold_name] = metrics
        
        # 顯示結果（轉換為百分比）
        print(f"{fold_name} 結果:")
        print(f"  樣本數: {metrics['total_samples']}")
        print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']*100:.2f}%")
        print(f"  Recall:    {metrics['recall']*100:.2f}%")
        print(f"  混淆矩陣:")
        print(f"    [[TN={metrics['confusion_matrix'][0,0]}, FP={metrics['confusion_matrix'][0,1]}],")
        print(f"     [FN={metrics['confusion_matrix'][1,0]}, TP={metrics['confusion_matrix'][1,1]}]]")
        print("-" * 40)
    
    if not results:
        print("錯誤: 沒有成功處理任何fold")
        return
    
    # 計算平均值和標準差
    print("計算平均值和標準差...")
    accuracy_values = [metrics['accuracy'] for metrics in results.values()]
    precision_values = [metrics['precision'] for metrics in results.values()]
    recall_values = [metrics['recall'] for metrics in results.values()]
    
    avg_accuracy = np.mean(accuracy_values)
    avg_precision = np.mean(precision_values)
    avg_recall = np.mean(recall_values)
    
    std_accuracy = np.std(accuracy_values, ddof=1)  # 樣本標準差
    std_precision = np.std(precision_values, ddof=1)
    std_recall = np.std(recall_values, ddof=1)
    
    total_samples = sum([metrics['total_samples'] for metrics in results.values()])
    
    print("平均結果:")
    print(f"  總樣本數: {total_samples}")
    print(f"  平均 Accuracy:  {avg_accuracy*100:.2f}% ± {std_accuracy*100:.2f}%")
    print(f"  平均 Precision: {avg_precision*100:.2f}% ± {std_precision*100:.2f}%")
    print(f"  平均 Recall:    {avg_recall*100:.2f}% ± {std_recall*100:.2f}%")
    
    # 準備輸出資料（轉換為百分比）
    output_data = []
    
    # 加入各fold的結果（轉換為百分比並保留2位小數）
    for fold_name, metrics in results.items():
        output_data.append({
            'Fold': fold_name,
            'Samples': metrics['total_samples'],
            'Accuracy': f"{metrics['accuracy'] * 100:.2f}%",
            'Precision': f"{metrics['precision'] * 100:.2f}%",
            'Recall': f"{metrics['recall'] * 100:.2f}%"
        })
    
    # 加入平均值（轉換為百分比並保留2位小數）
    output_data.append({
        'Fold': 'Average',
        'Samples': total_samples,
        'Accuracy': f"{avg_accuracy * 100:.2f}%",
        'Precision': f"{avg_precision * 100:.2f}%",
        'Recall': f"{avg_recall * 100:.2f}%"
    })
    
    # 加入標準差（轉換為百分比並保留2位小數）
    output_data.append({
        'Fold': 'Std_Dev',
        'Samples': '',
        'Accuracy': f"{std_accuracy * 100:.2f}%",
        'Precision': f"{std_precision * 100:.2f}%",
        'Recall': f"{std_recall * 100:.2f}%"
    })
    
    # 加入平均值±標準差格式（百分比並保留2位小數）
    output_data.append({
        'Fold': 'Mean ± Std',
        'Samples': '',
        'Accuracy': f"{avg_accuracy * 100:.2f}% ± {std_accuracy * 100:.2f}%",
        'Precision': f"{avg_precision * 100:.2f}% ± {std_precision * 100:.2f}%",
        'Recall': f"{avg_recall * 100:.2f}% ± {std_recall * 100:.2f}%"
    })
    
    # 儲存結果
    output_df = pd.DataFrame(output_data)
    output_path = os.path.join(root_folder, 'fractal.csv')
    output_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"\n結果已儲存至: {output_path}")
    print("=" * 60)
    
    return output_df

def main():
    """
    主程式 - 自動處理test_results中所有包含dynamic_weights的資料夾
    """
    test_results_path = "./test_results"
    
    if not os.path.exists(test_results_path):
        print(f"錯誤: test_results資料夾 '{test_results_path}' 不存在")
        return
    
    # 尋找所有包含"dynamic_weights"的子資料夾
    dynamic_weights_folders = []
    
    try:
        for item in os.listdir(test_results_path):
            item_path = os.path.join(test_results_path, item)
            if os.path.isdir(item_path) and "dynamic_weights" in item:
                dynamic_weights_folders.append(item_path)
    
    except Exception as e:
        print(f"讀取test_results資料夾時發生錯誤: {str(e)}")
        return
    
    if not dynamic_weights_folders:
        print("在test_results中沒有找到包含'dynamic_weights'的資料夾")
        return
    
    print(f"找到 {len(dynamic_weights_folders)} 個包含'dynamic_weights'的資料夾:")
    for folder in dynamic_weights_folders:
        print(f"  - {folder}")
    print("=" * 80)
    
    # 儲存所有結果的摘要
    all_results_summary = []
    
    # 對每個dynamic_weights資料夾執行分析
    for i, root_folder in enumerate(dynamic_weights_folders, 1):
        folder_name = os.path.basename(root_folder)
        print(f"\n[{i}/{len(dynamic_weights_folders)}] 處理資料夾: {folder_name}")
        print("=" * 80)
        
        # 檢查是否存在所需的fold資料夾
        fold_names = ['fold_1', 'fold_2', 'fold_3']
        missing_folds = []
        
        for fold_name in fold_names:
            fold_path = os.path.join(root_folder, fold_name)
            if not os.path.exists(fold_path):
                missing_folds.append(fold_name)
        
        if missing_folds:
            print(f"警告: 資料夾 {folder_name} 中缺少以下fold: {missing_folds}")
            continue
        
        # 執行分析
        try:
            result_df = analyze_fractal_folds(root_folder)
            
            if result_df is not None:
                print(f"\n{folder_name} 結果預覽:")
                print(result_df.to_string(index=False))
                
                # 提取平均值±標準差資訊用於摘要
                mean_std_row = result_df[result_df['Fold'] == 'Mean ± Std'].iloc[0]
                all_results_summary.append({
                    'Folder': folder_name,
                    'Total_Samples': result_df[result_df['Fold'] == 'Average']['Samples'].iloc[0],
                    'Accuracy': mean_std_row['Accuracy'],
                    'Precision': mean_std_row['Precision'],
                    'Recall': mean_std_row['Recall']
                })
                
        except Exception as e:
            print(f"處理資料夾 {folder_name} 時發生錯誤: {str(e)}")
            continue
    
    # 生成所有結果的摘要
    if all_results_summary:
        print("\n" + "=" * 80)
        print("所有dynamic_weights資料夾的結果摘要:")
        print("=" * 80)
        
        summary_df = pd.DataFrame(all_results_summary)
        print(summary_df.to_string(index=False))
        
        # 儲存摘要到test_results資料夾
        summary_output_path = os.path.join(test_results_path, 'dynamic_weights_fractal_summary.csv')
        summary_df.to_csv(summary_output_path, index=False, encoding='utf-8-sig')
        print(f"\n所有結果摘要已儲存至: {summary_output_path}")
        
    else:
        print("沒有成功處理任何dynamic_weights資料夾")
    
    print("\n處理完成!")
    
    # 詢問是否要處理特定資料夾
    print("\n如果您想要處理特定的資料夾，請輸入資料夾路徑（直接按Enter跳過）:")
    custom_path = input().strip()
    
    if custom_path and os.path.exists(custom_path):
        print(f"\n處理自訂資料夾: {custom_path}")
        print("=" * 80)
        try:
            result_df = analyze_fractal_folds(custom_path)
            if result_df is not None:
                print("\n自訂資料夾結果預覽:")
                print(result_df.to_string(index=False))
        except Exception as e:
            print(f"處理自訂資料夾時發生錯誤: {str(e)}")

if __name__ == "__main__":
    main()