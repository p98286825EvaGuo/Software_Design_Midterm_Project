from diffusion import main, set_seed, get_unique_folder_name
import pandas as pd
from datetime import datetime
import os
import numpy as np
import torch

# def run_exp(parameter_sets):
#     """執行多組實驗並比較結果，每次實驗完成後都更新 Excel"""
#     # 建立實驗結果目錄
#     os.makedirs("./Diffusion_exp_results", exist_ok=True)

#     # 建立實驗結果檔案名稱
#     date_str = datetime.now().strftime("%m%d_%H%M")
#     results_file = f"./Diffusion_exp_results/exp_{date_str}.csv"

#     # 儲存所有實驗結果
#     results = []

#     # 執行每組實驗
#     for params in parameter_sets:
#         exp_name = f"實驗_{params['pretrained_model'].split('/')[-1]}_{params['batch_size']}bs_{params['epochs']}ep"
#         print(f"\n開始執行實驗: {exp_name}")
#         print(
#             f"參數設定: pretrained={params['pretrained_model']}, batch_size={params['batch_size']}, epochs={params['epochs']}"
#         )

#         try:
#             # 建立參數物件
#             class Args:
#                 def __init__(self, **kwargs):
#                     for key, value in kwargs.items():
#                         setattr(self, key, value)

#             args = Args(
#                 epochs=params["epochs"],
#                 batch_size=params["batch_size"],
#                 pretrained=params["pretrained_model"],
#                 folds=params["folds"],
#                 project_name=f"OCTA_Diffusion_Exp_{datetime.now().strftime('%m%d')}",
#                 patience=params["patience"],
#                 accumulation_steps=params["accumulation_steps"],
#                 seed=params["seed"],
#             )

#             # 執行實驗
#             metrics_stats = main(args)

#             # 記錄結果
#             result = {
#                 "experiment_name": exp_name,
#                 "pretrained_model": params["pretrained_model"],
#                 "batch_size": params["batch_size"],
#                 "epochs": params["epochs"],
#                 "folds": params["folds"],
#                 "patience": params["patience"],
#                 "accumulation_steps": params["accumulation_steps"],
#                 "avg_test_dice": metrics_stats["avg_dice"],
#                 "std_test_dice": metrics_stats["std_dice"],
#                 "avg_test_mse": metrics_stats["avg_mse"],
#                 "std_test_mse": metrics_stats["std_mse"],
#                 "avg_test_psnr": metrics_stats["avg_psnr"],
#                 "std_test_psnr": metrics_stats["std_psnr"],
#                 "avg_test_ssim": metrics_stats["avg_ssim"],
#                 "std_test_ssim": metrics_stats["std_ssim"],
#             }

#             # 新增結果到列表
#             results.append(result)

#             # 將當前所有結果儲存為 CSV（每次實驗完成都更新）
#             results_df = pd.DataFrame(results)
#             results_df.to_csv(results_file, index=False)

#             print(f"實驗 {exp_name} 執行完成")
#             print(f"平均測試 Dice: {result['avg_test_dice']:.4f}")
#             print(f"已更新結果檔案: {results_file}")

#         except Exception as e:
#             print(f"實驗 {exp_name} 執行失敗: {str(e)}")
#             continue

#     # 最終結果摘要
#     if results:
#         results_df = pd.DataFrame(results)

#         # 顯示結果摘要
#         print("\n實驗結果摘要:")
#         print(
#             results_df[
#                 [
#                     "experiment_name",
#                     "avg_test_dice",
#                     "avg_test_mse",
#                     "avg_test_psnr",
#                     "avg_test_ssim",
#                 ]
#             ]
#         )

#         # 找出 dice 最佳的實驗
#         best_idx = results_df["avg_test_dice"].idxmax()
#         best_exp = results_df.iloc[best_idx]
#         print(f"\n最佳實驗: {best_exp['experiment_name']}")
#         print(
#             f"Dice={best_exp['avg_test_dice']:.4f}, SSIM={best_exp['avg_test_ssim']:.4f}, PSNR={best_exp['avg_test_psnr']:.4f}"
#         )
#     else:
#         print("所有實驗均失敗，無法生成摘要。")

#     return results_df if results else None


# # 實驗參數組合
# parameter_sets = [
#     # {
#     #     'pretrained_model': "CompVis/stable-diffusion-v1-4",
#     #     'batch_size': 4,
#     #     'epochs': 200,
#     #     'folds': 1,
#     #     'patience': 20,
#     #     'accumulation_steps': 2,
#     #     'seed': 42
#     # },
#     {
#         "pretrained_model": "CompVis/stable-diffusion-v1-4",
#         "batch_size": 4,
#         "epochs": 400,
#         "folds": 1,
#         "patience": 20,
#         "accumulation_steps": 2,
#         "seed": 42,
#     },
#     {
#         "pretrained_model": "CompVis/stable-diffusion-v1-4",
#         "batch_size": 4,
#         "epochs": 600,
#         "folds": 1,
#         "patience": 20,
#         "accumulation_steps": 2,
#         "seed": 42,
#     },
#     {
#         "pretrained_model": "runwayml/stable-diffusion-v1-5",
#         "batch_size": 4,
#         "epochs": 200,
#         "folds": 1,
#         "patience": 20,
#         "accumulation_steps": 2,
#         "seed": 42,
#     },
#     {
#         "pretrained_model": "runwayml/stable-diffusion-v1-5",
#         "batch_size": 4,
#         "epochs": 400,
#         "folds": 1,
#         "patience": 20,
#         "accumulation_steps": 2,
#         "seed": 42,
#     },
#     {
#         "pretrained_model": "runwayml/stable-diffusion-v1-5",
#         "batch_size": 4,
#         "epochs": 600,
#         "folds": 1,
#         "patience": 20,
#         "accumulation_steps": 2,
#         "seed": 42,
#     },
# ]

# if __name__ == "__main__":
#     # 設置隨機種子以確保實驗可重現性
#     set_seed(42)

#     # 執行實驗
#     run_exp(parameter_sets)

# no k-fold


def run_exp(parameter_sets):
    """執行多組實驗並比較結果，每次實驗完成後都更新 Excel"""
    # 建立實驗結果目錄
    os.makedirs("./Diffusion_exp_results", exist_ok=True)

    # 建立實驗結果檔案名稱
    date_str = datetime.now().strftime("%m%d_%H%M")
    results_file = f"./Diffusion_exp_results/exp_{date_str}.csv"

    # 儲存所有實驗結果
    results = []

    # 執行每組實驗
    for params in parameter_sets:
        exp_name = f"{params['pretrained_model'].split('/')[-1]}_{params['batch_size']}bs_{params['epochs']}ep"
        print(f"\n開始執行實驗: {exp_name}")
        print(
            f"參數設定: pretrained={params['pretrained_model']}, batch_size={params['batch_size']}, epochs={params['epochs']}"
        )

        try:
            # 建立參數物件
            class Args:
                def __init__(self, **kwargs):
                    for key, value in kwargs.items():
                        setattr(self, key, value)

            args = Args(
                epochs=params["epochs"],
                batch_size=params["batch_size"],
                pretrained=params["pretrained_model"],
                # project_name=f"OCTA_Diffusion_Exp_{datetime.now().strftime('%m%d')}",
                project_name=f"OCTA_Diffusion_Exp",
                patience=params["patience"],
                accumulation_steps=params["accumulation_steps"],
                seed=params["seed"],
                train_ratio=params.get("train_ratio", 0.7),
                val_ratio=params.get("val_ratio", 0.15),
            )

            # 執行實驗
            metrics = main(args)

            # 記錄結果
            result = {
                "experiment_name": exp_name,
                "pretrained_model": params["pretrained_model"],
                "batch_size": params["batch_size"],
                "epochs": params["epochs"],
                "patience": params["patience"],
                "accumulation_steps": params["accumulation_steps"],
                "test_dice": metrics["dice"],
                "test_mse": metrics["mse"],
                "test_psnr": metrics["psnr"],
                "test_ssim": metrics["ssim"],
            }

            # 新增結果到列表
            results.append(result)

            # 將當前所有結果儲存為 CSV（每次實驗完成都更新）
            results_df = pd.DataFrame(results)
            results_df.to_csv(results_file, index=False)

            print(f"實驗 {exp_name} 執行完成")
            print(f"測試 Dice: {result['test_dice']:.4f}")
            print(f"已更新結果檔案: {results_file}")

        except Exception as e:
            print(f"實驗 {exp_name} 執行失敗: {str(e)}")
            continue

    # 最終結果摘要
    if results:
        results_df = pd.DataFrame(results)

        # 顯示結果摘要
        print("\n實驗結果摘要:")
        print(
            results_df[
                [
                    "experiment_name",
                    "test_dice",
                    "test_mse",
                    "test_psnr",
                    "test_ssim",
                ]
            ]
        )

        # 找出 dice 最佳的實驗
        best_idx = results_df["test_dice"].idxmax()
        best_exp = results_df.iloc[best_idx]
        print(f"\n最佳實驗: {best_exp['experiment_name']}")
        print(
            f"Dice={best_exp['test_dice']:.4f}, SSIM={best_exp['test_ssim']:.4f}, PSNR={best_exp['test_psnr']:.4f}"
        )
    else:
        print("所有實驗均失敗，無法生成摘要。")

    return results_df if results else None


# 實驗參數組合
parameter_sets = [
    # {
    #     'pretrained_model': "CompVis/stable-diffusion-v1-4",
    #     'batch_size': 4,
    #     'epochs': 200,
    #     'patience': 20,
    #     'accumulation_steps': 2,
    #     'seed': 42,
    #     'train_ratio': 0.7,
    #     'val_ratio': 0.15
    # },
    # {
    #     "pretrained_model": "CompVis/stable-diffusion-v1-4",
    #     "batch_size": 4,
    #     "epochs": 400,
    #     "patience": 20,
    #     "accumulation_steps": 2,
    #     "seed": 42,
    #     "train_ratio": 0.7,
    #     "val_ratio": 0.15
    # },
    {
        "pretrained_model": "CompVis/stable-diffusion-v1-4",
        "batch_size": 4,
        "epochs": 600,
        "patience": 40,
        "accumulation_steps": 2,
        "seed": 42,
        "train_ratio": 0.8,
        "val_ratio": 0.1,
    },
    {
        "pretrained_model": "runwayml/stable-diffusion-v1-5",
        "batch_size": 4,
        "epochs": 200,
        "patience": 40,
        "accumulation_steps": 2,
        "seed": 42,
        "train_ratio": 0.8,
        "val_ratio": 0.1,
    },
    {
        "pretrained_model": "runwayml/stable-diffusion-v1-5",
        "batch_size": 4,
        "epochs": 400,
        "patience": 20,
        "accumulation_steps": 2,
        "seed": 42,
        "train_ratio": 0.7,
        "val_ratio": 0.15,
    },
    {
        "pretrained_model": "runwayml/stable-diffusion-v1-5",
        "batch_size": 4,
        "epochs": 600,
        "patience": 20,
        "accumulation_steps": 2,
        "seed": 42,
        "train_ratio": 0.7,
        "val_ratio": 0.15,
    },
]

if __name__ == "__main__":
    # 設置隨機種子以確保實驗可重現性
    set_seed(42)

    # 執行實驗
    run_exp(parameter_sets)