# dynamic_weights_experiment.py
# 支援動態權重調整的多參數實驗程式

from pretrain_0624_contribution import main_with_pretrain  # 從您的主程式匯入

import pandas as pd
from datetime import datetime
import os
import time
import json
import traceback
import torch

class DynamicWeightsExperimentRunner:
    """動態權重調整實驗執行器"""
    
    def __init__(self, experiment_name="dynamic_weights_exp", base_dir="./dynamic_weights_experiments"):
        """
        初始化實驗執行器
        
        Args:
            experiment_name (str): 實驗名稱
            base_dir (str): 實驗結果儲存基礎目錄
        """
        self.experiment_name = experiment_name
        self.base_dir = base_dir
        self.results = []
        
        # 建立實驗目錄
        os.makedirs(base_dir, exist_ok=True)
        
        # 設定結果檔案路徑
        date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_csv = os.path.join(base_dir, f"{experiment_name}_{date_str}.csv")
        self.results_json = os.path.join(base_dir, f"{experiment_name}_{date_str}.json")
        self.log_file = os.path.join(base_dir, f"{experiment_name}_{date_str}.log")
        
        print(f"實驗結果將儲存至: {base_dir}")
        print(f"CSV 檔案: {self.results_csv}")
        print(f"JSON 檔案: {self.results_json}")
        print(f"LOG 檔案: {self.log_file}")
    
    def log_message(self, message, print_to_console=True):
        """記錄訊息到日誌檔案"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_message + '\n')
        
        if print_to_console:
            print(log_message)
    
    def validate_config(self, config):
        """驗證並修正配置"""
        # 驗證目標貢獻比例
        if 'target_contributions' in config:
            target_contributions = config['target_contributions']
            
            # 確保所有貢獻比例都是數值型別
            for key, value in target_contributions.items():
                try:
                    target_contributions[key] = float(value)
                except (ValueError, TypeError):
                    self.log_message(f"警告: {key} 貢獻比例無法轉換為浮點數，使用預設值 20.0")
                    target_contributions[key] = 20.0
            
            # 正規化貢獻比例，確保總和為100%
            total = sum(target_contributions.values())
            if total != 100.0:
                self.log_message(f"貢獻比例總和為 {total}%，將自動正規化為100%")
                for key in target_contributions:
                    target_contributions[key] = (target_contributions[key] / total) * 100.0
        
        # 驗證其他參數
        try:
            config['epochs'] = int(config.get('epochs', 400))
        except (ValueError, TypeError):
            self.log_message("警告: epochs 無法轉換為整數，使用預設值 400")
            config['epochs'] = 400
        
        # 驗證預訓練配置
        if 'pretrain_config' not in config:
            config['pretrain_config'] = {
                'type': 'encoder_decoder',
                'encoder_name': 'resnet34',
                'use_progressive_unfreezing': True,
                'encoder_lr': 0.00005,
                'decoder_lr': 0.0002
            }
        
        pretrain_config = config['pretrain_config']
        if 'type' not in pretrain_config:
            pretrain_config['type'] = 'encoder_decoder'
        
        # 確保學習率是數值型別
        if pretrain_config['type'] == 'encoder_decoder':
            if 'encoder_lr' in pretrain_config:
                try:
                    pretrain_config['encoder_lr'] = float(pretrain_config['encoder_lr'])
                except (ValueError, TypeError):
                    pretrain_config['encoder_lr'] = 0.00005
            
            if 'decoder_lr' in pretrain_config:
                try:
                    pretrain_config['decoder_lr'] = float(pretrain_config['decoder_lr'])
                except (ValueError, TypeError):
                    pretrain_config['decoder_lr'] = 0.0002
        
        # 確保設定動態權重調整為True
        config['use_dynamic_weights'] = config.get('use_dynamic_weights', True)
        
        return config
    
    def save_results(self):
        """儲存實驗結果"""
        # 儲存 CSV
        if self.results:
            results_df = pd.DataFrame(self.results)
            results_df.to_csv(self.results_csv, index=False)
            
            # 儲存 JSON (包含更詳細的資訊)
            with open(self.results_json, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            
            self.log_message(f"已儲存 {len(self.results)} 筆實驗結果")
    
    def run_single_experiment(self, config):
        """執行單個實驗"""
        experiment_start_time = datetime.now()
        
        try:
            # 驗證並修正配置
            config = self.validate_config(config)
            
            # 建立實驗名稱
            exp_date = datetime.now().strftime("%Y%m%d")
            prefix = config.get('prefix', 'dynamic_weights')
            
            # 建立貢獻比例字串
            target_contributions = config['target_contributions']
            contrib_str = "_".join([f"{k}{v:.0f}" for k, v in target_contributions.items()])
            
            aug_info = []
            aug_params = config.get('aug_params', {})
            if aug_params.get("use_horizontal_flip", False):
                aug_info.append("flip")
            if aug_params.get("use_affine", False):
                aug_info.append("affine")
            aug_name = "_".join(aug_info) if aug_info else "no_aug"
            
            exp_name = (f"{exp_date}_{prefix}_"
                       f"{contrib_str}_"
                       f"{config['epochs']}ep_{aug_name}")
            
            self.log_message(f"\n{'='*80}")
            self.log_message(f"開始實驗: {exp_name}")
            self.log_message(f"參數設定:")
            self.log_message(f"  - 使用動態權重調整: {config['use_dynamic_weights']}")
            self.log_message(f"  - 目標貢獻比例:")
            for key, value in target_contributions.items():
                self.log_message(f"    - {key}: {value:.1f}%")
            self.log_message(f"  - Epochs: {config['epochs']}")
            self.log_message(f"  - 資料增強: {aug_name}")
            self.log_message(f"  - 預訓練類型: {config['pretrain_config']['type']}")
            if config['pretrain_config']['type'] == 'encoder_decoder':
                self.log_message(f"  - 編碼器: {config['pretrain_config'].get('encoder_name', 'N/A')}")
            self.log_message(f"{'='*80}")
            
            # 執行訓練
            try:
                metrics_stats = main_with_pretrain(
                    aug_params=config['aug_params'],
                    pretrain_config=config['pretrain_config'],
                    use_dynamic_weights=config['use_dynamic_weights'],
                    target_contributions=config['target_contributions'],
                    data_date="20250622",
                    random_state=123
                )
                
                # 驗證回傳的 metrics_stats
                if not isinstance(metrics_stats, dict):
                    raise ValueError(f"main_with_pretrain 回傳的不是字典: {type(metrics_stats)}")
                
                # 檢查必要的鍵值是否存在
                required_keys = ['avg_dice', 'std_dice', 'avg_mse', 'std_mse', 
                               'avg_psnr', 'std_psnr', 'avg_ssim', 'std_ssim',
                               'avg_contour_dice', 'std_contour_dice']
                
                for key in required_keys:
                    if key not in metrics_stats:
                        self.log_message(f"警告: metrics_stats 中缺少 {key}，設為 None")
                        metrics_stats[key] = None
                
            except Exception as train_error:
                self.log_message(f"訓練過程發生錯誤: {str(train_error)}")
                self.log_message(f"完整錯誤追蹤: {traceback.format_exc()}")
                raise train_error
            
            # 計算執行時間
            experiment_end_time = datetime.now()
            execution_time = (experiment_end_time - experiment_start_time).total_seconds() / 3600  # 小時
            
            # 建立結果字典
            result = {
                'experiment_name': exp_name,
                'status': 'success',
                'execution_time_hours': execution_time,
                'start_time': experiment_start_time.isoformat(),
                'end_time': experiment_end_time.isoformat(),
                
                # 動態權重調整參數
                'use_dynamic_weights': config['use_dynamic_weights'],
                'target_dice_contrib': target_contributions['dice'],
                'target_perceptual_contrib': target_contributions['perceptual'],
                'target_contour_contrib': target_contributions['contour'],
                'target_vessel_contrib': target_contributions['vessel'],
                'target_vessel_density_contrib': target_contributions['vessel_density'],
                
                # 訓練參數
                'epochs': config['epochs'],
                'augmentation': aug_name,
                'pretrain_type': config['pretrain_config']['type'],
                'encoder_name': config['pretrain_config'].get('encoder_name', 'N/A'),
                
                # 基本性能指標
                'avg_test_dice': self._safe_get_float(metrics_stats, 'avg_dice'),
                'std_test_dice': self._safe_get_float(metrics_stats, 'std_dice'),
                'avg_test_mse': self._safe_get_float(metrics_stats, 'avg_mse'),
                'std_test_mse': self._safe_get_float(metrics_stats, 'std_mse'),
                'avg_test_psnr': self._safe_get_float(metrics_stats, 'avg_psnr'),
                'std_test_psnr': self._safe_get_float(metrics_stats, 'std_psnr'),
                'avg_test_ssim': self._safe_get_float(metrics_stats, 'avg_ssim'),
                'std_test_ssim': self._safe_get_float(metrics_stats, 'std_ssim'),
                'avg_test_contour_dice': self._safe_get_float(metrics_stats, 'avg_contour_dice'),
                'std_test_contour_dice': self._safe_get_float(metrics_stats, 'std_contour_dice'),
                
                # 血管密度變化指標
                'avg_vessel_density_correlation': self._safe_get_float(metrics_stats, 'avg_vessel_density_correlation'),
                'std_vessel_density_correlation': self._safe_get_float(metrics_stats, 'std_vessel_density_correlation'),
                'avg_combined_score': self._safe_get_float(metrics_stats, 'avg_combined_score'),
                'std_combined_score': self._safe_get_float(metrics_stats, 'std_combined_score'),
                
                # 血管密度變化趨勢預測準確率
                'avg_vessel_trend_accuracy': self._safe_get_float(metrics_stats, 'avg_vessel_density_trend_accuracy'),
                'std_vessel_trend_accuracy': self._safe_get_float(metrics_stats, 'std_vessel_density_trend_accuracy'),
                'avg_binary_trend_accuracy': self._safe_get_float(metrics_stats, 'avg_binary_trend_accuracy'),
                'std_binary_trend_accuracy': self._safe_get_float(metrics_stats, 'std_binary_trend_accuracy'),
                'avg_increase_trend_accuracy': self._safe_get_float(metrics_stats, 'avg_increase_trend_accuracy'),
                'std_increase_trend_accuracy': self._safe_get_float(metrics_stats, 'std_increase_trend_accuracy'),
                'avg_decrease_trend_accuracy': self._safe_get_float(metrics_stats, 'avg_decrease_trend_accuracy'),
                'std_decrease_trend_accuracy': self._safe_get_float(metrics_stats, 'std_decrease_trend_accuracy'),
                'avg_precision_increase': self._safe_get_float(metrics_stats, 'avg_precision_increase'),
                'std_precision_increase': self._safe_get_float(metrics_stats, 'std_precision_increase'),
                'avg_recall_increase': self._safe_get_float(metrics_stats, 'avg_recall_increase'),
                'std_recall_increase': self._safe_get_float(metrics_stats, 'std_recall_increase'),
                'avg_f1_score_increase': self._safe_get_float(metrics_stats, 'avg_f1_score_increase'),
                'std_f1_score_increase': self._safe_get_float(metrics_stats, 'std_f1_score_increase'),
                
                # 形態學指標
                'avg_tortuosity_change_accuracy': self._safe_get_float(metrics_stats, 'avg_avg_tortuosity_change_accuracy'),
                'std_tortuosity_change_accuracy': self._safe_get_float(metrics_stats, 'std_avg_tortuosity_change_accuracy'),
                'avg_fractal_change_accuracy': self._safe_get_float(metrics_stats, 'avg_avg_fractal_change_accuracy'),
                'std_fractal_change_accuracy': self._safe_get_float(metrics_stats, 'std_avg_fractal_change_accuracy'),
            }
            
            self.log_message(f"實驗 {exp_name} 執行成功!")
            self.log_message(f"執行時間: {execution_time:.2f} 小時")
            
            # 安全地輸出結果
            if result['avg_test_dice'] is not None:
                self.log_message(f"平均測試 Dice: {result['avg_test_dice']:.4f} ± {result['std_test_dice']:.4f}")
            if result['avg_test_psnr'] is not None:
                self.log_message(f"平均測試 PSNR: {result['avg_test_psnr']:.4f} ± {result['std_test_psnr']:.4f}")
            if result['avg_test_ssim'] is not None:
                self.log_message(f"平均測試 SSIM: {result['avg_test_ssim']:.4f} ± {result['std_test_ssim']:.4f}")
            if result['avg_test_contour_dice'] is not None:
                self.log_message(f"平均測試 Contour Dice: {result['avg_test_contour_dice']:.4f} ± {result['std_test_contour_dice']:.4f}")
            
            # 血管相關指標
            if result['avg_vessel_density_correlation'] is not None:
                self.log_message(f"平均血管密度相關係數: {result['avg_vessel_density_correlation']:.4f} ± {result['std_vessel_density_correlation']:.4f}")
            if result['avg_combined_score'] is not None:
                self.log_message(f"平均組合分數: {result['avg_combined_score']:.4f} ± {result['std_combined_score']:.4f}")
            if result['avg_binary_trend_accuracy'] is not None:
                self.log_message(f"平均二分類趨勢準確率: {result['avg_binary_trend_accuracy']:.4f} ± {result['std_binary_trend_accuracy']:.4f}")
            
        except Exception as e:
            # 記錄失敗結果
            experiment_end_time = datetime.now()
            execution_time = (experiment_end_time - experiment_start_time).total_seconds() / 3600
            
            error_message = str(e)
            error_traceback = traceback.format_exc()
            
            result = {
                'experiment_name': exp_name if 'exp_name' in locals() else 'unknown_experiment',
                'status': 'failed',
                'execution_time_hours': execution_time,
                'start_time': experiment_start_time.isoformat(),
                'end_time': experiment_end_time.isoformat(),
                'error_message': error_message,
                'error_traceback': error_traceback,
                
                # 動態權重調整參數
                'use_dynamic_weights': config.get('use_dynamic_weights', True),
                'target_dice_contrib': config.get('target_contributions', {}).get('dice', None),
                'target_perceptual_contrib': config.get('target_contributions', {}).get('perceptual', None),
                'target_contour_contrib': config.get('target_contributions', {}).get('contour', None),
                'target_vessel_contrib': config.get('target_contributions', {}).get('vessel', None),
                'target_vessel_density_contrib': config.get('target_contributions', {}).get('vessel_density', None),
                
                # 其他所有指標設為 None
                'epochs': config.get('epochs', None),
                'augmentation': 'unknown',
                'pretrain_type': config.get('pretrain_config', {}).get('type', 'unknown'),
                'encoder_name': config.get('pretrain_config', {}).get('encoder_name', 'N/A'),
                'avg_test_dice': None,
                'std_test_dice': None,
                'avg_test_mse': None,
                'std_test_mse': None,
                'avg_test_psnr': None,
                'std_test_psnr': None,
                'avg_test_ssim': None,
                'std_test_ssim': None,
                'avg_test_contour_dice': None,
                'std_test_contour_dice': None,
                'avg_vessel_density_correlation': None,
                'std_vessel_density_correlation': None,
                'avg_combined_score': None,
                'std_combined_score': None,
                'avg_vessel_trend_accuracy': None,
                'std_vessel_trend_accuracy': None,
                'avg_binary_trend_accuracy': None,
                'std_binary_trend_accuracy': None,
                'avg_increase_trend_accuracy': None,
                'std_increase_trend_accuracy': None,
                'avg_decrease_trend_accuracy': None,
                'std_decrease_trend_accuracy': None,
                'avg_precision_increase': None,
                'std_precision_increase': None,
                'avg_recall_increase': None,
                'std_recall_increase': None,
                'avg_f1_score_increase': None,
                'std_f1_score_increase': None,
                'avg_tortuosity_change_accuracy': None,
                'std_tortuosity_change_accuracy': None,
                'avg_fractal_change_accuracy': None,
                'std_fractal_change_accuracy': None,
            }
            
            self.log_message(f"實驗 {result['experiment_name']} 執行失敗!")
            self.log_message(f"錯誤訊息: {error_message}")
            self.log_message(f"執行時間: {execution_time:.2f} 小時")
            self.log_message(f"完整錯誤追蹤:")
            for line in error_traceback.split('\n'):
                if line.strip():
                    self.log_message(f"  {line}")
        
        return result
    
    def _safe_get_float(self, data_dict, key):
        """安全地從字典中取得浮點數值"""
        if not isinstance(data_dict, dict):
            return None
        
        value = data_dict.get(key, None)
        if value is None:
            return None
        
        try:
            # 如果是 torch.Tensor，轉換為 Python 數值
            if hasattr(value, 'item'):
                return float(value.item())
            # 如果是字串，嘗試轉換
            elif isinstance(value, str):
                return float(value)
            # 如果是數值，直接轉換
            else:
                return float(value)
        except (ValueError, TypeError, AttributeError):
            return None
    
    def run_experiments(self, configs, delay_hours=0):
        """執行多個實驗"""
        self.log_message(f"準備執行 {len(configs)} 個動態權重調整實驗")
        
        if delay_hours > 0:
            self.log_message(f"等待 {delay_hours} 小時後開始執行...")
            time.sleep(delay_hours * 3600)
        
        total_start_time = datetime.now()
        
        for i, config in enumerate(configs, 1):
            self.log_message(f"\n進度: {i}/{len(configs)}")
            
            # 執行單個實驗
            result = self.run_single_experiment(config)
            self.results.append(result)
            
            # 即時儲存結果
            self.save_results()
            
            # 如果不是最後一個實驗，可以加入間隔時間
            if i < len(configs):
                wait_time = config.get('wait_minutes', 0)
                if wait_time > 0:
                    self.log_message(f"等待 {wait_time} 分鐘後執行下一個實驗...")
                    time.sleep(wait_time * 60)
        
        total_end_time = datetime.now()
        total_execution_time = (total_end_time - total_start_time).total_seconds() / 3600
        
        self.log_message(f"\n{'='*80}")
        self.log_message(f"所有動態權重調整實驗執行完成!")
        self.log_message(f"總執行時間: {total_execution_time:.2f} 小時")
        self.log_message(f"成功實驗: {sum(1 for r in self.results if r['status'] == 'success')}")
        self.log_message(f"失敗實驗: {sum(1 for r in self.results if r['status'] == 'failed')}")
        self.log_message(f"{'='*80}")
        
        # 最終儲存並顯示摘要
        self.save_results()
        self.print_summary()
    
    def print_summary(self):
        """列印實驗結果摘要"""
        if not self.results:
            self.log_message("沒有實驗結果可顯示")
            return
        
        self.log_message("\n動態權重調整實驗結果摘要:")
        self.log_message("-" * 140)
        
        # 建立 DataFrame 並排序
        results_df = pd.DataFrame(self.results)
        successful_results = results_df[results_df['status'] == 'success']
        
        if len(successful_results) > 0:
            # 按照組合分數排序
            successful_results = successful_results.dropna(subset=['avg_combined_score'])
            if len(successful_results) > 0:
                successful_results = successful_results.sort_values('avg_combined_score', ascending=False)
            
            # 摘要欄位
            summary_columns = [
                'experiment_name', 
                'target_dice_contrib', 'target_vessel_contrib', 'target_vessel_density_contrib',
                'avg_test_dice', 'avg_test_psnr', 'avg_test_ssim', 'avg_test_contour_dice',
                'avg_vessel_density_correlation', 'avg_combined_score',
                'avg_binary_trend_accuracy', 'avg_f1_score_increase',
                'execution_time_hours'
            ]
            
            # 只選擇存在的欄位
            available_columns = [col for col in summary_columns if col in successful_results.columns]
            summary_df = successful_results[available_columns].round(4)
            self.log_message(summary_df.to_string(index=False))
            
            # 找出最佳結果
            if len(successful_results) > 0 and 'avg_combined_score' in successful_results.columns:
                best_combined_idx = successful_results['avg_combined_score'].idxmax()
                best_result = successful_results.loc[best_combined_idx]
                
                self.log_message(f"\n最佳結果 (最高組合分數):")
                self.log_message(f"實驗名稱: {best_result['experiment_name']}")
                self.log_message(f"目標貢獻比例:")
                self.log_message(f"  - Dice: {best_result['target_dice_contrib']:.1f}%")
                self.log_message(f"  - Perceptual: {best_result['target_perceptual_contrib']:.1f}%")
                self.log_message(f"  - Contour: {best_result['target_contour_contrib']:.1f}%")
                self.log_message(f"  - Vessel: {best_result['target_vessel_contrib']:.1f}%")
                self.log_message(f"  - Vessel Density: {best_result['target_vessel_density_contrib']:.1f}%")
                
                # 安全地輸出結果
                if best_result['avg_test_dice'] is not None:
                    self.log_message(f"Dice: {best_result['avg_test_dice']:.4f} ± {best_result['std_test_dice']:.4f}")
                if best_result['avg_test_psnr'] is not None:
                    self.log_message(f"PSNR: {best_result['avg_test_psnr']:.4f} ± {best_result['std_test_psnr']:.4f}")
                if best_result['avg_test_ssim'] is not None:
                    self.log_message(f"SSIM: {best_result['avg_test_ssim']:.4f} ± {best_result['std_test_ssim']:.4f}")
                if best_result['avg_combined_score'] is not None:
                    self.log_message(f"組合分數: {best_result['avg_combined_score']:.4f} ± {best_result['std_combined_score']:.4f}")
                if best_result['avg_binary_trend_accuracy'] is not None:
                    self.log_message(f"二分類趨勢準確率: {best_result['avg_binary_trend_accuracy']:.4f} ± {best_result['std_binary_trend_accuracy']:.4f}")
        
        # 顯示失敗的實驗
        failed_results = results_df[results_df['status'] == 'failed']
        if len(failed_results) > 0:
            self.log_message(f"\n失敗的實驗 ({len(failed_results)} 個):")
            for _, row in failed_results.iterrows():
                self.log_message(f"- {row['experiment_name']}: {row['error_message']}")


def create_dynamic_weights_configs():
    """創建動態權重調整實驗配置"""
    
    # 基礎配置
    base_config = {
        'epochs': 400,
        'prefix': 'dynamic_weights_exp',
        'use_dynamic_weights': True,
        'aug_params': {"use_horizontal_flip": True, "use_affine": True},
        'pretrain_config': {
            'type': 'encoder_decoder',
            'encoder_name': 'resnet34',
            'use_progressive_unfreezing': True,
            'encoder_lr': 0.00005,
            'decoder_lr': 0.0002
        }
    }
    
    configs = []
    
    # # 實驗組 1: 您原本指定的比例 (作為基準)
    config1 = base_config.copy()
    config1['target_contributions'] = {
        'dice': 13.75,
        'perceptual': 13.75,
        'contour': 13.75,
        'vessel': 13.75,
        'vessel_density': 45
    }
    configs.append(config1)
    
    # 實驗組 2: 更重視 Dice 的配置
    config2 = base_config.copy()
    config2['target_contributions'] = {
        'dice': 12.5,
        'perceptual': 12.5,
        'contour': 12.50,
        'vessel': 12.5,
        'vessel_density': 50
    }
    configs.append(config2)

    config3 = base_config.copy()
    config3['target_contributions'] = {
        'dice': 11.25,
        'perceptual': 11.25,
        'contour': 11.25,
        'vessel': 11.25,
        'vessel_density': 55
    }
    configs.append(config3)

    config4 = base_config.copy()
    config4['target_contributions'] = {
        'dice': 10,
        'perceptual': 10,
        'contour': 10,
        'vessel': 10,
        'vessel_density': 60
    }
    configs.append(config4)

    # config5 = base_config.copy()
    # config5['target_contributions'] = {
    #     'dice': 0,
    #     'perceptual': 0,
    #     'contour': 0,
    #     'vessel': 0,
    #     'vessel_density': 100
    # }
    # configs.append(config5)

    # config6 = base_config.copy()
    # config6['target_contributions'] = {
    #     'dice': 17.5,
    #     'perceptual': 17.5,
    #     'contour': 17.5,
    #     'vessel': 17.5,
    #     'vessel_density': 30.0
    # }
    # configs.append(config6)
    return configs


def create_resnet50_dynamic_configs():
    """創建使用 ResNet50 的動態權重調整實驗配置"""
    
    base_config = {
        'epochs': 400,
        'prefix': 'dynamic_resnet50',
        'use_dynamic_weights': True,
        'aug_params': {"use_horizontal_flip": True, "use_affine": True},
        'pretrain_config': {
            'type': 'encoder_decoder',
            'encoder_name': 'resnet50',
            'use_progressive_unfreezing': True,
            'encoder_lr': 0.00002,
            'decoder_lr': 0.0001
        }
    }
    
    configs = []
    
    # 實驗組 1: 您原本指定的比例 (ResNet50版本)
    config1 = base_config.copy()
    config1['target_contributions'] = {
        'dice': 20.0,
        'perceptual': 10.0,
        'contour': 10.0,
        'vessel': 30.0,
        'vessel_density': 30.0
    }
    configs.append(config1)
    
    # 實驗組 2: 血管為主的配置 (ResNet50)
    config2 = base_config.copy()
    config2['target_contributions'] = {
        'dice': 15.0,
        'perceptual': 10.0,
        'contour': 15.0,
        'vessel': 40.0,
        'vessel_density': 20.0
    }
    configs.append(config2)
    
    # 實驗組 3: 平衡配置 (ResNet50)
    config3 = base_config.copy()
    config3['target_contributions'] = {
        'dice': 25.0,
        'perceptual': 15.0,
        'contour': 20.0,
        'vessel': 20.0,
        'vessel_density': 20.0
    }
    configs.append(config3)
    
    return configs


def create_debug_dynamic_configs():
    """創建除錯用的動態權重調整配置"""
    
    base_config = {
        'epochs': 100,  # 較短的訓練時間
        'prefix': 'debug_dynamic',
        'use_dynamic_weights': True,
        'aug_params': {"use_horizontal_flip": False, "use_affine": False},
        'pretrain_config': {
            'type': 'encoder_decoder',
            'encoder_name': 'resnet34',
            'use_progressive_unfreezing': False,
            'encoder_lr': 0.0001,
            'decoder_lr': 0.0002
        }
    }
    
    configs = []
    
    # 除錯配置 1: 簡單配置
    config1 = base_config.copy()
    config1['target_contributions'] = {
        'dice': 30.0,
        'perceptual': 20.0,
        'contour': 20.0,
        'vessel': 15.0,
        'vessel_density': 15.0
    }
    configs.append(config1)
    
    # 除錯配置 2: 極端配置
    config2 = base_config.copy()
    config2['target_contributions'] = {
        'dice': 10.0,
        'perceptual': 10.0,
        'contour': 10.0,
        'vessel': 35.0,
        'vessel_density': 35.0
    }
    configs.append(config2)
    
    return configs


def create_ablation_study_configs():
    """創建消融研究配置 - 比較動態權重 vs 固定權重"""
    
    configs = []
    
    # 固定權重配置 (作為對照組)
    fixed_weight_config = {
        'epochs': 400,
        'prefix': 'fixed_weights_control',
        'use_dynamic_weights': False,  # 使用固定權重
        'aug_params': {"use_horizontal_flip": True, "use_affine": True},
        'pretrain_config': {
            'type': 'encoder_decoder',
            'encoder_name': 'resnet34',
            'use_progressive_unfreezing': True,
            'encoder_lr': 0.00005,
            'decoder_lr': 0.0002
        },
        # 由於是固定權重，需要提供傳統的權重參數 (這些會被main_with_pretrain的args使用)
        'target_contributions': {  # 這些會被轉換為固定權重
            'dice': 20.0,
            'perceptual': 10.0,
            'contour': 10.0,
            'vessel': 30.0,
            'vessel_density': 30.0
        }
    }
    configs.append(fixed_weight_config)
    
    # 對應的動態權重配置
    dynamic_weight_config = {
        'epochs': 400,
        'prefix': 'dynamic_weights_comparison',
        'use_dynamic_weights': True,
        'aug_params': {"use_horizontal_flip": True, "use_affine": True},
        'pretrain_config': {
            'type': 'encoder_decoder',
            'encoder_name': 'resnet34',
            'use_progressive_unfreezing': True,
            'encoder_lr': 0.00005,
            'decoder_lr': 0.0002
        },
        'target_contributions': {
            'dice': 20.0,
            'perceptual': 10.0,
            'contour': 10.0,
            'vessel': 30.0,
            'vessel_density': 30.0
        }
    }
    configs.append(dynamic_weight_config)
    
    return configs


if __name__ == "__main__":
    print("動態權重調整實驗程式")
    print("=" * 50)
    
    # 選擇實驗類型
    experiment_type = "main"  # 可選: "debug", "main", "resnet50", "ablation"
    
    if experiment_type == "debug":
        # 除錯實驗
        configs = create_debug_dynamic_configs()
        experiment_name = "debug_dynamic_weights"
        print("執行除錯動態權重實驗...")
    elif experiment_type == "main":
        # 主要實驗 - 多種貢獻比例
        configs = create_dynamic_weights_configs()
        experiment_name = "dynamic_weights_main_experiments"
        print("執行主要動態權重實驗...")
    elif experiment_type == "resnet50":
        # ResNet50 實驗
        configs = create_resnet50_dynamic_configs()
        experiment_name = "dynamic_weights_resnet50"
        print("執行 ResNet50 動態權重實驗...")
    elif experiment_type == "ablation":
        # 消融研究 - 動態 vs 固定權重
        configs = create_ablation_study_configs()
        experiment_name = "dynamic_vs_fixed_weights_ablation"
        print("執行消融研究 - 動態權重 vs 固定權重...")
    else:
        print("未知的實驗類型，使用預設的主要實驗")
        configs = create_dynamic_weights_configs()
        experiment_name = "dynamic_weights_default"
    
    print(f"準備執行 {len(configs)} 個動態權重調整實驗")
    
    # 顯示實驗配置預覽
    print("\n實驗配置預覽:")
    for i, config in enumerate(configs, 1):
        print(f"實驗 {i}:")
        print(f"  - 動態權重: {config['use_dynamic_weights']}")
        if config['use_dynamic_weights']:
            print(f"  - 目標貢獻比例: {config['target_contributions']}")
        print(f"  - 編碼器: {config['pretrain_config']['encoder_name']}")
        print(f"  - Epochs: {config['epochs']}")
    
    # 確認是否執行
    user_input = input(f"\n是否執行這 {len(configs)} 個實驗? (y/n): ")
    if user_input.lower() != 'y':
        print("實驗已取消")
        exit()
    
    # 創建實驗執行器
    runner = DynamicWeightsExperimentRunner(
        experiment_name=experiment_name,
        base_dir="./dynamic_weights_experiments"
    )
    
    # 執行實驗
    print(f"\n開始執行 {experiment_type} 動態權重實驗...")
    runner.run_experiments(configs, delay_hours=0)  # 立即開始
    
    print("所有動態權重調整實驗執行完成！請檢查結果檔案。")