# vessel_loss_experiments_fixed.py
# 修正版本的血管損失函數多參數實驗程式

# from pretrain_0518 import parse_args, main_with_pretrain  # 從您的主程式匯入
from pretrain_0623 import parse_args, main_with_pretrain  # 從您的主程式匯入

import pandas as pd
from datetime import datetime
import os
import time
import json
import traceback
import torch

class VesselLossExperimentRunner:
    """血管損失函數實驗執行器 - 修正版本"""
    
    def __init__(self, experiment_name="vessel_loss_exp", base_dir="./vessel_experiments"):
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
        # 確保所有權重都是數值型別
        weight_keys = ['weight_l1', 'weight_dice', 'weight_perceptual', 
                      'weight_contour', 'weight_vessel', 'weight_vessel_density']
        
        for key in weight_keys:
            if key in config:
                try:
                    config[key] = float(config[key])
                except (ValueError, TypeError):
                    self.log_message(f"警告: {key} 無法轉換為浮點數，使用預設值 0.0")
                    config[key] = 0.0
        
        # 確保 epochs 是整數
        try:
            config['epochs'] = int(config['epochs'])
        except (ValueError, TypeError):
            self.log_message("警告: epochs 無法轉換為整數，使用預設值 100")
            config['epochs'] = 100
        
        # 驗證預訓練配置
        if 'pretrain_config' not in config:
            config['pretrain_config'] = {'type': 'none'}
        
        pretrain_config = config['pretrain_config']
        if 'type' not in pretrain_config:
            pretrain_config['type'] = 'none'
        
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
            prefix = config.get('prefix', 'vessel_exp')
            
            aug_info = []
            aug_params = config.get('aug_params', {})
            if aug_params.get("use_horizontal_flip", False):
                aug_info.append("flip")
            if aug_params.get("use_affine", False):
                aug_info.append("affine")
            aug_name = "_".join(aug_info) if aug_info else "no_aug"
            
            exp_name = (f"{exp_date}_{prefix}_"
                       f"L1_{config['weight_l1']}_"
                       f"vessel_{config['weight_vessel']}_"
                       f"density_{config['weight_vessel_density']}_"
                       f"{config['epochs']}ep_{aug_name}")
            
            self.log_message(f"\n{'='*80}")
            self.log_message(f"開始實驗: {exp_name}")
            self.log_message(f"參數設定:")
            self.log_message(f"  - L1 權重: {config['weight_l1']}")
            self.log_message(f"  - Dice 權重: {config['weight_dice']}")
            self.log_message(f"  - Perceptual 權重: {config['weight_perceptual']}")
            self.log_message(f"  - Contour 權重: {config['weight_contour']}")
            self.log_message(f"  - Vessel 權重: {config['weight_vessel']}")
            self.log_message(f"  - Vessel Density 權重: {config['weight_vessel_density']}")
            self.log_message(f"  - Epochs: {config['epochs']}")
            self.log_message(f"  - 資料增強: {aug_name}")
            self.log_message(f"  - 預訓練類型: {config['pretrain_config']['type']}")
            if config['pretrain_config']['type'] == 'encoder_decoder':
                self.log_message(f"  - 編碼器: {config['pretrain_config'].get('encoder_name', 'N/A')}")
            self.log_message(f"{'='*80}")
            
            # 建立參數 - 確保所有參數都是正確的型別
            args = parse_args(
                weight_l1=float(config['weight_l1']),
                weight_dice=float(config['weight_dice']),
                weight_perceptual=float(config['weight_perceptual']),
                weight_contour=float(config['weight_contour']),
                weight_vessel=float(config['weight_vessel']),
                weight_vessel_density=float(config['weight_vessel_density']),
                epochs=int(config['epochs']),
                project_name=str(config.get('project_name', 'vessel_loss_experiments'))
            )
            
            # 執行訓練 - 添加錯誤處理
            try:
                metrics_stats = main_with_pretrain(
                    args=args,
                    aug_params=config['aug_params'],
                    pretrain_config=config['pretrain_config'],
                    data_date= 20250622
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
                
                # 損失權重參數
                'weight_l1': config['weight_l1'],
                'weight_dice': config['weight_dice'],
                'weight_perceptual': config['weight_perceptual'],
                'weight_contour': config['weight_contour'],
                'weight_vessel': config['weight_vessel'],
                'weight_vessel_density': config['weight_vessel_density'],
                
                # 訓練參數
                'epochs': config['epochs'],
                'augmentation': aug_name,
                'pretrain_type': config['pretrain_config']['type'],
                'encoder_name': config['pretrain_config'].get('encoder_name', 'N/A'),
                
                # 原有性能指標 - 安全地取得數值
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
                'avg_increase_trend_accuracy': self._safe_get_float(metrics_stats, 'avg_increase_trend_accuracy'),
                'std_increase_trend_accuracy': self._safe_get_float(metrics_stats, 'std_increase_trend_accuracy'),
                'avg_decrease_trend_accuracy': self._safe_get_float(metrics_stats, 'avg_decrease_trend_accuracy'),
                'std_decrease_trend_accuracy': self._safe_get_float(metrics_stats, 'std_decrease_trend_accuracy'),
                'avg_stable_trend_accuracy': self._safe_get_float(metrics_stats, 'avg_stable_trend_accuracy'),
                'std_stable_trend_accuracy': self._safe_get_float(metrics_stats, 'std_stable_trend_accuracy'),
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
            if result['avg_vessel_trend_accuracy'] is not None:
                self.log_message(f"平均血管密度變化趨勢預測準確率: {result['avg_vessel_trend_accuracy']:.4f} ± {result['std_vessel_trend_accuracy']:.4f}")
            if result['avg_vessel_density_correlation'] is not None:
                self.log_message(f"平均血管密度相關係數: {result['avg_vessel_density_correlation']:.4f} ± {result['std_vessel_density_correlation']:.4f}")
            if result['avg_combined_score'] is not None:
                self.log_message(f"平均組合分數: {result['avg_combined_score']:.4f} ± {result['std_combined_score']:.4f}")
            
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
                
                # 損失權重參數
                'weight_l1': config.get('weight_l1', None),
                'weight_dice': config.get('weight_dice', None),
                'weight_perceptual': config.get('weight_perceptual', None),
                'weight_contour': config.get('weight_contour', None),
                'weight_vessel': config.get('weight_vessel', None),
                'weight_vessel_density': config.get('weight_vessel_density', None),
                
                # 訓練參數
                'epochs': config.get('epochs', None),
                'augmentation': aug_name if 'aug_name' in locals() else 'unknown',
                'pretrain_type': config.get('pretrain_config', {}).get('type', 'unknown'),
                'encoder_name': config.get('pretrain_config', {}).get('encoder_name', 'N/A'),
                
                # 性能指標 (失敗時為 None)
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
                'avg_vessel_trend_accuracy': None,
                'std_vessel_trend_accuracy': None,
                'avg_increase_trend_accuracy': None,
                'std_increase_trend_accuracy': None,
                'avg_decrease_trend_accuracy': None,
                'std_decrease_trend_accuracy': None,
                'avg_stable_trend_accuracy': None,
                'std_stable_trend_accuracy': None,
                'avg_vessel_density_correlation': None,
                'std_vessel_density_correlation': None,
                'avg_combined_score': None,
                'std_combined_score': None,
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
        self.log_message(f"準備執行 {len(configs)} 個實驗")
        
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
        self.log_message(f"所有實驗執行完成!")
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
        
        self.log_message("\n實驗結果摘要:")
        self.log_message("-" * 120)
        
        # 建立 DataFrame 並排序
        results_df = pd.DataFrame(self.results)
        successful_results = results_df[results_df['status'] == 'success']
        
        if len(successful_results) > 0:
            # 按照 Dice 分數排序 (只處理非 None 的值)
            successful_results = successful_results.dropna(subset=['avg_test_dice'])
            if len(successful_results) > 0:
                successful_results = successful_results.sort_values('avg_test_dice', ascending=False)
            
            # 摘要欄位
            summary_columns = [
                'experiment_name', 'weight_vessel', 'weight_vessel_density', 
                'avg_test_dice', 'avg_test_psnr', 'avg_test_ssim', 'avg_test_contour_dice',
                'avg_vessel_density_correlation', 'avg_combined_score',
                'avg_vessel_trend_accuracy',
                'execution_time_hours'
            ]
            
            # 只選擇存在的欄位
            available_columns = [col for col in summary_columns if col in successful_results.columns]
            summary_df = successful_results[available_columns].round(4)
            self.log_message(summary_df.to_string(index=False))
            
            # 找出最佳結果
            if len(successful_results) > 0 and 'avg_test_dice' in successful_results.columns:
                best_dice_idx = successful_results['avg_test_dice'].idxmax()
                best_result = successful_results.loc[best_dice_idx]
                
                self.log_message(f"\n最佳結果 (最高 Dice):")
                self.log_message(f"實驗名稱: {best_result['experiment_name']}")
                self.log_message(f"Vessel 權重: {best_result['weight_vessel']}")
                self.log_message(f"Vessel Density 權重: {best_result['weight_vessel_density']}")
                
                # 安全地輸出結果
                if best_result['avg_test_dice'] is not None:
                    self.log_message(f"Dice: {best_result['avg_test_dice']:.4f} ± {best_result['std_test_dice']:.4f}")
                if best_result['avg_test_psnr'] is not None:
                    self.log_message(f"PSNR: {best_result['avg_test_psnr']:.4f} ± {best_result['std_test_psnr']:.4f}")
                if best_result['avg_test_ssim'] is not None:
                    self.log_message(f"SSIM: {best_result['avg_test_ssim']:.4f} ± {best_result['std_test_ssim']:.4f}")
                if best_result['avg_test_contour_dice'] is not None:
                    self.log_message(f"Contour Dice: {best_result['avg_test_contour_dice']:.4f} ± {best_result['std_test_contour_dice']:.4f}")
                
                # 血管密度變化相關指標
                if best_result.get('avg_vessel_density_correlation') is not None:
                    self.log_message(f"血管密度相關係數: {best_result['avg_vessel_density_correlation']:.4f} ± {best_result['std_vessel_density_correlation']:.4f}")
                if best_result.get('avg_combined_score') is not None:
                    self.log_message(f"組合分數: {best_result['avg_combined_score']:.4f} ± {best_result['std_combined_score']:.4f}")
                if best_result.get('avg_vessel_trend_accuracy') is not None:
                    self.log_message(f"血管密度變化趨勢預測準確率: {best_result['avg_vessel_trend_accuracy']:.4f} ± {best_result['std_vessel_trend_accuracy']:.4f}")
        
        # 顯示失敗的實驗
        failed_results = results_df[results_df['status'] == 'failed']
        if len(failed_results) > 0:
            self.log_message(f"\n失敗的實驗 ({len(failed_results)} 個):")
            for _, row in failed_results.iterrows():
                self.log_message(f"- {row['experiment_name']}: {row['error_message']}")


def create_vessel_loss_configs():
    """創建血管損失函數實驗配置 - 全部使用 ResNet50"""
    
    # 基礎配置 - 全部使用 ResNet50
    base_config = {
        'weight_l1': 100.0,
        'weight_dice': 0.0,
        'weight_perceptual': 0.0,
        'weight_contour': 0.0,
        'epochs': 400,
        'prefix': 'vessel_ablation_resnet50',
        'project_name': 'vessel_precision_ablation_study_3fold',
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
    # 實驗組 1: 只使用 L1 損失 (對照組)
    config1 = base_config.copy()
    config1.update({
        'weight_dice': 10.0,
        'weight_perceptual': 0.0,
        'weight_contour': 0.0,
        'weight_vessel': 0.0,
        'weight_vessel_density': 0.0,
    })
    configs.append(config1)
    
    # 實驗組 2: L1 + 血管結構損失
    config2 = base_config.copy()
    config2.update({
        'weight_dice': 10.0,
        'weight_perceptual': 10.0,
        'weight_contour': 0.0,
        'weight_vessel': 0.0,
        'weight_vessel_density': 0.0,
    })
    configs.append(config2)
    
    # 實驗組 3: L1 + 血管密度損失
    config3 = base_config.copy()
    config3.update({
        'weight_dice': 10.0,
        'weight_perceptual': 10.0,
        'weight_contour': 10.0,
        'weight_vessel': 0.0,
        'weight_vessel_density': 0.0,
    })
    configs.append(config3)
    
    # 實驗組 4: L1 + 血管結構 + 血管密度損失 (推薦組合)
    config4 = base_config.copy()
    config4.update({
        'weight_dice': 10.0,
        'weight_perceptual': 10.0,
        'weight_contour': 10.0,
        'weight_vessel': 10.0,
        'weight_vessel_density': 0.0,
    })
    configs.append(config4)
    
    # 實驗組 5: 不同權重組合 - 較低血管損失
    config5 = base_config.copy()
    config5.update({
        'weight_dice': 10.0,
        'weight_perceptual': 10.0,
        'weight_contour': 10.0,
        'weight_vessel': 10.0,
        'weight_vessel_density': 10.0,
    })
    configs.append(config5)
    
    # # 實驗組 1: 只使用 L1 損失 (對照組)
    # config1 = base_config.copy()
    # config1.update({
    #     'weight_vessel': 0.0,
    #     'weight_vessel_density': 0.0,
    # })
    # configs.append(config1)
    
    # # 實驗組 2: L1 + 血管結構損失
    # config2 = base_config.copy()
    # config2.update({
    #     'weight_vessel': 50.0,
    #     'weight_vessel_density': 0.0,
    # })
    # configs.append(config2)
    
    # # 實驗組 3: L1 + 血管密度損失
    # config3 = base_config.copy()
    # config3.update({
    #     'weight_vessel': 0.0,
    #     'weight_vessel_density': 25.0,
    # })
    # configs.append(config3)
    
    # # 實驗組 4: L1 + 血管結構 + 血管密度損失 (推薦組合)
    # config4 = base_config.copy()
    # config4.update({
    #     'weight_vessel': 50.0,
    #     'weight_vessel_density': 25.0,
    # })
    # configs.append(config4)
    
    # # 實驗組 5: 不同權重組合 - 較低血管損失
    # config5 = base_config.copy()
    # config5.update({
    #     'weight_vessel': 25.0,
    #     'weight_vessel_density': 12.5,
    # })
    # configs.append(config5)
    
    # # 實驗組 6: 不同權重組合 - 較高血管損失
    # config6 = base_config.copy()
    # config6.update({
    #     'weight_vessel': 75.0,
    #     'weight_vessel_density': 37.5,
    # })
    # configs.append(config6)
    
    # # 實驗組 7: 更高的血管損失權重
    # config7 = base_config.copy()
    # config7.update({
    #     'weight_vessel': 100.0,
    #     'weight_vessel_density': 50.0,
    # })
    # configs.append(config7)
    
    # # 實驗組 8: 無預訓練的對照組 (依然用 ResNet50 架構但不載入預訓練權重)
    # config8 = base_config.copy()
    # config8.update({
    #     'weight_vessel': 50.0,
    #     'weight_vessel_density': 25.0,
    #     'pretrain_config': {
    #         'type': 'none',
    #         'use_progressive_unfreezing': False,
    #     }
    # })
    # configs.append(config8)
    
    return configs


def create_weight_sweep_configs():
    """創建權重掃描實驗配置 (用於精細調參)"""
    
    base_config = {
        'weight_l1': 100.0,
        'weight_dice': 0.0,
        'weight_perceptual': 0.0,
        'weight_contour': 0.0,
        'epochs': 200,  # 更短的訓練時間用於掃描
        'prefix': 'vessel_sweep',
        'project_name': 'vessel_loss_weight_sweep',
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
    
    # 血管結構損失權重範圍
    vessel_weights = [0, 25, 50, 75, 100]
    # 血管密度損失權重範圍
    density_weights = [0, 12.5, 25, 37.5, 50]
    
    for vessel_w in vessel_weights:
        for density_w in density_weights:
            # 跳過兩個都為 0 的情況 (已在 ablation study 中包含)
            if vessel_w == 0 and density_w == 0:
                continue
                
            config = base_config.copy()
            config.update({
                'weight_vessel': vessel_w,
                'weight_vessel_density': density_w,
            })
            configs.append(config)
    
    return configs


def create_debug_configs():
    """創建除錯用的簡化配置"""
    
    base_config = {
        'weight_l1': 100.0,
        'weight_dice': 0.0,
        'weight_perceptual': 0.0,
        'weight_contour': 0.0,
        'epochs': 50,  # 很短的訓練時間用於除錯
        'prefix': 'debug_vessel',
        'project_name': 'debug_vessel_loss',
        'aug_params': {"use_horizontal_flip": False, "use_affine": False},  # 關閉資料增強
        'pretrain_config': {
            'type': 'none',  # 不使用預訓練，簡化模型
            'use_progressive_unfreezing': False,
        }
    }
    
    configs = []
    
    # 只測試幾個簡單的配置
    # 1. 基礎配置 (只有 L1)
    config1 = base_config.copy()
    config1.update({
        'weight_vessel': 0.0,
        'weight_vessel_density': 0.0,
    })
    configs.append(config1)
    
    # 2. 加入血管損失
    config2 = base_config.copy()
    config2.update({
        'weight_vessel': 10.0,  # 較小的權重
        'weight_vessel_density': 5.0,  # 較小的權重
    })
    configs.append(config2)
    
    return configs


def debug_tensor_conversion():
    """除錯 tensor 轉換問題的輔助函數"""
    print("除錯 tensor 轉換...")
    
    # 測試可能有問題的數據類型
    test_values = [
        1.0,
        "1.0",
        torch.tensor(1.0),
        torch.tensor([1.0]),
        None,
        {"value": 1.0}
    ]
    
    for i, value in enumerate(test_values):
        print(f"測試值 {i}: {value} (類型: {type(value)})")
        
        try:
            # 模擬您程式中可能的轉換
            if hasattr(value, 'to'):
                print(f"  - 有 .to() 方法")
                if hasattr(value, 'item'):
                    converted = value.item()
                    print(f"  - 轉換結果: {converted}")
                else:
                    print(f"  - 無 .item() 方法")
            else:
                print(f"  - 無 .to() 方法")
                if isinstance(value, str):
                    converted = float(value)
                    print(f"  - 字串轉換結果: {converted}")
                elif value is None:
                    print(f"  - None 值")
                else:
                    converted = float(value)
                    print(f"  - 直接轉換結果: {converted}")
        except Exception as e:
            print(f"  - 錯誤: {e}")


if __name__ == "__main__":
    # 首先執行除錯測試
    print("執行除錯測試...")
    debug_tensor_conversion()
    print("\n" + "="*50 + "\n")
    
    # 選擇實驗類型
    experiment_type = "ablation"  # 可選: "debug", "ablation", "sweep"
    
    if experiment_type == "debug":
        # 除錯實驗 - 使用簡化配置
        configs = create_debug_configs()
        experiment_name = "debug_vessel_loss"
        print("執行除錯實驗...")
    elif experiment_type == "ablation":
        # 消融研究實驗
        configs = create_vessel_loss_configs()
        experiment_name = "vessel_loss_ablation_study"
        print("執行消融研究實驗...")
    else:
        # 權重掃描實驗
        configs = create_weight_sweep_configs()
        experiment_name = "vessel_loss_weight_sweep"
        print("執行權重掃描實驗...")
    
    print(f"準備執行 {experiment_type} 實驗，共 {len(configs)} 個配置")
    
    # 創建實驗執行器
    runner = VesselLossExperimentRunner(
        experiment_name=experiment_name,
        base_dir="./vessel_loss_experiments"
    )
    
    # 執行實驗
    runner.run_experiments(configs, delay_hours=0)  # 立即開始
    
    print("所有實驗執行完成！請檢查結果檔案。")