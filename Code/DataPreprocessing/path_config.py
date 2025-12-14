"""
路徑配置類別
負責管理所有數據預處理相關的路徑設定
"""
import os
from pathlib import Path


class PathConfig:
    """
    管理數據預處理的路徑配置
    """
    
    def __init__(self, exp_date, data_date=None):
        """
        初始化路徑配置
        
        Args:
            exp_date: 實驗日期 (格式: YYYYMMDD)
            data_date: 資料日期 (格式: YYYYMMDD)，如果未提供則使用 exp_date
        """
        self.exp_date = exp_date
        self.data_date = data_date if data_date else exp_date
        
        # 設定基本參數
        self.disease = 'PCV'
        self.base_data_path = "../../Data/"
        self.label_folder = "20250504_all_labeled"
        
        # 計算所有路徑
        self._setup_paths()
    
    def _setup_paths(self):
        """設定所有路徑"""
        self.PATH = self.base_data_path
        self.FILE = f"{self.disease}_{self.exp_date}"
        self.PATH_BASE = f"{self.PATH}{self.disease}_{self.exp_date}"
        self.PATH_LABEL = f"{self.PATH}{self.label_folder}"
        self.PATH_IMAGE = f"{self.PATH}OCTA"
        self.KEEP_LIST_PATH = f"{self.PATH}{self.data_date}_keep_list.xlsx"
    
    def create_base_folder(self):
        """
        創建基本資料夾
        
        Returns:
            str: 創建的資料夾路徑
        """
        # 使用 pathlib 確保路徑格式正確
        folder_path = Path(self.PATH_BASE)
        folder_path.mkdir(parents=True, exist_ok=True)
        return str(folder_path)
    
    def get_all_paths(self):
        """
        取得所有路徑的字典
        
        Returns:
            dict: 包含所有路徑的字典
        """
        return {
            'exp_date': self.exp_date,
            'data_date': self.data_date,
            'disease': self.disease,
            'PATH': self.PATH,
            'FILE': self.FILE,
            'PATH_BASE': self.PATH_BASE,
            'PATH_LABEL': self.PATH_LABEL,
            'PATH_IMAGE': self.PATH_IMAGE,
            'KEEP_LIST_PATH': self.KEEP_LIST_PATH
        }
    
    def __repr__(self):
        """字串表示"""
        return f"PathConfig(exp_date='{self.exp_date}', data_date='{self.data_date}')"
