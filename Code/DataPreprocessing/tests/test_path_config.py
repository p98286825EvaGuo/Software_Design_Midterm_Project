"""
PathConfig 類別的單元測試
"""
import pytest
import sys
from pathlib import Path

# 將父目錄加入路徑以便導入模組
sys.path.insert(0, str(Path(__file__).parent.parent))

from path_config import PathConfig


class TestPathConfig:
    """測試 PathConfig 類別"""
    
    def test_init_with_same_dates(self):
        """測試使用相同日期初始化"""
        config = PathConfig('20250602')
        
        assert config.exp_date == '20250602'
        assert config.data_date == '20250602'
        assert config.disease == 'PCV'
    
    def test_init_with_different_dates(self):
        """測試使用不同日期初始化"""
        config = PathConfig('20250602', '20250601')
        
        assert config.exp_date == '20250602'
        assert config.data_date == '20250601'
    
    def test_path_generation(self):
        """測試路徑生成是否正確"""
        config = PathConfig('20250602')
        
        assert config.FILE == 'PCV_20250602'
        assert config.PATH_BASE == '../../Data/PCV_20250602'
        assert config.PATH_LABEL == '../../Data/20250504_all_labeled'
        assert config.PATH_IMAGE == '../../Data/OCTA'
        assert config.KEEP_LIST_PATH == '../../Data/20250602_keep_list.xlsx'
    
    def test_path_generation_with_different_data_date(self):
        """測試使用不同 data_date 時 KEEP_LIST_PATH 是否正確"""
        config = PathConfig('20250602', '20250601')
        
        assert config.KEEP_LIST_PATH == '../../Data/20250601_keep_list.xlsx'
        assert config.PATH_BASE == '../../Data/PCV_20250602'
    
    def test_get_all_paths(self):
        """測試取得所有路徑字典"""
        config = PathConfig('20250602')
        paths = config.get_all_paths()
        
        assert isinstance(paths, dict)
        assert 'exp_date' in paths
        assert 'PATH_BASE' in paths
        assert 'FILE' in paths
        assert paths['exp_date'] == '20250602'
    
    def test_repr(self):
        """測試字串表示"""
        config = PathConfig('20250602', '20250601')
        repr_str = repr(config)
        
        assert 'PathConfig' in repr_str
        assert '20250602' in repr_str
        assert '20250601' in repr_str
    
    @pytest.mark.parametrize("exp_date,expected_file", [
        ('20250602', 'PCV_20250602'),
        ('20250101', 'PCV_20250101'),
        ('20251231', 'PCV_20251231'),
    ])
    def test_file_naming_pattern(self, exp_date, expected_file):
        """測試不同日期的檔案命名模式"""
        config = PathConfig(exp_date)
        assert config.FILE == expected_file
    
    def test_create_base_folder(self, tmp_path, monkeypatch):
        """測試創建資料夾功能"""
        # 使用臨時目錄進行測試
        temp_data = tmp_path / "Data"
        
        config = PathConfig('20250602')
        # 修改 PATH_BASE 為臨時路徑
        config.PATH_BASE = str(temp_data / "PCV_20250602")
        
        result = config.create_base_folder()
        
        assert Path(result).exists()
        assert Path(result).is_dir()
