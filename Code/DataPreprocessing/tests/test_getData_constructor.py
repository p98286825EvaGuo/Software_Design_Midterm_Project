"""
單元測試：測試 getData 類別重構後的功能
測試使用 PathConfig 物件作為參數的正確性
使用 pytest 框架
"""
import pytest
import sys
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, create_autospec
import tempfile
import shutil

# 添加父目錄到路徑以便導入模組
# 需要將 DataPreprocessing 目錄添加到 sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Mock tools.tools 模組以避免導入錯誤
sys.modules['tools.tools'] = MagicMock()

from getData import getData
from path_config import PathConfig


# Fixtures
@pytest.fixture
def test_dir():
    """創建臨時測試目錄"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # 測試後清理
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


@pytest.fixture
def path_config(test_dir):
    """創建測試用的 PathConfig 實例"""
    exp_date = '20250602'
    data_date = '20250602'
    config = PathConfig(exp_date=exp_date, data_date=data_date)
    # 修改路徑指向臨時目錄
    config.base_data_path = test_dir + "/"
    config._setup_paths()
    return config


# 測試 getData 重構後的基本功能
class TestGetDataRefactored:
    """測試重構後的 getData 類別"""
    
    def test_init_with_path_config(self, path_config):
        """測試使用 PathConfig 初始化 getData 物件"""
        # Arrange
        label_title = "label"
        
        # Act
        data = getData(path_config, label_title)
        
        # Assert
        assert data is not None
        assert data.path_config == path_config
        assert data.path == path_config.PATH_BASE
        assert data.label_path == path_config.PATH_LABEL
        assert data.image_path == path_config.PATH_IMAGE
        assert data.label_title == label_title
        
    def test_init_stores_path_config_reference(self, path_config):
        """測試 __init__ 方法正確儲存 PathConfig 參考"""
        # Arrange
        label_title = "test_label"
        
        # Act
        data = getData(path_config, label_title)
        
        # Assert
        assert isinstance(data.path_config, PathConfig)
        assert data.path_config.exp_date == '20250602'
        assert data.path_config.data_date == '20250602'
        
    def test_init_sets_correct_paths_from_config(self, path_config):
        """測試從 PathConfig 正確提取路徑"""
        # Arrange
        label_title = "label"
        
        # Act
        data = getData(path_config, label_title)
        
        # Assert
        assert data.path == path_config.PATH_BASE
        assert data.label_path == path_config.PATH_LABEL
        assert data.image_path == path_config.PATH_IMAGE
        
    def test_init_with_default_layers(self, path_config):
        """測試使用預設 layers 參數"""
        # Act
        data = getData(path_config, "label")
        
        # Assert
        assert data.layers == {"4": "CC"}
        assert len(data.all_layers) == 8
        assert "1_OCT" in data.all_layers
        assert "4" in data.all_layers
        
    def test_init_with_custom_layers(self, path_config):
        """測試使用自訂 layers 參數"""
        # Arrange
        custom_layers = {"1": "SCP", "2": "DCP", "3": "OR", "4": "CC"}
        custom_all_layers = ["1", "2", "3", "4"]
        
        # Act
        data = getData(path_config, "label", 
                      all_layers=custom_all_layers, 
                      layers=custom_layers)
        
        # Assert
        assert data.layers == custom_layers
        assert data.all_layers == custom_all_layers
        
    def test_init_initializes_empty_collections(self, path_config):
        """測試 __init__ 初始化空的集合"""
        # Act
        data = getData(path_config, "label")
        
        # Assert
        assert isinstance(data.dataframe, list)
        assert len(data.dataframe) == 0
        assert isinstance(data.label_dict, dict)
        assert len(data.label_dict) == 0
        assert data.keep_list is None
        
    def test_init_type_annotation(self, path_config):
        """測試 PathConfig 型別註解"""
        # Act & Assert - 應該不會拋出異常
        data = getData(path_config, "label")
        assert data is not None
            
    def test_path_config_integration(self, path_config):
        """測試 PathConfig 與 getData 的整合"""
        # Arrange
        label_title = "label"
        
        # Act
        data = getData(path_config, label_title)
        
        # Assert - 確保所有路徑都來自同一個 PathConfig
        assert data.path.startswith(path_config.PATH)
        assert data.label_path.startswith(path_config.PATH)
        assert data.image_path.startswith(path_config.PATH)
        
    @patch('getData.pd.read_excel')
    def test_load_keep_list_with_path_config(self, mock_read_excel, path_config):
        """測試使用 PathConfig 的 KEEP_LIST_PATH"""
        # Arrange
        mock_df = MagicMock()
        mock_df.columns = ['RecordNumber']
        # 正確設置 __getitem__ 返回的 Series 的 tolist 方法
        mock_series = MagicMock()
        mock_series.tolist.return_value = ['12345', '67890']
        mock_df.__getitem__.return_value = mock_series
        mock_read_excel.return_value = mock_df
        
        data = getData(path_config, "label")
        
        # Act
        data.load_keep_list(path_config.KEEP_LIST_PATH)
        
        # Assert
        assert data.keep_list is not None
        assert len(data.keep_list) == 2
        mock_read_excel.assert_called_once_with(
            path_config.KEEP_LIST_PATH, 
            dtype=str, 
            engine='openpyxl'
        )
        
    def test_multiple_instances_independent(self):
        """測試多個 getData 實例互相獨立"""
        # Arrange
        path_config1 = PathConfig(exp_date='20250601', data_date='20250601')
        path_config2 = PathConfig(exp_date='20250602', data_date='20250602')
        
        # Act
        data1 = getData(path_config1, "label1")
        data2 = getData(path_config2, "label2")
        
        # Assert
        assert data1.path != data2.path
        assert data1.label_title != data2.label_title
        assert data1.label_title == "label1"
        assert data2.label_title == "label2"


class TestGetDataBackwardCompatibility:
    """測試重構後的向後兼容性"""
    
    def test_existing_methods_still_work(self, path_config):
        """測試現有方法仍然可以正常運作"""
        # Arrange
        data = getData(path_config, "label")
        
        # Assert - 確保現有方法存在且可調用
        assert hasattr(data, 'labelDict')
        assert hasattr(data, 'getLabelDict')
        assert hasattr(data, 'writeLabelJson')
        assert hasattr(data, 'load_keep_list')
        assert hasattr(data, 'health')
        assert hasattr(data, 'getData')
        
    def test_attributes_accessible(self, path_config):
        """測試所有屬性都可以訪問"""
        # Arrange
        data = getData(path_config, "label")
        
        # Act & Assert
        _ = data.path
        _ = data.label_path
        _ = data.image_path
        _ = data.layers
        _ = data.all_layers
        _ = data.label_title
        _ = data.dataframe
        _ = data.label_dict
        _ = data.keep_list
        _ = data.path_config
        # 如果沒有拋出異常，測試通過
        assert True


class TestPathConfigUsage:
    """測試 PathConfig 的實際使用情境"""
    
    def test_path_config_disease_setting(self):
        """測試 PathConfig 的 disease 設定"""
        # Arrange
        path_config = PathConfig(exp_date='20250602')
        
        # Act
        data = getData(path_config, "label")
        
        # Assert
        assert path_config.disease in data.path
        
    def test_path_config_date_format(self):
        """測試 PathConfig 的日期格式"""
        # Arrange
        exp_date = '20250602'
        path_config = PathConfig(exp_date=exp_date)
        
        # Act
        data = getData(path_config, "label")
        
        # Assert
        assert exp_date in data.path
        
    def test_path_config_creates_consistent_paths(self):
        """測試 PathConfig 創建一致的路徑"""
        # Arrange
        path_config = PathConfig(exp_date='20250602', data_date='20250602')
        
        # Act
        data1 = getData(path_config, "label")
        data2 = getData(path_config, "label")
        
        # Assert - 使用相同的 PathConfig 應該得到相同的路徑
        assert data1.path == data2.path
        assert data1.label_path == data2.label_path
        assert data1.image_path == data2.image_path


if __name__ == '__main__':
    # 使用 pytest 執行測試
    pytest.main([__file__, '-v', '--tb=short'])
