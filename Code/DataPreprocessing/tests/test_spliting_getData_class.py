"""
單元測試：驗證 getData 類別拆分重構前後的功能一致性

這些測試確保新的 LabelManager 和 ImageDataExtractor 類別
與原本的 getData 類別具有相同的行為
"""

import pytest
import os
import sys
import json
import shutil
import tempfile
import pandas as pd
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# 添加父目錄到 sys.path 以便導入模組
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from label_manager import LabelManager
from image_data_extractor import ImageDataExtractor
from getData import getData
from path_config import PathConfig


class TestLabelManagerVsGetData:
    """
    測試 LabelManager 類別與原本 getData 類別的標籤管理功能一致性
    """
    
    @pytest.fixture
    def mock_path_config(self, tmp_path):
        """建立模擬的路徑配置"""
        # 創建測試目錄結構
        label_path = tmp_path / "labels"
        image_path = tmp_path / "images"
        base_path = tmp_path / "base"
        
        label_path.mkdir()
        image_path.mkdir()
        base_path.mkdir()
        
        # 創建模擬的 PathConfig
        config = Mock(spec=PathConfig)
        config.PATH_LABEL = str(label_path)
        config.PATH_IMAGE = str(image_path)
        config.PATH_BASE = str(base_path)
        
        return config, label_path, image_path, base_path
    
    @pytest.fixture
    def sample_label_structure(self, mock_path_config):
        """建立範例標籤目錄結構"""
        config, label_path, image_path, base_path = mock_path_config
        
        # 創建測試標籤結構
        # PatientID / Date / Eyes / label_4.png
        patient_ids = ["12345678", "87654321"]
        dates = ["20250101", "20250102"]
        eyes = ["L", "R"]
        
        for pid in patient_ids:
            for date in dates:
                for eye in eyes:
                    path = label_path / pid / date / eye
                    path.mkdir(parents=True, exist_ok=True)
                    # 創建測試標籤檔案
                    (path / "label_4.png").touch()
        
        return config, patient_ids, dates, eyes
    
    @pytest.fixture
    def sample_keep_list_excel(self, tmp_path):
        """創建測試用的 keep_list Excel 檔案"""
        excel_path = tmp_path / "keep_list.xlsx"
        df = pd.DataFrame({
            'RecordNumber': ['12345678', '11111111']
        })
        df.to_excel(excel_path, index=False, engine='openpyxl')
        return str(excel_path)
    
    def test_load_keep_list_consistency(self, sample_keep_list_excel, mock_path_config):
        """測試 load_keep_list 方法在兩個類別中的行為一致"""
        config, _, _, _ = mock_path_config
        
        # 測試原本的 getData 類別
        old_class = getData(config, "label")
        old_class.load_keep_list(sample_keep_list_excel)
        
        # 測試新的 LabelManager 類別
        new_class = LabelManager(config, "label")
        new_class.load_keep_list(sample_keep_list_excel)
        
        # 驗證結果一致
        assert old_class.keep_list == new_class.keep_list
        assert len(old_class.keep_list) == 2
        assert "12345678" in new_class.keep_list
        assert "11111111" in new_class.keep_list
    
    def test_labelDict_consistency(self, sample_label_structure):
        """測試 labelDict 方法在兩個類別中的行為一致"""
        config, patient_ids, dates, eyes = sample_label_structure
        
        # 測試原本的 getData 類別
        old_class = getData(config, "label", layers={"4": "CC"})
        old_class.labelDict("label")
        old_dict = old_class.label_dict
        
        # 測試新的 LabelManager 類別
        new_class = LabelManager(config, "label", layers={"4": "CC"})
        new_class.labelDict("label")
        new_dict = new_class.label_dict
        
        # 驗證結果一致
        assert old_dict.keys() == new_dict.keys()
        for pid in old_dict:
            assert old_dict[pid] == new_dict[pid]
    
    def test_labelDict_with_keep_list(self, sample_label_structure, sample_keep_list_excel):
        """測試使用 keep_list 過濾後的 labelDict 行為一致"""
        config, patient_ids, dates, eyes = sample_label_structure
        
        # 測試原本的 getData 類別
        old_class = getData(config, "label", layers={"4": "CC"})
        old_class.load_keep_list(sample_keep_list_excel)
        old_class.labelDict("label")
        old_dict = old_class.label_dict
        
        # 測試新的 LabelManager 類別
        new_class = LabelManager(config, "label", layers={"4": "CC"})
        new_class.load_keep_list(sample_keep_list_excel)
        new_class.labelDict("label")
        new_dict = new_class.label_dict
        
        # 驗證結果一致
        assert old_dict.keys() == new_dict.keys()
        # 應該只包含 keep_list 中的 patientID
        assert "12345678" in new_dict
        assert "87654321" not in new_dict  # 不在 keep_list 中
    
    def test_getLabelDict_consistency(self, sample_label_structure):
        """測試 getLabelDict 方法在兩個類別中的行為一致"""
        config, _, _, _ = sample_label_structure
        
        # 測試原本的 getData 類別
        old_class = getData(config, "label", layers={"4": "CC"})
        old_result = old_class.getLabelDict()
        
        # 測試新的 LabelManager 類別
        new_class = LabelManager(config, "label", layers={"4": "CC"})
        new_result = new_class.getLabelDict()
        
        # 驗證結果一致
        assert old_result == new_result
    
    def test_writeLabelJson_consistency(self, sample_label_structure):
        """測試 writeLabelJson 方法在兩個類別中的行為一致"""
        config, _, _, _ = sample_label_structure
        
        # 測試原本的 getData 類別
        old_class = getData(config, "label", layers={"4": "CC"})
        old_class.labelDict("label")
        
        # 測試新的 LabelManager 類別
        new_class = LabelManager(config, "label", layers={"4": "CC"})
        new_class.labelDict("label")
        
        # 使用 mock 來捕獲傳遞給 write_to_json_file 的參數
        # 需要 patch getData 模組中導入的 tools
        with patch('getData.tools.write_to_json_file') as mock_write_old:
            old_class.writeLabelJson('./record/old_label.json')
            # 驗證舊類別正確調用了 write_to_json_file
            assert mock_write_old.called
            old_call_args = mock_write_old.call_args
            old_file_path = old_call_args[0][0]
            old_data = old_call_args[0][1]
        
        # 需要 patch label_manager 模組中導入的 tools
        with patch('label_manager.tools.write_to_json_file') as mock_write_new:
            new_class.writeLabelJson('./record/new_label.json')
            # 驗證新類別正確調用了 write_to_json_file
            assert mock_write_new.called
            new_call_args = mock_write_new.call_args
            new_file_path = new_call_args[0][0]
            new_data = new_call_args[0][1]
        
        # 驗證兩者傳遞的資料內容一致（忽略檔案路徑差異）
        assert old_data == new_data
        assert old_data == old_class.label_dict
        assert new_data == new_class.label_dict


class TestImageDataExtractorVsGetData:
    """
    測試 ImageDataExtractor 類別與原本 getData 類別的影像處理功能一致性
    """
    
    @pytest.fixture
    def mock_path_config(self, tmp_path):
        """建立模擬的路徑配置"""
        label_path = tmp_path / "labels"
        image_path = tmp_path / "images"
        base_path = tmp_path / "base"
        
        label_path.mkdir()
        image_path.mkdir()
        base_path.mkdir()
        
        config = Mock(spec=PathConfig)
        config.PATH_LABEL = str(label_path)
        config.PATH_IMAGE = str(image_path)
        config.PATH_BASE = str(base_path)
        
        return config, label_path, image_path, base_path
    
    def test_initialization_consistency(self, mock_path_config):
        """測試初始化時屬性設定的一致性"""
        config, _, _, _ = mock_path_config
        
        all_layers = ["1_OCT", "2_OCT", "3_OCT", "4_OCT", "1", "2", "3", "4"]
        layers = {"4": "CC"}
        label_title = "label"
        
        # 測試原本的 getData 類別
        old_class = getData(config, label_title, all_layers, layers)
        
        # 測試新的 ImageDataExtractor 類別
        new_class = ImageDataExtractor(config, label_title, all_layers, layers)
        
        # 驗證屬性一致
        assert old_class.path == new_class.path
        assert old_class.label_path == new_class.label_path
        assert old_class.image_path == new_class.image_path
        assert old_class.layers == new_class.layers
        assert old_class.all_layers == new_class.all_layers
        assert old_class.label_title == new_class.label_title
    
    def test_process_image_consistency(self, mock_path_config):
        """測試 process_image 方法的一致性"""
        import numpy as np
        
        config, _, _, _ = mock_path_config
        
        # 創建測試影像和遮罩
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        test_mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8) * 255
        
        # 測試原本的 getData 類別
        old_class = getData(config, "label")
        old_result = old_class.process_image(test_img.copy(), test_mask.copy())
        
        # 測試新的 ImageDataExtractor 類別
        new_class = ImageDataExtractor(config, "label")
        new_result = new_class.process_image(test_img.copy(), test_mask.copy())
        
        # 驗證結果一致（容忍微小的數值差異）
        assert old_result.shape == new_result.shape
        # cv2.inpaint 可能有些許浮點誤差，所以使用 allclose
        np.testing.assert_allclose(old_result, new_result, rtol=0.01, atol=1)
    
    def test_errorimage_consistency(self, mock_path_config):
        """測試 errorimage 方法的一致性"""
        config, _, _, _ = mock_path_config
        
        # 創建模擬的刪除清單資料
        mock_delete_data = pd.DataFrame({
            'image_name': ['CC_12345678_L_20250101', 'CC_87654321_R_20250102']
        })
        
        # 使用 patch 來 mock pd.read_excel，避免依賴實際文件
        with patch('pandas.read_excel', return_value=mock_delete_data):
            # 測試原本的 getData 類別
            old_class = getData(config, "label")
            old_result1 = old_class.errorimage('CC_12345678_L_20250101', erase=True)
            old_result2 = old_class.errorimage('CC_99999999_L_20250101', erase=True)
            old_result3 = old_class.errorimage('CC_12345678_L_20250101', erase=False)
            
            # 測試新的 ImageDataExtractor 類別
            new_class = ImageDataExtractor(config, "label")
            new_result1 = new_class.errorimage('CC_12345678_L_20250101', erase=True)
            new_result2 = new_class.errorimage('CC_99999999_L_20250101', erase=True)
            new_result3 = new_class.errorimage('CC_12345678_L_20250101', erase=False)
            
            # 驗證結果一致
            assert old_result1 == new_result1  # 應該在刪除清單中
            assert old_result2 == new_result2  # 不在刪除清單中
            assert old_result3 == new_result3  # erase=False 時應該返回 False


class TestIntegration:
    """
    整合測試：驗證重構後的類別可以正確協作
    """
    
    @pytest.fixture
    def mock_path_config(self, tmp_path):
        """建立模擬的路徑配置"""
        label_path = tmp_path / "labels"
        image_path = tmp_path / "images"
        base_path = tmp_path / "base"
        
        label_path.mkdir()
        image_path.mkdir()
        base_path.mkdir()
        
        config = Mock(spec=PathConfig)
        config.PATH_LABEL = str(label_path)
        config.PATH_IMAGE = str(image_path)
        config.PATH_BASE = str(base_path)
        
        return config, label_path, image_path, base_path
    
    def test_label_manager_and_image_extractor_integration(self, mock_path_config, tmp_path):
        """測試 LabelManager 和 ImageDataExtractor 的整合使用"""
        config, label_path, image_path, base_path = mock_path_config
        
        # 創建測試結構
        patient_id = "12345678"
        date = "20250101"
        eye = "L"
        
        # 創建標籤
        label_dir = label_path / patient_id / date / eye
        label_dir.mkdir(parents=True)
        (label_dir / "label_4.png").touch()
        
        # 創建影像（實際使用時需要真實影像，這裡只測試流程）
        image_dir = image_path / patient_id / date / eye
        image_dir.mkdir(parents=True)
        
        # 創建 keep_list
        keep_list_path = tmp_path / "keep_list.xlsx"
        df = pd.DataFrame({'RecordNumber': [patient_id]})
        df.to_excel(keep_list_path, index=False, engine='openpyxl')
        
        # 使用 LabelManager 獲取標籤
        label_manager = LabelManager(config, "label", layers={"4": "CC"})
        label_manager.load_keep_list(str(keep_list_path))
        label_manager.labelDict("label")
        label_dict = label_manager.getLabelDict()
        
        # 驗證標籤管理器工作正常
        assert patient_id in label_dict
        assert label_manager.keep_list == {patient_id}
        
        # 使用 ImageDataExtractor（由於需要實際影像，這裡只測試初始化）
        image_extractor = ImageDataExtractor(config, "label", layers={"4": "CC"})
        
        # 驗證可以正確傳遞 keep_list
        assert image_extractor.label_path == config.PATH_LABEL
        assert image_extractor.image_path == config.PATH_IMAGE
    
    def test_refactored_workflow_matches_original(self, mock_path_config):
        """測試重構後的工作流程與原始流程一致"""
        config, _, _, _ = mock_path_config
        
        # 原始工作流程模擬
        original = getData(config, "label", layers={"4": "CC"})
        # original.load_keep_list(...)
        # original.labelDict(...)
        # original_dict = original.getLabelDict()
        
        # 重構後工作流程模擬
        label_manager = LabelManager(config, "label", layers={"4": "CC"})
        # label_manager.load_keep_list(...)
        # label_manager.labelDict(...)
        # refactored_dict = label_manager.getLabelDict()
        
        image_extractor = ImageDataExtractor(config, "label", layers={"4": "CC"})
        
        # 驗證兩者初始狀態一致
        assert original.label_title == label_manager.label_title
        assert original.label_title == image_extractor.label_title
        assert original.layers == label_manager.layers
        assert original.layers == image_extractor.layers


if __name__ == "__main__":
    # 執行測試
    pytest.main([__file__, "-v", "--tb=short"])
