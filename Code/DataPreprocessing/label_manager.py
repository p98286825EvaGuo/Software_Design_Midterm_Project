import pathlib as pl
import pandas as pd
from path_config import PathConfig
import tools.tools as tools


class LabelManager:
    """
    標籤管理器
    負責管理和查詢標籤資料，包括載入保留名單、收集標籤資訊、存取標籤字典等功能
    """
    
    def __init__(
            self, 
            path_config: PathConfig, 
            label_title, 
            layers={"4": "CC"}):
        """
        初始化標籤管理器
        
        Args:
            path_config: 路徑配置物件
            label_title: 標籤檔案的標題前綴
            layers: 層級對應字典，預設為 {"4": "CC"}
        """
        self.path_config = path_config
        self.label_path = path_config.PATH_LABEL
        self.layers = layers
        self.label_title = label_title
        self.label_dict = dict()
        self.keep_list = None
        
    def load_keep_list(self, file_path):
        """
        讀取 Excel 檔案中需要保留的 patientID 列表
        
        Args:
            file_path: Excel 檔案路徑
        """
        try:
            df = pd.read_excel(file_path, dtype=str, engine='openpyxl')
            # 假設 Excel 中的欄位名稱為 'RecordNumber'
            if 'RecordNumber' in df.columns:
                self.keep_list = set(df['RecordNumber'].tolist())
                print(f"已載入 {len(self.keep_list)} 個需要保留的 patientID")
            else:
                print(f"警告：在 {file_path} 中找不到 'RecordNumber' 欄位")
                self.keep_list = set()
        except Exception as e:
            print(f"讀取 keep_list 時發生錯誤: {e}")
            self.keep_list = set()

    def labelDict(self, mask_name="label"):
        """
        收集標籤資料，建立標籤字典
        
        Args:
            mask_name: 遮罩檔案名稱前綴，預設為 "label"
        """
        self.label_dict = dict()  
        for patientID in pl.Path(self.label_path).iterdir():
            # 如果設定了 keep_list，且該 patientID 不在 keep_list 中，則跳過
            # 也就是只處理 keep_list 裡面有紀錄的 patientID
            if self.keep_list is not None and patientID.name not in self.keep_list:
                continue
                
            patient_dict = dict()
            for date in patientID.iterdir():
                date_dict = dict()
                for eyes in date.iterdir():
                    eyes_list = list()
                    for label in eyes.iterdir():
                        for layer in self.layers.keys():
                            if label.stem == mask_name + '_' + layer:
                                eyes_list.append(layer)
                    if eyes_list:
                        date_dict[eyes.name] = eyes_list
                if date_dict:
                    patient_dict[date.name] = date_dict
            if patient_dict:
                self.label_dict[patientID.name] = patient_dict
    
    def getLabelDict(self):
        """
        獲取標籤字典，如果尚未建立則先建立
        
        Returns:
            dict: 標籤字典
        """
        if self.label_dict:
            return self.label_dict
        else:
            self.labelDict()
            return self.label_dict

    def writeLabelJson(self, file='./record/label_dict.json'):
        """
        將標籤字典寫入 JSON 檔案
        
        Args:
            file: JSON 檔案路徑，預設為 './record/label_dict.json'
        """
        tools.write_to_json_file(file, self.label_dict)
