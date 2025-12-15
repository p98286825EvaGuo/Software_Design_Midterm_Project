import cv2
import shutil
import pathlib as pl
import numpy as np
import pandas as pd
import os
from inpaint import inpaint
import json
import matplotlib.pyplot as plt
import datetime
from path_config import PathConfig

import tools.tools as tools
class getData():
    def __init__(
            self, 
            path_config: PathConfig, 
            label_title, 
            all_layers = ["1_OCT", "2_OCT", "3_OCT", "4_OCT", "1", "2", "3", "4"], 
            layers = {"4":"CC"}):
        self.path_config = path_config
        self.path = path_config.PATH_BASE
        self.label_path = path_config.PATH_LABEL
        self.image_path = path_config.PATH_IMAGE
        self.layers = layers
        self.all_layers = all_layers
        self.label_title = label_title
        self.dataframe = list()
        self.label_dict = dict()
        self.keep_list = None
        
    # 讀取需要保留的 patientID 列表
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

    # collect the label data
    def labelDict(self, mask_name = "label"):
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
                            if label.stem == mask_name + '_'+ layer:
                                eyes_list.append(layer)
                    if eyes_list:
                        date_dict[eyes.name] = eyes_list
                if date_dict:
                    patient_dict[date.name] = date_dict
            if patient_dict:
                self.label_dict[patientID.name] = patient_dict
    
    # get the label dictionary
    def getLabelDict(self):
        if self.label_dict:
            return self.label_dict
        else:
            self.labelDict()
            return self.label_dict

    def writeLabelJson(self, file= './record/label_dict.json'):
        tools.write_to_json_file(file, self.label_dict)

    def health(self, disease_file):
        # read json file
        disease = json.load(open(disease_file))
        dictionary = {"L" :"OS" , "R" : "OD"}

        self.health_dict = dict()  
        for patientID in pl.Path(self.image_path).iterdir():
            # 如果設定了 keep_list，且該 patientID 不在 keep_list 中，則跳過
            if self.keep_list is not None and patientID.name not in self.keep_list:
                continue
                
            patient_dict = dict()
            for date in patientID.iterdir():
                date_dict = dict()
                if  os.path.isdir(date) == False:
                    continue
                for eyes in date.iterdir():
                    eyes_list = list()
                    if patientID.name in disease:
                        if dictionary[eyes.name] in disease[patientID.name]:
                            continue
                    if os.path.isdir(eyes) == False:
                        continue
                    for image in eyes.iterdir():
                        if image.suffix == '.png':
                            eyes_list.append(image.stem)
                    # eyes_list the same as the all_layers
                    if len(eyes_list) == len(self.all_layers):
                        date_dict[eyes.name] = eyes_list
                if date_dict:
                    patient_dict[date.name] = date_dict
            if patient_dict:
                self.health_dict[patientID.name] = patient_dict

        return self.health_dict

    def denoise_image(self, patientID, date, eyes):
        img_scp = cv2.imread(os.path.join(self.image_path, patientID, date, eyes, '1' + '.png'))
        img_scp = cv2.normalize(img_scp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        img_dcp = cv2.imread(os.path.join(self.image_path, patientID, date, eyes, '2' + '.png'))
        img_dcp = cv2.normalize(img_dcp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        img_or = cv2.imread(os.path.join(self.image_path, patientID, date, eyes, '3' + '.png'))
        img_or = cv2.normalize(img_or, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        img_cc = cv2.imread(os.path.join(self.image_path, patientID, date, eyes, '4' + '.png'))
        img_cc = cv2.normalize(img_cc, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

        if img_scp is None or img_dcp is None:
            return None
        
        mask = np.zeros_like(img_scp)
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        for i in range(img_scp.shape[0]):
            for j in range(img_scp.shape[1]):
                if np.array_equal(img_scp[i][j], img_dcp[i][j]) and not np.array_equal(img_dcp[i][j] , img_or[i][j]) and not np.array_equal(img_dcp[i][j] , img_cc[i][j]):
                    mask[i][j] = 255
        return mask

    def process_image(self, img, mask):
        # remove the unnecessary Information
        img = cv2.resize(img, (304, 304))
        mask = cv2.resize(mask, (304, 304))
        dst = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
        return dst

    # copy the image and label to the output path
    def getData(self, label_dict, output_path, type, toinpaint=True, copy_image=True, copy_label=True, erase=True, clean=True):
        if toinpaint:
            preprocess = inpaint(self.path)
        if not label_dict:
            if type == 'disease':
                label_dict = self.label_dict
            elif type == 'health':
                label_dict = self.health_dict
                
        layers = [value for value in self.layers.values()]
        # layers.append('ALL')
        folder_list = ['images', 'masks']
        for layer_name in layers:
            for folder in folder_list:
                tools.makefolder(output_path + '/' + layer_name + '/' + folder)
        self.dataframe.clear()
        for lay in self.all_layers:
            tools.makefolder( output_path + '/ALL/' + lay )

        for patientID in label_dict:
            # 如果設定了 keep_list，且該 patientID 不在 keep_list 中，則跳過
            if self.keep_list is not None and patientID not in self.keep_list:
                continue
                
            for date in label_dict[patientID]:
                for eyes in label_dict[patientID][date]:
                    new_image_name = patientID + '_' + eyes + '_' + date

                    if not self.errorimage('CC_' + new_image_name, erase):  # and not self.errorimage('OR_'+new_image_name) 刪除錯誤圖片
                        mask = None
                        mask = np.zeros((304, 304), dtype=np.uint8)
                        if clean:
                            mask = self.denoise_image(patientID, date, eyes)

                        for lay in self.all_layers:
                            for image in pl.Path(os.path.join(self.image_path, patientID, date, eyes)).iterdir():
                                if image.stem == lay and image.suffix == '.png':
                                    if '_OCT' not in lay and toinpaint:  # inpaint
                                        save_image = preprocess.extraneous_information(str(image))
                                        x, y, h, w = preprocess.get_points()
                                        mask[y:y + h, x:x + w] = 0
                                    else:
                                        save_image = cv2.imread(os.path.join(self.image_path, patientID, date, eyes, lay + '.png'))

                                    if save_image is None:
                                        continue

                                    save_image = cv2.resize(save_image, (304, 304))
                                    
                                    if clean and mask is not None:
                                        save_image = self.process_image(save_image, mask)
                                    else:
                                        save_image = cv2.resize(save_image, (304, 304))
                                    save_image = cv2.normalize(save_image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

                                    cv2.imwrite(output_path + '/ALL/' + lay + '/' + new_image_name + '.png', save_image)
                                    
                                    if copy_image:
                                        if type == 'health':
                                            if image.stem == '3':
                                                cv2.imwrite(output_path + '/OR/images/' + 'OR_' + new_image_name + '.png', save_image)
                                            elif image.stem == '4':
                                                cv2.imwrite(output_path + '/CC/images/' + 'CC_' + new_image_name + '.png', save_image)
                                        elif type == 'disease':
                                            if image.stem in label_dict[patientID][date][eyes]:
                                                cv2.imwrite(output_path + '/' + self.layers[image.stem] + '/images/' + new_image_name + '.png', save_image)
                                    if copy_label and type == 'disease':
                                        for label in label_dict[patientID][date][eyes]:
                                            origin_label_path = os.path.join(self.label_path, patientID, date, eyes, self.label_title + '_' + label + '.png')
                                            output_label_path = os.path.join(output_path, self.layers[label], 'masks', new_image_name + '.png')

                                            shutil.copy(origin_label_path, output_label_path)

    def errorimage(self, image_name, erase=True):  # 判斷是否為錯誤圖片
        file = '..//..//Data//刪除.xlsx'
        if not erase:
            return False
        data = pd.read_excel(file, engine='openpyxl')
        data = data.values.tolist()
        for i in data:
            if image_name == i[0]:
                print("delete:", image_name)
                return True
        return False
                
if __name__ == '__main__':
    # 20240525 toinpaint = False clean = False
    # 20240524 toinpaint = True clean = True
    
    # 使用 PathConfig 管理所有路徑
    exp_date = '20250602'
    data_date = '20250602'
    path_config = PathConfig(exp_date=exp_date, data_date=data_date)
    
    # 創建基礎資料夾
    path_config.create_base_folder()
    
    # 創建 getData 實例
    data = getData(path_config, "label")
    
    # 載入需要保留的patientID列表
    data.load_keep_list(path_config.KEEP_LIST_PATH)
    
    # 篩選後的標籤資料
    data.labelDict("label")
    disease = data.getLabelDict()
    
    # 寫入篩選後的標籤資料
    data.writeLabelJson('./record/filtered_label_dict.json')
    
    # 處理資料
    data.getData(disease, path_config.PATH_BASE, 'disease', toinpaint=True, copy_image=True, copy_label=True, erase=True, clean=False)
    
    print(f"已完成處理，只保留了{path_config.KEEP_LIST_PATH}中列出的patientID影像")