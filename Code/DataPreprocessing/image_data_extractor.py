import cv2
import shutil
import pathlib as pl
import numpy as np
import pandas as pd
import os
from inpaint import inpaint
from path_config import PathConfig
import tools.tools as tools


class ImageDataExtractor:
    """
    影像資料提取器
    負責影像處理和資料提取，包括去噪、影像處理、資料複製等功能
    """
    
    def __init__(
            self, 
            path_config: PathConfig, 
            label_title, 
            all_layers=["1_OCT", "2_OCT", "3_OCT", "4_OCT", "1", "2", "3", "4"], 
            layers={"4": "CC"}):
        """
        初始化影像資料提取器
        
        Args:
            path_config: 路徑配置物件
            label_title: 標籤檔案的標題前綴
            all_layers: 所有層級的列表
            layers: 層級對應字典，預設為 {"4": "CC"}
        """
        self.path_config = path_config
        self.path = path_config.PATH_BASE
        self.label_path = path_config.PATH_LABEL
        self.image_path = path_config.PATH_IMAGE
        self.layers = layers
        self.all_layers = all_layers
        self.label_title = label_title
        self.dataframe = list()

    def denoise_image(self, patientID, date, eyes):
        """
        對影像進行去噪處理，生成遮罩
        
        Args:
            patientID: 病患ID
            date: 日期
            eyes: 眼睛（左眼/右眼）
            
        Returns:
            numpy.ndarray: 去噪遮罩，如果影像無效則返回 None
        """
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
                if np.array_equal(img_scp[i][j], img_dcp[i][j]) and not np.array_equal(img_dcp[i][j], img_or[i][j]) and not np.array_equal(img_dcp[i][j], img_cc[i][j]):
                    mask[i][j] = 255
        return mask

    def process_image(self, img, mask):
        """
        處理影像，移除不必要的資訊
        
        Args:
            img: 輸入影像
            mask: 遮罩
            
        Returns:
            numpy.ndarray: 處理後的影像
        """
        # remove the unnecessary Information
        img = cv2.resize(img, (304, 304))
        mask = cv2.resize(mask, (304, 304))
        dst = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
        return dst

    def getData(self, label_dict, output_path, type, toinpaint=True, copy_image=True, copy_label=True, erase=True, clean=True, keep_list=None):
        """
        複製影像和標籤到輸出路徑
        
        Args:
            label_dict: 標籤字典
            output_path: 輸出路徑
            type: 類型（'disease' 或 'health'）
            toinpaint: 是否進行 inpaint 處理
            copy_image: 是否複製影像
            copy_label: 是否複製標籤
            erase: 是否刪除錯誤圖片
            clean: 是否進行清理
            keep_list: 需要保留的 patientID 集合（可選）
        """
        if toinpaint:
            preprocess = inpaint(self.path)
            
        if not label_dict:
            return
                
        layers = [value for value in self.layers.values()]
        # layers.append('ALL')
        folder_list = ['images', 'masks']
        for layer_name in layers:
            for folder in folder_list:
                tools.makefolder(output_path + '/' + layer_name + '/' + folder)
        self.dataframe.clear()
        for lay in self.all_layers:
            tools.makefolder(output_path + '/ALL/' + lay)

        for patientID in label_dict:
            # 如果設定了 keep_list，且該 patientID 不在 keep_list 中，則跳過
            if keep_list is not None and patientID not in keep_list:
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

    def errorimage(self, image_name, erase=True):
        """
        判斷是否為錯誤圖片
        
        Args:
            image_name: 影像名稱
            erase: 是否啟用刪除功能
            
        Returns:
            bool: 如果是錯誤圖片返回 True，否則返回 False
        """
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
