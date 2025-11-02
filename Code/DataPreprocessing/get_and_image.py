import cv2
import os
import numpy as np
# 將 pretreatment CC影像與 mask 做 bitwise AND 運算

# data_path = r'../../Data/\PCV_20241130\trainset\have_label_dataset_pre_concate34OCT_CC\test'

def process_images(data_path, min_area=50):
    # 建立輸出資料夾
    os.makedirs(f'{data_path}/and_images', exist_ok=True)
    
    # 取得 images 資料夾中的所有檔案
    image_files = os.listdir(f'{data_path}/images')
    
    for filename in image_files:
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            # 以灰階方式讀取兩個資料夾中的對應影像
            img1 = cv2.imread(f'{data_path}/images/{filename}', cv2.IMREAD_GRAYSCALE)
            img2 = cv2.imread(f'{data_path}/masks/{filename}', cv2.IMREAD_GRAYSCALE)
            
            if img1 is not None and img2 is not None:
                # 執行 bitwise AND 運算
                result = cv2.bitwise_and(img1, img2)
                
                # 二值化處理以準備連通區域分析
                _, binary = cv2.threshold(result, 1, 255, cv2.THRESH_BINARY)
                
                # 尋找連通區域
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
                
                # 創建輸出圖像
                filtered = np.zeros_like(result)
                
                # 處理每個連通區域 (跳過背景，背景是第0個元素)
                for i in range(1, num_labels):
                    # 獲取該區域的面積
                    area = stats[i, cv2.CC_STAT_AREA]
                    
                    # 如果面積大於等於80像素，保留該區域
                    if area >= min_area:
                        # 創建該區域的遮罩
                        component_mask = (labels == i).astype(np.uint8)
                        
                        # 將原始結果中的該區域複製到輸出圖像
                        filtered += component_mask * result
                
                # 儲存結果
                cv2.imwrite(f'{data_path}/and_images/{filename}', filtered)
                print(f'已處理: {filename}')
            else:
                print(f'無法讀取: {filename}')

def threshold_process_images(data_path, threshold, min_area=50):
    # 建立輸出資料夾
    os.makedirs(f'{data_path}/and_images_threshold/T_{threshold}_{min_area}', exist_ok=True)
    # os.makedirs(f'{data_path}/white_images', exist_ok=True)
    
    # 取得 images 資料夾中的所有檔案
    image_files = os.listdir(f'{data_path}/images')
    
    for filename in image_files:
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            # 讀取兩個資料夾中的對應影像
            img1 = cv2.imread(f'{data_path}/images/{filename}', cv2.IMREAD_GRAYSCALE)
            img2 = cv2.imread(f'{data_path}/masks/{filename}', cv2.IMREAD_GRAYSCALE)
            
            if img1 is not None and img2 is not None:
                # 將低於 threshold 的像素值設為 0
                _, thresholded = cv2.threshold(img1, threshold, 255, cv2.THRESH_TOZERO)
                
                # 執行 bitwise AND 運算
                result = cv2.bitwise_and(thresholded, img2)
                
                # 將結果轉為灰度圖，方便後續處理
                if len(result.shape) == 3:
                    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
                else:
                    gray = result
                
                # 二值化處理
                _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
                
                # 尋找連通區域
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
                
                # 創建輸出圖像
                filtered = np.zeros_like(result)
                
                # 處理每個連通區域 (跳過背景，背景是第0個元素)
                for i in range(1, num_labels):
                    # 獲取該區域的面積
                    area = stats[i, cv2.CC_STAT_AREA]
                    
                    # 如果面積大於等於min_area像素，保留該區域
                    if area >= min_area:
                        # 創建該區域的遮罩
                        component_mask = (labels == i).astype(np.uint8) * 255
                        
                        # 將原始結果中的該區域複製到輸出圖像
                        if len(result.shape) == 3:
                            # 彩色圖像處理
                            for c in range(3):
                                filtered[:, :, c] = filtered[:, :, c] | (component_mask & result[:, :, c])
                        else:
                            # 灰度圖像處理
                            filtered = filtered | (component_mask & result)
                
                # # 將所有非零像素設為255
                # _, final_output = cv2.threshold(filtered, 1, 255, cv2.THRESH_BINARY)
                
                # 儲存結果
                cv2.imwrite(f'{data_path}/and_images_threshold/T_{threshold}_{min_area}/{filename}', filtered)
                # cv2.imwrite(f'{data_path}/white_images/{filename}', final_output)
                print(f'已處理: {filename}')
            else:
                print(f'無法讀取: {filename}')
if __name__ == '__main__':
    data_path = r'../../Data/PCV_20250602/have_label_dataset_postCC'
    # process_images(data_path, min_area=80)
    threshold_process_images(data_path, threshold= 115, min_area=0)