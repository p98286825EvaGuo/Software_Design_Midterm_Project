import cv2
import numpy as np
import os
import glob

def fill_holes_in_white_regions(input_path, output_path):
    # 讀取圖像
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"無法讀取圖像: {input_path}")
        return None
    
    # 確保圖像是二值圖像（黑白）
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    
    # 使用形態學閉運算填充白色區域中的小黑點
    # 創建一個小的結構元素
    kernel = np.ones((3, 3), np.uint8)
    
    # 執行閉運算 (先膨脹後侵蝕)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # 可選：使用洪水填充法填充封閉區域內的黑洞
    # 創建一個比原圖大2個像素的新圖像，以處理邊界
    h, w = closed.shape
    mask = np.zeros((h+2, w+2), np.uint8)
    
    # 複製圖像以避免修改原始圖像
    filled = closed.copy()
    
    # 從圖像中心點開始洪水填充
    # 注意：如果白色區域不是連通的，可能需要多個起始點
    seed_points = []
    
    # 尋找白色區域中的點作為種子點
    white_points = np.where(filled == 255)
    if len(white_points[0]) > 0:
        # 取幾個白色點作為種子點
        step = max(1, len(white_points[0])//10)
        for i in range(0, len(white_points[0]), step):
            if i < len(white_points[0]):
                seed_points.append((white_points[1][i], white_points[0][i]))
    
    # 對每個種子點進行填充
    for seed in seed_points:
        cv2.floodFill(filled, mask, seed, 255)
    
    # # 再次確保所有閉合區域內的洞都被填充
    # # 尋找外部輪廓
    # contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # # 填充所有輪廓
    # final_result = np.zeros_like(filled)
    # cv2.drawContours(final_result, contours, -1, 255, -1)
    
    # 儲存結果
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, filled)
    print(f"已處理: {input_path} -> {output_path}")
    
    return filled

def fill_holes_in_grayscale(input_path, output_path, max_hole = 10):
    # 讀取圖像
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"無法讀取圖像: {input_path}")
        return None
    
    # 複製原始圖像作為結果
    result = img.copy()
    
    # 找出灰階影像中的暗區域（可能是空洞）
    # 使用自適應閾值分割以找出潛在的空洞
    # 注意：閾值可能需要根據實際影像調整
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 尋找所有輪廓
    contours, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    
    # 填充所有封閉輪廓（可能是空洞）
    for contour in contours:
        # 計算輪廓面積，忽略過大或過小的輪廓（可調整）
        area = cv2.contourArea(contour)
        if 0 < area <= max_hole:  # 面積範圍可根據實際情況調整
            # 創建遮罩
            mask = np.zeros_like(img)
            cv2.drawContours(mask, [contour], 0, 255, -1)
            
            # 計算輪廓周圍的平均灰度值
            x, y, w, h = cv2.boundingRect(contour)
            roi = img[max(0, y-2):min(img.shape[0], y+h+2), max(0, x-2):min(img.shape[1], x+w+2)]
            if roi.size > 0:
                # 計算 ROI 邊緣的平均值作為填充值
                # 先創建一個遮罩來識別 ROI 中不屬於輪廓的區域
                roi_mask = mask[max(0, y-2):min(img.shape[0], y+h+2), max(0, x-2):min(img.shape[1], x+w+2)]
                if np.sum(roi_mask == 0) > 0:  # 確保有非輪廓區域
                    avg_value = np.mean(roi[roi_mask == 0])
                    # 填充空洞
                    result[mask == 255] = avg_value
    
    # # # 使用形態學閉運算進一步填充小空洞
    # kernel = np.ones((3, 3), np.uint8)
    # result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    
    # 可選：使用中值濾波平滑結果
    # result = cv2.medianBlur(result, 3)
    
    # 儲存結果
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, result)
    print(f"已處理: {input_path} -> {output_path}")
    
    return result

def process_all_images(input_dir, output_dir, process_type='grayscale', max_hole=10):
    # 確保輸出目錄存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 獲取輸入目錄中的所有圖像
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))
    
    # 處理每個圖像
    total_images = len(image_files)
    print(f"找到 {total_images} 個圖像需要處理")
    
    for i, image_path in enumerate(image_files):
        # 獲取檔案名稱
        filename = os.path.basename(image_path)
        output_path = os.path.join(output_dir, filename)
        
        # 根據選擇的處理類型處理圖像
        if process_type.lower() == 'grayscale':
            fill_holes_in_grayscale(image_path, output_path, max_hole=max_hole)
        else:  # 'binary'
            fill_holes_in_white_regions(image_path, output_path)
        
        # 顯示進度
        if (i + 1) % 10 == 0 or (i + 1) == total_images:
            print(f"進度: {i + 1}/{total_images} ({(i + 1) * 100 / total_images:.2f}%)")

# 主程式
if __name__ == "__main__":
    # 定義輸入和輸出目錄
    input_directory = "../../Data/PCV_20250520/have_label_dataset_preCC/and_images/"
    output_directory = "../../Data/PCV_20250520/have_label_dataset_preCC/filled_and_images/"
    
    # 設定處理類型: 'grayscale' 或 'binary'
    processing_type = 'grayscale'  # 可以改為 'binary' 使用原始的二值化填充方法
    
    # 處理所有圖像
    process_all_images(input_directory, output_directory, processing_type, max_hole=10)
    
    print("所有圖像處理完成！")