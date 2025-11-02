import math
import pandas as pd
import numpy as np
import os
import cv2
import csv
from evaluation import mean_squared_error_ignore_zeros, psnr_ignore_zeros, ssim_ignore_zeros, NCC_ignore_zeros, NMI_ignore_zeros
import tools
from datetime import datetime
import json
from data_analysis_utils import generate_summary_statistics, plot_metrics_comparison, create_detailed_summary
import time
from tools import get_patient_data, write_to_json_file

"""
將血管影像作對位，目前沒有做填補(避免將治療前血管影像都填補進來); 方法二: 只有在非原始0的位置才填補!!!!
"""
def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """對影像應用CLAHE處理"""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 創建CLAHE對象
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    # 應用CLAHE
    enhanced_image = clahe.apply(image)
    
    return enhanced_image

def remove_small_regions(binary_img, min_area=30):
    # 尋找連通區域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_img, connectivity=8)
    
    # 創建輸出影像（全黑）
    filtered_img = np.zeros_like(binary_img)
    
    # 從標籤 1 開始處理（標籤 0 是背景）
    for i in range(1, num_labels):
        # 獲取當前連通區域的面積
        area = stats[i, cv2.CC_STAT_AREA]
        
        # 如果面積大於或等於閾值，保留此區域
        if area >= min_area:
            filtered_img[labels == i] = 255
    
    return filtered_img

def preprocess(image):
    """equalizeHist, normalize, morphologyEx"""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    image_preprocess = image.copy()

    # image_preprocess = cv2.bilateralFilter(image_preprocess, 7, 75,75)
    # image_preprocess = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4)).apply(image_preprocess)
    image_preprocess = cv2.equalizeHist(image_preprocess)   
    image_preprocess = cv2.normalize(image_preprocess, None, 0, 255, cv2.NORM_MINMAX)

    kernel = np.ones((5, 5), np.uint8)

    # # # 開運算
    image_preprocess = cv2.morphologyEx(image_preprocess, cv2.MORPH_OPEN, kernel)
    image_preprocess = cv2.normalize(image_preprocess, None, 0, 255, cv2.NORM_MINMAX)

    # image_preprocess = cv2.equalizeHist(image_preprocess)
    # image_preprocess = cv2.normalize(image_preprocess, None, 0, 255, cv2.NORM_MINMAX)

    # fig, ax = plt.subplots(1, 3)
    # ax[0].imshow(image, cmap='gray')
    # ax[0].set_title('original')
    # ax[0].axis('off')
    # ax[1].imshow(image_preprocess, cmap='gray')
    # ax[1].set_title('preprocessed')
    # ax[1].axis('off')
    # ax[2].hist(image.ravel(), bins=256, range=(0, 255), alpha=0.4, color='r', label='original')
    # ax[2].hist(image_preprocess.ravel(), bins=256, range=(0, 255), alpha=0.4, color='b', label='preprocessed')
    # ax[2].legend(loc='upper right')
    # plt.show()
    
    return image_preprocess

def find_center(image, image_size = (304, 304), expand = 50, save_path = None, save_name = None):
    """Find the center of the image"""
    image2 = image.copy()
    image2 = preprocess(image2)
    image2 = cv2.resize(image2, image_size)
    # rst,image2 = cv2.threshold(image2, 0, 255,  cv2.THRESH_BINARY  + cv2.THRESH_OTSU)
    
    # 二值化 32 255
    rst, image2 = cv2.threshold(image2, 24, 255, cv2.THRESH_BINARY)
    
    # 黑白反轉
    image2 = cv2.bitwise_not(image2)

    # 找到影像中 最白的最大面積的圓
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(image2, connectivity=4)

    # 找到最大的區域（排除背景區域，第一個label代表背景）
    label_area = dict()
    for i in range(1, labels.max() + 1):
        label_area[i] = stats[i][4]     # 4: 連通區域的面積

    # 依照面積從大到小排序
    label_area = sorted(label_area.items(), key=lambda kv: kv[1], reverse=True)

    # 找到最大的面積
    max_label = label_area[0][0]

    # 上色
    draw_image = image.copy()
    if len(draw_image.shape) == 2:
        draw_image = cv2.cvtColor(draw_image, cv2.COLOR_GRAY2BGR)
    draw_image= cv2.resize(draw_image, image_size)
    draw_image[labels == max_label] = (0, 0, 255)

    # 找到最大的面積的中心點
    center = centroids[max_label]
    center = (int(center[0]), int(center[1]))
    # 與中心最遠的距離
    # max_radius = max(stats[max_label][2], stats[max_label][3]) // 2
    max_radius = 0
    # for i in 最大面積的所有點:
    for i in  np.argwhere(labels == max_label):
        # 計算與中心的距離
        radius = math.sqrt((i[0] - center[1]) ** 2 + (i[1] - center[0]) ** 2)
        # 找到最遠的距離
        if radius > max_radius:
            max_radius = radius

    # 無條件進位
    max_radius = int(math.ceil(max_radius))
    points = np.argwhere(labels == max_label)
    # 計算邊界
    x1 = min(points[:, 1])
    x2 = max(points[:, 1])
    y1 = min(points[:, 0])
    y2 = max(points[:, 0])

    t = expand

    if center[0] - max_radius < t:
        x1 = 0
    else:
        x1 = int(center[0] - max_radius) - t
    if center[1] - max_radius < t:
        y1 = 0
    else:
        y1 = int(center[1] - max_radius) - t
    if center[0] + max_radius > len(image[0]) - t:
        x2 = len(image[0]) 
    else:
        x2 = int(center[0] + max_radius) + t
    if center[1] + max_radius > len(image) - t:
        y2 = len(image)
    else:
        y2 = int(center[1] + max_radius) + t
    cv2.circle(draw_image, center, 5, (0, 255, 255), -1)
    
    # cv2.rectangle(draw_image, (int(center[0] - max_radius-x1), int(center[1] - max_radius-y1)), (int(center[0] + max_radius+ x2), int(center[1] + max_radius+ y2)), (255, 255, 0), 3)
    draw_image2 = draw_image.copy()
    cv2.rectangle(draw_image2, (x1, y1), (x2, y2), (255, 255, 0), 3)
    
    if save_path :
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        cv2.imwrite(os.path.join(save_path, save_name + '.png'), draw_image)
        cv2.imwrite(os.path.join(save_path, save_name + '_origin.png'), image)
        cv2.imwrite(os.path.join(save_path, save_name + '_rectangle.png'), draw_image2)
        
    # crop_img = image[int(center[1] - max_radius)-y1:int(center[1] + max_radius)+y2, int(center[0] - max_radius)-x1:int(center[0] + max_radius)+x2]
    crop_img = image[y1:y2, x1:x2]
    
    # show the image wait 3 seconds and destroy
    return  crop_img , center , x1  , y1 

def LK(img1, img2,distance=0.9, method='KAZE',matcher='BF',N = 20):
        """學姐實作版本"""
        # Initiate SIFT detector
        if method == 'SIFT':
            detector  = cv2.SIFT_create()
        elif method == 'KAZE':
            detector  = cv2.KAZE_create()
        elif method == 'AKAZE':
            detector  = cv2.AKAZE_create()
        elif method == 'ORB':
            detector  = cv2.ORB_create()
        elif method == 'BRISK':
            detector  = cv2.BRISK_create()
        elif method == 'BRIEF':
            detector = cv2.FastFeatureDetector_create()
            descriptor  = cv2.BriefDescriptorExtractor_create( )

        elif method == 'FREAK':
            detector = cv2.FastFeatureDetector_create()
            descriptor = cv2.xfeatures2d.FREAK_create()
        if method in ['BRIEF', 'FREAK']:
            kp1 = detector.detect(img1)
            kp2 = detector.detect(img2)
            kp1, des1 = descriptor.compute(img1, kp1)
            kp2, des2 = descriptor.compute(img2, kp2)
        
        elif method == 'ORB':
            kp1, des1 = detector.detectAndCompute(img1, None)
            kp2, des2 = detector.detectAndCompute(img2, None)

        else:
            kp1 = detector.detect(img1, None)
            kp2 = detector.detect(img2, None)

            kp1, des1 = detector.compute(img1, kp1)
            kp2, des2 = detector.compute(img2, kp2)


        # img1_draw = cv2.drawKeypoints(img1, kp1, img1, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        # img2_draw = cv2.drawKeypoints(img2, kp2, img2, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        # Convert to numpy arrays
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2 :
            H = np.array(np.eye(3))
            return None


        des1 = des1.astype(np.float32)
        des2 = des2.astype(np.float32)

        # Matching method
        if matcher == 'BF':
            if method == 'ORB':
                bf = cv2.BFMatcher()
            else:
                bf = cv2.BFMatcher()
        elif matcher == 'FLANN':
            if method == 'ORB':
                index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
                search_params = dict(checks=60)
                des1 = des1.astype(np.uint8)
                des2 = des2.astype(np.uint8)
            else:
                index_params = dict(algorithm=1, trees=5)
                search_params = dict(checks=1000)
            bf = cv2.FlannBasedMatcher(index_params, search_params)
   
        # Match descriptors
        matches = bf.knnMatch(des1, des2, k=2)
        
        matches = [m for m in matches if len(m) == 2]
        if len(matches) > 0:
            matches = sorted(matches, key=lambda x: x[0].distance)
        else:
            return None
        
        # Apply ratio test
        good_matches = []
        pts1 = []
        pts2 = []
        for m, n in matches:
            if m.distance < distance * n.distance:
                good_matches.append([m])
                pts2.append(kp2[m.trainIdx].pt)
                pts1.append(kp1[m.queryIdx].pt)
        # print(len(pts1),len(pts2))        
        if len(pts1) < 4 or len(pts2) < 4:
            H = np.array(np.eye(3))
            return None
        

        # 計算img1 需要旋轉 縮放 平移矩陣 原本img1的實際中心點為center
        pts1 = np.array(pts1)
        pts2 = np.array(pts2)

        H, _ = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        return H    #, img_match     #新增回傳匹配圖片
        
        # img_match = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good_matches, None, flags=2)
        # return H, img_match 

def LK_compare_improved(img1, img2, distance=0.9, method='KAZE', matcher='BF', N=20):
    """目前使用版本"""
    # Initialize feature detector
    if method == 'SIFT':
        detector = cv2.SIFT_create()
    elif method == 'KAZE':
        detector = cv2.KAZE_create()
    elif method == 'AKAZE':
        detector = cv2.AKAZE_create()
    elif method == 'ORB':
        detector = cv2.ORB_create()
    elif method == 'BRISK':
        detector = cv2.BRISK_create()
    elif method == 'BRIEF':
        detector = cv2.FastFeatureDetector_create()
        descriptor = cv2.xfeatures2d.BriefDescriptorExtractor_create()
    elif method == 'FREAK':
        detector = cv2.FastFeatureDetector_create()
        descriptor = cv2.xfeatures2d.FREAK_create()
    else:
        print(f"不支持的特徵檢測方法: {method}")
        return None

    try:
        # Detect and compute keypoints and descriptors
        if method in ['BRIEF', 'FREAK']:
            kp1 = detector.detect(img1)
            kp2 = detector.detect(img2)
            kp1, des1 = descriptor.compute(img1, kp1)
            kp2, des2 = descriptor.compute(img2, kp2)
        elif method == 'ORB':
            kp1, des1 = detector.detectAndCompute(img1, None)
            kp2, des2 = detector.detectAndCompute(img2, None)
        else:
            kp1 = detector.detect(img1, None)
            kp2 = detector.detect(img2, None)
            kp1, des1 = detector.compute(img1, kp1)
            kp2, des2 = detector.compute(img2, kp2)

        # Check if enough keypoints were found
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return None

        # Convert descriptors to appropriate type
        des1 = des1.astype(np.float32)
        des2 = des2.astype(np.float32)

        # Matching method
        if matcher == 'BF':
            matcher_obj = cv2.BFMatcher()
        elif matcher == 'FLANN':
            if method == 'ORB':
                index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
                search_params = dict(checks=60)
                des1 = des1.astype(np.uint8)
                des2 = des2.astype(np.uint8)
            else:
                index_params = dict(algorithm=1, trees=10)
                search_params = dict(checks=2000)
            matcher_obj = cv2.FlannBasedMatcher(index_params, search_params)

        # Match descriptors
        matches = matcher_obj.knnMatch(des1, des2, k=2)
        
        matches = [m for m in matches if len(m) == 2]
        if len(matches) > 0:
            matches = sorted(matches, key=lambda x: x[0].distance)
        else:
            return None
        
        # Apply ratio test
        good_matches = []
        pts1 = []
        pts2 = []
        for m, n in matches:
            if m.distance < distance * n.distance:
                good_matches.append([m])
                pts2.append(kp2[m.trainIdx].pt)
                pts1.append(kp1[m.queryIdx].pt)
        
        if len(pts1) < 4 or len(pts2) < 4:
            return None

        # Calculate Homography
        pts1 = np.array(pts1)
        pts2 = np.array(pts2)
        H, _ = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        # 如果H是None，則返回None
        if H is None:
            return None
            
        img_match = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good_matches, None, flags=2)
        return H, good_matches, img_match
    
    except Exception as e:
        print(f"特徵匹配過程中發生錯誤: {str(e)}")
        return None

def check_H_range(H):
        """檢查H是否在範圍內"""
        if H is not None:
            translation = (H[0, 2], H[1, 2])
            rotation_rad = math.atan2(H[1, 0], H[0, 0])
            rotation_angle= np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi
            scale_x =  np.linalg.norm(H[:, 0])
            scale_y = np.linalg.norm(H[:, 1])
            # print('translation',translation)
            # print('rotation_rad',rotation_rad)
            # print('rotation_angle',rotation_angle)
            # print('scale x',scale_x)
            # print('scale y',scale_y)
            
            # if translation[0] > 304 // 3 or translation[0] < -304 // 3 or translation[1] > 304 // 3 or translation[1] < -304 // 3:
            if translation[0] > 304 // 4 or translation[0] < -304 // 4 or translation[1] > 304 // 4 or translation[1] < -304 // 4:

                # print('translation out of range')
                return False
            # if rotation_angle > 45 or rotation_angle < -45:
            if rotation_angle > 30 or rotation_angle < -30:
                # print('rotation out of range')
                return False
            # if scale_x > 1.5 or scale_x < 0.5 or scale_y > 1.5 or scale_y < 0.5:
            if scale_x > 1.25 or scale_x < 0.75 or scale_y > 1.25 or scale_y < 0.75:
                # print('scale out of range')
                return False
            return True
        else:
            return False

def getPoints(img, template, method=cv2.TM_CCORR_NORMED):
        method_template_name = ['TM_SQDIFF', 'TM_SQDIFF_NORMED', 'TM_CCORR' , 'TM_CCORR_NORMED', 'TM_CCOEFF', 'TM_CCOEFF_NORMED']   #opencv模板匹配方法
        # print('shape',img.shape,template.shape)
        result = cv2.matchTemplate(img, template, method) # 回傳的是相關係數矩陣
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result) # 找到最大值和最小值的位置 也就是左上角的位置 以及右下角的位置
        if method_template_name[method] in ['TM_SQDIFF', 'TM_SQDIFF_NORMED']:
            top_left = min_loc # 要移動的位置
            r = min_val # r=最低的相關係數
        else:
            top_left = max_loc
            r = max_val # r=最高的相關係數
        return top_left, r #top_left:回傳對位左上角的位置, r=最高的相關係數
                    
def get_element(image, template, offset_x=0, offset_y=0, method=cv2.TM_CCOEFF_NORMED):
    if len(image.shape) > 2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if len(template.shape) > 2:
        template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        
    elements, r = getPoints(image, template, method)
    elements = (elements[0] - offset_x, elements[1] - offset_y)
    return elements, r

def pointMatch(pre_img, crop_img, center, radius, method = cv2.TM_CCOEFF_NORMED):
    method_template_name = ['TM_SQDIFF', 'TM_SQDIFF_NORMED', 'TM_CCORR' , 'TM_CCORR_NORMED', 'TM_CCOEFF', 'TM_CCOEFF_NORMED']   #opencv模板匹配方法
    
    if len(pre_img.shape) > 2:
        pre_img = cv2.cvtColor(pre_img, cv2.COLOR_BGR2GRAY)
    if len(crop_img.shape) > 2:
        crop_img = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    
    pre_img = pre_img.astype(np.uint8)
    crop_img = crop_img.astype(np.uint8)

    elements_c, r_c = get_element(pre_img, crop_img, radius[0],radius[1], method)
    # 選擇最高的相關係數的位置
    e = [elements_c]
    r = [r_c]
    Relation = 0
    relation_min = 1000000000000000000000000000
    shift_x = None
    shift_y = None
    for i in range(0, len(r)):
        if method_template_name[method] in ['TM_SQDIFF', 'TM_SQDIFF_NORMED']:  #如果是這兩種方法
            if r[i] < relation_min:
                relation_min = r[i]
                shift_x = e[i][0] 
                shift_y = e[i][1]
        elif  method_template_name[method] in ['TM_CCORR']:  
            if r[i] > Relation:
                Relation = r[i]
                shift_x = e[i][0]
                shift_y = e[i][1]
        else:
            if r[i] > Relation:
                Relation = r[i]
                shift_x = e[i][0]
                shift_y = e[i][1]                
    if shift_x != None : 
        return shift_x, shift_y
    else:
        print('No Match')
        return 0,0        

def pointMatch_direct(pre_img, post_img, pre_center, method=cv2.TM_CCOEFF_NORMED):
    """
    使用模板匹配進行影像對位
    
    參數:
        pre_img: 治療前影像
        post_img: 治療後影像
        pre_center: 治療前影像的中心點
        method: 模板匹配方法
        
    返回:
        shift_x, shift_y: 位移量
    """
    h, w = pre_img.shape
    
    # 使用中心點周圍的區域作為模板
    template_size = min(w, h) // 2  # 使用一半的影像大小作為模板
    x_start = max(0, pre_center[0] - template_size // 2)
    y_start = max(0, pre_center[1] - template_size // 2)
    x_end = min(w, x_start + template_size)
    y_end = min(h, y_start + template_size)
    
    template = pre_img[y_start:y_end, x_start:x_end]
    template_h, template_w = template.shape
    
    # 確保模板大小合理
    if template_w < 10 or template_h < 10:
        return 0, 0
    
    # 在治療後影像中搜尋模板
    res = cv2.matchTemplate(post_img, template, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    
    # 根據匹配方法確定最佳位置
    if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
        top_left = min_loc
    else:
        top_left = max_loc
    
    # 計算中心點的位移
    matched_center = (top_left[0] + template_w // 2, top_left[1] + template_h // 2)
    template_center = (x_start + template_w // 2, y_start + template_h // 2)
    
    shift_x = matched_center[0] - template_center[0]
    shift_y = matched_center[1] - template_center[1]
    
    return shift_x, shift_y

def align_and_fill_images(img_path, output_path, patient_id, position, clinic_0, clinic_3, image_type, H):
    """
    對齊並填補治療後的影像。
    對位後影像(post_aligned_img)儲存成 "_Aligned.png"。
    對位後影像黑邊經過治療前影像(pre_img)的對應位置填補後存成.png。
    參數:
        img_path (str): 輸入影像的根目錄路徑
        output_path (str): 輸出影像的根目錄路徑
        patient_id (str): 病人ID
        position (str): 影像位置
        clinic_0 (str): 治療前的診次
        clinic_3 (str): 治療後的診次
        image_type (str): 影像類型 ('3', '4', '4_OCT')
        H (numpy.ndarray): 轉換矩陣
    
    輸出:
        None: 將對齊後和填補後的影像儲存到指定路徑
    """
    # 讀取治療後影像
    post_img = cv2.imread(
        os.path.join(img_path, "have_label_dataset_postCC", "images", f"{patient_id}_{position}_{clinic_3}.png"), 
        cv2.IMREAD_GRAYSCALE
    )
    # 記錄原始影像中值為0的位置
    original_zeros = (post_img == 0)
    # 對齊治療後影像
    post_aligned_img = cv2.warpPerspective(
        post_img, 
        H, 
        (post_img.shape[1], post_img.shape[0])
    )
    cv2.imwrite(os.path.join(output_path, f"{patient_id}_{position}_{clinic_3}_Aligned.png"), post_aligned_img)
    # 將原始影像中的0位置也轉換到對位後的座標
    warped_original_zeros = cv2.warpPerspective(
        original_zeros.astype(np.uint8),
        H,
        (post_img.shape[1], post_img.shape[0])
    ).astype(bool)
    
    # 讀取治療前影像
    pre_img = cv2.imread(
        os.path.join(img_path,"have_label_dataset_preCC", "images", f"{patient_id}_{position}_{clinic_0}.png"), 
        cv2.IMREAD_GRAYSCALE
    )
    
    # 填補黑邊
    filled = post_aligned_img.copy()
    
    fill_mask = (filled == 0) & ~warped_original_zeros  # 只有在非原始0的位置才填補!!!!
    filled[fill_mask] = pre_img[fill_mask]
    
    # 儲存填補後的影像
    output_filled_path = os.path.join(
        output_path, 
        f"{patient_id}_{position}_{clinic_3}_CC.png"
    )
    cv2.imwrite(output_filled_path, filled)

    # 讀取治療後and影像
    post_and_img = cv2.imread(
        os.path.join(img_path, "have_label_dataset_postCC", "and_images", f"{patient_id}_{position}_{clinic_3}.png"), 
        cv2.IMREAD_GRAYSCALE
    )
    # # 記錄原始影像中值為0的位置
    # original_zeros = (post_img == 0)
    # 對齊治療後影像
    post_and_aligned_img = cv2.warpPerspective(
        post_and_img, 
        H, 
        (post_and_img.shape[1], post_and_img.shape[0])
    )
    cv2.imwrite(os.path.join(output_path, f"{patient_id}_{position}_{clinic_3}_and_Aligned.png"), post_and_aligned_img)
    # 讀取治療前影像
    pre_and_img = cv2.imread(
        os.path.join(img_path,"have_label_dataset_preCC", "and_images", f"{patient_id}_{position}_{clinic_0}.png"), 
        cv2.IMREAD_GRAYSCALE
    )
    
    # 填補黑邊
    and_filled = post_and_aligned_img.copy()
    and_fill_mask = (filled == 0) & ~warped_original_zeros  # 只有在非原始0的位置才填補!!!!
    and_filled[and_fill_mask] = pre_and_img[and_fill_mask]
    
    # 儲存填補後的影像
    output_filled_path = os.path.join(
        output_path, 
        # f"{patient_id}_{position}_{clinic_3}_{image_type}_Filled.png"
        f"{patient_id}_{position}_{clinic_3}.png"
    )
    cv2.imwrite(output_filled_path, and_filled)
    
def feature_matching(exp_name, img_path, csv_path, feature, matcher, distance, expand, feature_matching=True, template_match=True):
    patient_dict = {}
    template_match_count = 0
    original_img_path = os.path.join(img_path, "ALL")
    # output路徑
    output_path_SCP = os.path.join(img_path, "FM_images", exp_name, f"{feature}_{matcher}_{distance}_{expand}" , "1" )
    if not os.path.exists(output_path_SCP):
        os.makedirs(output_path_SCP)
    output_path_CC = os.path.join(img_path, "ground_truth", f"{feature}_{matcher}_{distance}_{expand}")
    if not os.path.exists(output_path_CC):
        os.makedirs(output_path_CC)

    # 讀取患者資料   
    patient_list, position_list, clinic_0_list, clinic_3_list = tools.get_patient_data(csv_path)
    for patient_id, position, clinic_0, clinic_3 in zip(patient_list, position_list, clinic_0_list, clinic_3_list):
            # 治療前SCP
            pre_SCP_img = cv2.imread(os.path.join(img_path, "ALL/1", patient_id + "_"+ position + "_" + clinic_0 + ".png"), cv2.IMREAD_GRAYSCALE)
            # print(os.path.join(img_path, "ALL/1", patient_id + "_"+ position + "_" + clinic_0 + ".png"))
            if(pre_SCP_img is None):
                continue
            # 治療後SCP
            post_SCP_img = cv2.imread(os.path.join(img_path, "ALL/1", patient_id + "_"+ position + "_" + clinic_3  + ".png"), cv2.IMREAD_GRAYSCALE)
            if(post_SCP_img is None):
                continue
            # print(os.path.join(img_path, "ALL/1", patient_id + "_"+ position + "_" + clinic_3  + ".png"))

            # 裁切出治療後SCP中央凹部分
            crop_img, center, x0, y0 = find_center(post_SCP_img, expand=expand, save_path=output_path_SCP, save_name=f"{patient_id}_{position}_{clinic_3}")
            if crop_img is None:
                continue
            if len(crop_img.shape) == 2:
                h, w = crop_img.shape
            else:
                h, w, c = crop_img.shape
            cv2.imwrite(os.path.join(output_path_SCP, patient_id + '_' + position + '_' + clinic_3  + '_Crop'  + '.png'), crop_img)

            H = None
            good_matchers = []
            match_img = None
            
            if feature_matching:
                try:
                    # 添加異常處理來捕獲任何可能的錯誤
                    result = LK_compare_improved(pre_SCP_img, crop_img, distance=distance, method=feature, matcher=matcher)
                    if result is not None:
                        if len(result) == 3:  # 確保返回三個元素
                            H, good_matchers, match_img = result
                except Exception as e:
                    print(f"特徵匹配錯誤 ({patient_id}_{position}_{clinic_3}): {str(e)}")
                    H, good_matchers, match_img = None, [], None
                
                if match_img is not None:
                    cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Match.png"), match_img)

            if H is not None:
                # 平移
                H[0,2] -= x0
                H[1,2] -= y0
                translation = (H[0, 2], H[1, 2])
                check = check_H_range(H)
            else:
                check = False

            if template_match:    
                if H is None or not check:
                    # 使用模板匹配
                    crop_img = cv2.resize(crop_img, (h, w))
                    template_match_count += 1                              
                    # ['TM_SQDIFF', 'TM_SQDIFF_NORMED', 'TM_CCORR' , 'TM_CCORR_NORMED', 'TM_CCOEFF', 'TM_CCOEFF_NORMED']
                    shift_x, shift_y = pointMatch(pre_SCP_img, crop_img, center, [x0, y0], method=cv2.TM_CCOEFF_NORMED)
                    if abs(shift_x) <= 304 // 2 and abs(shift_y) <= 304 // 2:
                        H = np.array([[1.0, 0.0, shift_x], [0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float32)
                    else:
                        H = None

            if H is None or not check_H_range(H):   
                H = np.array(np.eye(3))
                # not_match_dict[feature][matcher].append(patient_id)

            translation = (H[0, 2], H[1, 2])
            rotation_rad = math.atan2(H[1, 0], H[0, 0])
            rotation_angle= np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi
            scale_x =  np.linalg.norm(H[:, 0])
            scale_y = np.linalg.norm(H[:, 1])
            scale_x = np.float64(scale_x)
            scale_y = np.float64(scale_y)

            align_and_fill_images(img_path, output_path_CC, patient_id, position, clinic_0, clinic_3, "4", H)

            patient_dict[patient_id + '_' + position] = {}
            patient_dict[patient_id + '_' + position][clinic_3] = {}
            patient_dict[patient_id + '_' + position][clinic_3]['translation'] = [translation[0], translation[1]]
            patient_dict[patient_id + '_' + position][clinic_3]['rotation_rad'] = rotation_rad
            patient_dict[patient_id + '_' + position][clinic_3]['rotation_angle'] = rotation_angle
            patient_dict[patient_id + '_' + position][clinic_3]['scale'] = [scale_x, scale_y]
            patient_dict[patient_id + '_' + position][clinic_3]['center'] = [center[0], center[1]]
            patient_dict[patient_id + '_' + position][clinic_3]['radius'] = [int(x0), int(y0)]
    
    # delete empty patient
    for key in list(patient_dict.keys()):
        if len(patient_dict[key]) == 0:
            del patient_dict[key]

    print('------------------')
    print("total patient: ", len(patient_dict))    
    print('template_match_count: ',template_match_count)   
    return patient_dict, template_match_count

def feature_matching_crop(exp_name, img_path, csv_path, feature, matcher, distance, expand, feature_matching=True, template_match=True):
    """
    使用裁切出的治療前SCP中央凹部分和裁切出的治療後SCP中央凹部分來做feature matching
    
    參數:
        exp_name (str): 實驗名稱
        img_path (str): 影像路徑
        csv_path (str): CSV檔案路徑
        feature (str): 特徵檢測方法
        matcher (str): 特徵匹配方法
        distance (float): 距離閾值
        expand (int): 擴展像素數
        feature_matching (bool): 是否使用特徵匹配
        template_match (bool): 是否使用模板匹配
        
    返回:
        patient_dict (dict): 包含患者資訊的字典
        template_match_count (int): 使用模板匹配的次數
    """
    patient_dict = {}
    template_match_count = 0
    bf_success_count = 0
    flann_success_count = 0
    
    # 輸出路徑設置
    original_img_path = os.path.join(img_path, "ALL")
    output_path_SCP = os.path.join(img_path, "FM_crop_images", exp_name, f"{feature}_{matcher}_{expand}", "1")
    if not os.path.exists(output_path_SCP):
        os.makedirs(output_path_SCP)
    
    output_path_CC = os.path.join(img_path, "ground_truth_crop", f"{feature}_{matcher}_{expand}")
    if not os.path.exists(output_path_CC):
        os.makedirs(output_path_CC)
    
    # 讀取患者資料   
    patient_list, position_list, clinic_0_list, clinic_3_list = tools.get_patient_data(csv_path)
    total_patients = len(patient_list)
    processed_count = 0
    feature_match_success = 0
    
    # 用於記錄使用了哪種匹配方法
    matching_method_record = {}
    
    for patient_id, position, clinic_0, clinic_3 in zip(patient_list, position_list, clinic_0_list, clinic_3_list):
        processed_count += 1
        # print(f"處理 {processed_count}/{total_patients}: {patient_id}_{position}")
        
        # 讀取治療前SCP
        pre_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
        if not os.path.exists(pre_SCP_path):
            print(f"找不到治療前影像: {pre_SCP_path}")
            continue
        pre_SCP_img = cv2.imread(pre_SCP_path, cv2.IMREAD_GRAYSCALE)
        
        # 讀取治療後SCP
        post_SCP_path = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        if not os.path.exists(post_SCP_path):
            print(f"找不到治療後影像: {post_SCP_path}")
            continue
        post_SCP_img = cv2.imread(post_SCP_path, cv2.IMREAD_GRAYSCALE)
        
        # 裁切出治療前SCP中央凹部分
        pre_crop_img, pre_center, pre_x0, pre_y0 = find_center(
            pre_SCP_img, 
            expand=expand, 
            save_path=output_path_SCP, 
            save_name=f"{patient_id}_{position}_{clinic_0}"
        )
        if pre_crop_img is None:
            print(f"裁切治療前影像失敗: {patient_id}_{position}_{clinic_0}")
            continue
        
        # 裁切出治療後SCP中央凹部分
        post_crop_img, post_center, post_x0, post_y0 = find_center(
            post_SCP_img, 
            expand=expand, 
            save_path=output_path_SCP, 
            save_name=f"{patient_id}_{position}_{clinic_3}"
        )
        if post_crop_img is None:
            print(f"裁切治療後影像失敗: {patient_id}_{position}_{clinic_3}")
            continue
        
        # 保存裁切影像
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_0}_Crop.png"), pre_crop_img)
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Crop.png"), post_crop_img)
        pre_crop_bilateral_img = cv2.bilateralFilter(pre_crop_img, 3, 10, 10)
        post_crop_bilateral_img = cv2.bilateralFilter(post_crop_img, 3, 10, 10)
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_0}_Crop_bilateral.png"), pre_crop_img)
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Crop_bilateral.png"), post_crop_img)

        pre_crop_img_clahe = apply_clahe(pre_crop_bilateral_img, clip_limit=2.0, tile_grid_size=(8, 8))
        post_crop_img_clahe = apply_clahe(post_crop_bilateral_img, clip_limit=2.0, tile_grid_size=(8, 8))
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_0}_Crop_bilateral_clahe.png"), pre_crop_img_clahe)
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Crop_bilateral_clahe.png"), post_crop_img_clahe)
        # 將影像二值化
        pre_binary = cv2.threshold(pre_crop_img_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        post_binary = cv2.threshold(post_crop_img_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_0}_Crop_binary.png"), pre_binary)
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Crop_binary.png"), post_binary)

        # 移除小區域
        pre_filtered = remove_small_regions(pre_binary, min_area=30)
        post_filtered = remove_small_regions(post_binary, min_area=30)

        # 保存結果
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_0}_Crop_filtered.png"), pre_filtered)
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Crop_filtered.png"), post_filtered)


        H = None
        matching_method = "none"
        good_matchers = []
        match_img = None

        if feature_matching:
            try:
                # 特徵匹配使用裁切後的影像
                result = LK_compare_improved(
                    # pre_filtered, 
                    pre_crop_bilateral_img, 
                    # pre_crop_img_clahe,
                    # post_filtered, 
                    post_crop_bilateral_img,
                    # post_crop_img_clahe, 
                    distance=distance, 
                    method=feature, 
                    matcher=matcher
                )
                
                if result is not None and len(result) == 3:
                    H, good_matchers, match_img = result
                else:
                    H, good_matchers, match_img = None, [], None
                
                # 保存匹配結果圖
                if match_img is not None:
                    cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_Match_{matcher}.png"), match_img)
            
            except Exception as e:
                print(f"特徵匹配發生錯誤 ({patient_id}_{position}): {str(e)}")
                H, good_matchers, match_img = None, [], None
            
            # 檢查特徵匹配結果
            if H is not None:
                # 計算完整影像的轉換矩陣
                # H的平移分量需要調整，因為我們使用的是裁切後的影像
                dx = post_x0 - pre_x0
                dy = post_y0 - pre_y0
                
                # 調整H矩陣的平移部分
                H_adjusted = H.copy()
                H_adjusted[0, 2] += dx
                H_adjusted[1, 2] += dy
                
                # 檢查調整後的H是否合理
                check = check_H_range(H_adjusted)
                if check:
                    H = H_adjusted
                    matching_method = f"feature_{matcher}"
                    feature_match_success += 1
                    
                    # 記錄特定匹配器的成功
                    if matcher == "BF":
                        bf_success_count += 1
                    elif matcher == "FLANN":
                        flann_success_count += 1
        
        # 如果特徵匹配失敗，使用模板匹配
        if template_match and (H is None or matching_method == "none"):
            try:
                # 確保兩個裁切影像大小相同
                h, w = pre_crop_img.shape if len(pre_crop_img.shape) == 2 else pre_crop_img.shape[:2]
                post_crop_img_resized = cv2.resize(post_crop_img, (w, h))
                
                # 使用模板匹配
                template_match_count += 1
                shift_x, shift_y = pointMatch(
                    pre_crop_img, 
                    post_crop_img_resized, 
                    pre_center, 
                    [pre_x0, pre_y0], 
                    method=cv2.TM_CCOEFF_NORMED
                )
                
                # 計算考慮裁切位置差異的整體位移
                total_shift_x = shift_x + (post_x0 - pre_x0)
                total_shift_y = shift_y + (post_y0 - pre_y0)
                
                if abs(total_shift_x) <= 304 // 4 and abs(total_shift_y) <= 304 // 4:
                    H = np.array([
                        [1.0, 0.0, total_shift_x], 
                        [0.0, 1.0, total_shift_y], 
                        [0.0, 0.0, 1.0]
                    ], dtype=np.float32)
                    matching_method = "template"
                else:
                    H = None
                    matching_method = "none"
            except Exception as e:
                print(f"模板匹配發生錯誤 ({patient_id}_{position}): {str(e)}")
                H = None
                matching_method = "none"
        
        # 如果所有匹配方法都失敗，使用單位矩陣
        if H is None or not check_H_range(H):
            H = np.array(np.eye(3))
            matching_method = "identity"
        
        # 記錄使用的匹配方法
        matching_method_record[f"{patient_id}_{position}"] = matching_method
        
        # 提取並保存轉換矩陣的參數
        translation = (H[0, 2], H[1, 2])
        rotation_rad = math.atan2(H[1, 0], H[0, 0])
        rotation_angle = np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi
        scale_x = np.linalg.norm(H[:, 0])
        scale_y = np.linalg.norm(H[:, 1])
        scale_x = np.float64(scale_x)
        scale_y = np.float64(scale_y)

        aligned_post_img = cv2.warpPerspective(
            post_SCP_img, 
            H, 
            (post_SCP_img.shape[1], post_SCP_img.shape[0])
        )
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Aligned.png"), aligned_post_img)
        try:
            # 對齊並填補影像
            align_and_fill_images(img_path, output_path_CC, patient_id, position, clinic_0, clinic_3, "4", H)
        except Exception as e:
            print(f"對齊填補影像時發生錯誤 ({patient_id}_{position}): {str(e)}")
            continue
        
        # 儲存患者資訊
        patient_dict[f"{patient_id}_{position}"] = {}
        patient_dict[f"{patient_id}_{position}"][clinic_3] = {
            'translation': [translation[0], translation[1]],
            'rotation_rad': rotation_rad,
            'rotation_angle': rotation_angle,
            'scale': [scale_x, scale_y],
            'pre_center': [pre_center[0], pre_center[1]],
            'post_center': [post_center[0], post_center[1]],
            'pre_radius': [int(pre_x0), int(pre_y0)],
            'post_radius': [int(post_x0), int(post_y0)],
            'matching_method': matching_method
        }
    
    # 刪除空的患者記錄
    for key in list(patient_dict.keys()):
        if len(patient_dict[key]) == 0:
            del patient_dict[key]
    
    # 計算並輸出統計資訊
    total_processed = len(patient_dict)
    feature_match_percent = (feature_match_success / total_processed) * 100 if total_processed > 0 else 0
    template_match_percent = (template_match_count / total_processed) * 100 if total_processed > 0 else 0
    identity_count = total_processed - feature_match_success - template_match_count
    identity_percent = (identity_count / total_processed) * 100 if total_processed > 0 else 0
    
    print('------------------統計資訊------------------')
    print(f"總處理患者數: {total_processed}")
    print(f"特徵匹配成功: {feature_match_success} ({feature_match_percent:.2f}%)")
    if matcher == "BF":
        print(f"  其中BF成功: {bf_success_count}")
    elif matcher == "FLANN":
        print(f"  其中FLANN成功: {flann_success_count}")
    print(f"模板匹配使用: {template_match_count} ({template_match_percent:.2f}%)")
    print(f"使用單位矩陣: {identity_count} ({identity_percent:.2f}%)")
    
    # 保存匹配方法統計
    methods_count = {}
    for method in matching_method_record.values():
        methods_count[method] = methods_count.get(method, 0) + 1
    
    print("匹配方法分布:")
    for method, count in methods_count.items():
        print(f"  {method}: {count} ({(count/total_processed)*100:.2f}%)")
    
    return patient_dict, template_match_count, matching_method_record

def feature_matching_direct(exp_name, img_path, csv_path, feature, matcher, distance, feature_matching=True, template_match=True):
    """
    使用未裁切原始影像進行對位，並儲存對齊與填補結果。
    """
    import os
    import cv2
    import numpy as np
    import math
    from datetime import datetime

    patient_dict = {}
    template_match_count = 0
    matching_method_record = {}
    bf_success_count = 0
    flann_success_count = 0

    # 輸出資料夾
    output_path_SCP = os.path.join(img_path, "FM_direct_images", exp_name, f"{feature}_{matcher}", "1")
    os.makedirs(output_path_SCP, exist_ok=True)
    output_path_CC = os.path.join(img_path, "ground_truth_direct", f"{feature}_{matcher}")
    os.makedirs(output_path_CC, exist_ok=True)

    patient_list, position_list, clinic_0_list, clinic_3_list = get_patient_data(csv_path)
    for patient_id, position, clinic_0, clinic_3 in zip(patient_list, position_list, clinic_0_list, clinic_3_list):
        # 載入影像
        path_pre = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_0}.png")
        path_post = os.path.join(img_path, "ALL/1", f"{patient_id}_{position}_{clinic_3}.png")
        if not os.path.exists(path_pre) or not os.path.exists(path_post):
            continue

        pre_img = cv2.imread(path_pre, cv2.IMREAD_GRAYSCALE)
        post_img = cv2.imread(path_post, cv2.IMREAD_GRAYSCALE)

        # 預處理
        pre_filtered = cv2.bilateralFilter(pre_img, 3, 10, 10)
        post_filtered = cv2.bilateralFilter(post_img, 3, 10, 10)

        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_0}_bilateral.png"), pre_filtered)
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_bilateral.png"), post_filtered)

        H, match_img, method_used = None, None, "none"

        # 特徵匹配
        if feature_matching:
            result = LK_compare_improved(pre_filtered, post_filtered, distance, feature, matcher)
            if result is not None and len(result) == 3:
                H, _, match_img = result
                if H is not None and check_H_range(H):
                    method_used = f"feature_{matcher}"
                    if matcher == "BF":
                        bf_success_count += 1
                    elif matcher == "FLANN":
                        flann_success_count += 1
                else:
                    H = None
            if match_img is not None:
                cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_match.png"), match_img)

        # 模板匹配
        if (H is None or method_used == "none") and template_match:
            h, w = pre_filtered.shape
            shift_x, shift_y = pointMatch_direct(pre_filtered, post_filtered, (w//2, h//2), method=cv2.TM_CCOEFF_NORMED)
            if abs(shift_x) <= w // 4 and abs(shift_y) <= h // 4:
                H = np.array([[1, 0, shift_x], [0, 1, shift_y], [0, 0, 1]], dtype=np.float32)
                method_used = "template"
                template_match_count += 1

        # fallback to identity
        if H is None or not check_H_range(H):
            H = np.eye(3, dtype=np.float32)
            method_used = "identity"

        matching_method_record[f"{patient_id}_{position}"] = method_used
        # Align SCP
        aligned_post_img = cv2.warpPerspective(post_img, H, (post_img.shape[1], post_img.shape[0]))
        cv2.imwrite(os.path.join(output_path_SCP, f"{patient_id}_{position}_{clinic_3}_Aligned.png"), aligned_post_img)
        # warp + fill
        align_and_fill_images(img_path, output_path_CC, patient_id, position, clinic_0, clinic_3, "4", H)

        # save info
        translation = [float(H[0, 2]), float(H[1, 2])]
        rotation_angle = np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi
        scale = [float(np.linalg.norm(H[:, 0])), float(np.linalg.norm(H[:, 1]))]

        patient_dict[f"{patient_id}_{position}"] = {
            clinic_3: {
                "translation": translation,
                "rotation_angle": float(rotation_angle),
                "scale": scale,
                "matching_method": method_used
            }
        }

    # 統計輸出
    total = len(patient_dict)
    id_count = sum(1 for v in matching_method_record.values() if v == "identity")
    feature_count = sum(1 for v in matching_method_record.values() if "feature" in v)
    template_count = template_match_count

    print("\n--- 對位方式統計 ---")
    print(f"總數: {total}")
    print(f"特徵匹配成功: {feature_count}")
    print(f"模板匹配使用: {template_count}")
    print(f"使用單位矩陣: {id_count}")

    return patient_dict, template_match_count, matching_method_record

def calculate_metrics(pre_img, post_img):
    metrics = {}
    metrics['mse'] = mean_squared_error_ignore_zeros(pre_img, post_img)
    metrics['psnr'] = psnr_ignore_zeros(pre_img, post_img)
    metrics['ssim'] = ssim_ignore_zeros(pre_img, post_img)
    metrics['ncc'] = NCC_ignore_zeros(pre_img, post_img)
    metrics['nmi'] = NMI_ignore_zeros(pre_img, post_img)
    return metrics

def evaluate_alignments(img_path, patient_list, position_list, clinic_0_list, clinic_3_list, features, matchers, exp_name, distance, feature_matching, template_match, expands):
    """
    擴展版本的對齊評估函數，可以評估所有實驗方法和參數組合
    
    參數:
        img_path (str): 影像路徑
        patient_list (list): 患者ID列表
        position_list (list): 位置列表
        clinic_0_list (list): 治療前診次列表
        clinic_3_list (list): 治療後診次列表
        features (list): 特徵檢測方法列表
        matchers (list): 匹配方法列表
        exp_name (str): 實驗名稱
        distance (float): 距離閾值
        feature_matching (bool): 是否使用特徵匹配
        template_match (bool): 是否使用模板匹配
        expands (list): 擴展像素數列表
        
    返回:
        results (dict): 包含評估結果的字典
    """
    # 定義實驗方法
    methods = ["original", "feature_matching", "feature_matching_crop"]
    
    results = {}
    all_data = []
    
    # 評估原始影像對齊效果（不進行對齊）
    print("\n評估原始影像對齊效果...")
    original_data = []
    
    for patient_id, position, clinic_0, clinic_3 in zip(patient_list, position_list, clinic_0_list, clinic_3_list):
        pre_img_path = os.path.join(img_path, "ALL" , "4", f"{patient_id}_{position}_{clinic_0}.png")
        post_img_path = os.path.join(img_path, "ALL", "4", f"{patient_id}_{position}_{clinic_3}.png")
        
        if not os.path.exists(pre_img_path) or not os.path.exists(post_img_path):
            continue
        
        pre_img = cv2.imread(pre_img_path, cv2.IMREAD_GRAYSCALE)
        post_img = cv2.imread(post_img_path, cv2.IMREAD_GRAYSCALE)
        
        metrics = calculate_metrics(pre_img, post_img)
        
        original_data.append({
            'patient_id': patient_id,
            'method': 'original',
            'feature': 'none',
            'matcher': 'none',
            'expand': 0,  # 原始影像無擴展
            'mse': metrics['mse'],
            'psnr': metrics['psnr'],
            'ssim': metrics['ssim'],
            'ncc': metrics['ncc'],
            'nmi': metrics['nmi']
        })
    
    # 計算原始影像平均指標和標準差
    original_df = pd.DataFrame(original_data)
    if not original_df.empty:
        # 計算平均值
        original_metrics_mean = original_df[['mse', 'psnr', 'ssim', 'ncc', 'nmi']].mean().round(4)
        # 計算標準差
        original_metrics_std = original_df[['mse', 'psnr', 'ssim', 'ncc', 'nmi']].std().round(4)
        
        print(f"原始影像 - MSE: {original_metrics_mean['mse']:.4f}±{original_metrics_std['mse']:.4f}, PSNR: {original_metrics_mean['psnr']:.4f}±{original_metrics_std['psnr']:.4f}, SSIM: {original_metrics_mean['ssim']:.4f}±{original_metrics_std['ssim']:.4f}")
        
        # 添加平均行
        avg_row = pd.DataFrame([{
            'patient_id': 'Average',
            'method': 'original',
            'feature': 'none',
            'matcher': 'none',
            'expand': 0,  # 原始影像無擴展
            'mse': original_metrics_mean['mse'],
            'psnr': original_metrics_mean['psnr'],
            'ssim': original_metrics_mean['ssim'],
            'ncc': original_metrics_mean['ncc'],
            'nmi': original_metrics_mean['nmi']
        }])
        
        # 添加標準差行
        std_row = pd.DataFrame([{
            'patient_id': 'Std',
            'method': 'original',
            'feature': 'none',
            'matcher': 'none',
            'expand': 0,  # 原始影像無擴展
            'mse': original_metrics_std['mse'],
            'psnr': original_metrics_std['psnr'],
            'ssim': original_metrics_std['ssim'],
            'ncc': original_metrics_std['ncc'],
            'nmi': original_metrics_std['nmi']
        }])
        
        # 合併數據
        original_df = pd.concat([original_df, avg_row, std_row], ignore_index=True)
        all_data.extend(original_df.to_dict('records'))
    
    # 最佳結果追蹤
    best_results = {
        'mse': {'value': float('inf'), 'std': 0.0, 'method': '', 'feature': '', 'matcher': '', 'expand': 0},
        'psnr': {'value': float('-inf'), 'std': 0.0, 'method': '', 'feature': '', 'matcher': '', 'expand': 0},
        'ssim': {'value': float('-inf'), 'std': 0.0, 'method': '', 'feature': '', 'matcher': '', 'expand': 0}
    }
    
    # 評估feature_matching和feature_matching_crop方法
    for method_name in ["feature_matching_direct"]:
    # for method_name in ["feature_matching", "feature_matching_crop", "feature_matching_direct"]:
        print(f"\n評估 {method_name} 方法...")
        
        for feature in features:
            for matcher in matchers:
                for expand in expands:
                    print(f"評估 {method_name} - {feature}_{matcher}_{expand}...")
                    method_data = []
                    
                    # 確定評估的影像路徑
                    if method_name == "feature_matching":
                        output_dir = os.path.join(img_path, "ground_truth", f"{feature}_{matcher}_{distance}_{expand}")
                        aligned_suffix = "_CC.png"
                    elif method_name == "feature_matching_direct":
                        output_dir = os.path.join(img_path, "ground_truth_direct", f"{feature}_{matcher}")
                        aligned_suffix = "_CC.png"
                    else:  # feature_matching_crop
                        output_dir = os.path.join(img_path, "ground_truth_crop", f"{feature}_{matcher}_{expand}")
                        aligned_suffix = "_CC.png"
                    
                    valid_patients = 0
                    total_mse = 0
                    total_psnr = 0
                    total_ssim = 0
                    total_ncc = 0
                    total_nmi = 0
                    
                    for patient_id, position, clinic_0, clinic_3 in zip(patient_list, position_list, clinic_0_list, clinic_3_list):
                        pre_img_path = os.path.join(img_path, "ALL", "4", f"{patient_id}_{position}_{clinic_0}.png")
                        aligned_img_path = os.path.join(output_dir, f"{patient_id}_{position}_{clinic_3}{aligned_suffix}")
                        
                        if not os.path.exists(pre_img_path) or not os.path.exists(aligned_img_path):
                            continue
                        
                        pre_img = cv2.imread(pre_img_path, cv2.IMREAD_GRAYSCALE)
                        aligned_img = cv2.imread(aligned_img_path, cv2.IMREAD_GRAYSCALE)
                        
                        metrics = calculate_metrics(pre_img, aligned_img)
                        
                        method_data.append({
                            'patient_id': patient_id,
                            'method': method_name,
                            'feature': feature,
                            'matcher': matcher,
                            'expand': expand,  # 添加擴展範圍
                            'mse': metrics['mse'],
                            'psnr': metrics['psnr'],
                            'ssim': metrics['ssim'],
                            'ncc': metrics['ncc'],
                            'nmi': metrics['nmi']
                        })
                        
                        valid_patients += 1
                        total_mse += metrics['mse']
                        total_psnr += metrics['psnr']
                        total_ssim += metrics['ssim']
                        total_ncc += metrics['ncc']
                        total_nmi += metrics['nmi']
                    
                    # 如果有有效病患，計算平均值和標準差
                    if valid_patients > 0:
                        # 創建DataFrame方便計算統計資料
                        method_df = pd.DataFrame(method_data)
                        
                        # 計算平均值
                        metrics_mean = method_df[['mse', 'psnr', 'ssim', 'ncc', 'nmi']].mean().round(4)
                        avg_mse = metrics_mean['mse']
                        avg_psnr = metrics_mean['psnr']
                        avg_ssim = metrics_mean['ssim']
                        avg_ncc = metrics_mean['ncc']
                        avg_nmi = metrics_mean['nmi']
                        
                        # 計算標準差
                        metrics_std = method_df[['mse', 'psnr', 'ssim', 'ncc', 'nmi']].std().round(4)
                        std_mse = metrics_std['mse']
                        std_psnr = metrics_std['psnr']
                        std_ssim = metrics_std['ssim']
                        std_ncc = metrics_std['ncc']
                        std_nmi = metrics_std['nmi']
                        
                        print(f"{method_name} - {feature}_{matcher}_{expand} - MSE: {avg_mse:.4f}±{std_mse:.4f}, PSNR: {avg_psnr:.4f}±{std_psnr:.4f}, SSIM: {avg_ssim:.4f}±{std_ssim:.4f}")
                        
                        # 更新最佳結果
                        if avg_mse < best_results['mse']['value']:
                            best_results['mse'] = {
                                'value': avg_mse, 
                                'std': std_mse,
                                'method': method_name, 
                                'feature': feature, 
                                'matcher': matcher,
                                'expand': expand
                            }
                        
                        if avg_psnr > best_results['psnr']['value']:
                            best_results['psnr'] = {
                                'value': avg_psnr, 
                                'std': std_psnr,
                                'method': method_name, 
                                'feature': feature, 
                                'matcher': matcher,
                                'expand': expand
                            }
                        
                        if avg_ssim > best_results['ssim']['value']:
                            best_results['ssim'] = {
                                'value': avg_ssim, 
                                'std': std_ssim,
                                'method': method_name, 
                                'feature': feature, 
                                'matcher': matcher,
                                'expand': expand
                            }
                        
                        # 添加平均行
                        avg_row = pd.DataFrame([{
                            'patient_id': 'Average',
                            'method': method_name,
                            'feature': feature,
                            'matcher': matcher,
                            'expand': expand,
                            'mse': avg_mse,
                            'psnr': avg_psnr,
                            'ssim': avg_ssim,
                            'ncc': avg_ncc,
                            'nmi': avg_nmi
                        }])
                        
                        # 添加標準差行
                        std_row = pd.DataFrame([{
                            'patient_id': 'Std',
                            'method': method_name,
                            'feature': feature,
                            'matcher': matcher,
                            'expand': expand,
                            'mse': std_mse,
                            'psnr': std_psnr,
                            'ssim': std_ssim,
                            'ncc': std_ncc,
                            'nmi': std_nmi
                        }])
                        
                        # 合併資料
                        method_df = pd.concat([method_df, avg_row, std_row], ignore_index=True)
                        all_data.extend(method_df.to_dict('records'))
    
    # 創建完整資料集
    full_df = pd.DataFrame(all_data)
    
    # 儲存結果
    output_dir = f'./result/{exp_name}/'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 儲存所有結果
    output_file = f'{output_dir}/all_methods_comparison_{distance}.csv'
    full_df.to_csv(output_file, index=False, float_format='%.4f', quoting=csv.QUOTE_NONNUMERIC)
    
    # 產生視覺化圖表
    plot_metrics_comparison(full_df, output_dir)
    
    # 產生詳細摘要
    create_detailed_summary(full_df, output_dir)
    
    # 生成特殊比較報表（以擴展範圍為列）
    # 篩選平均值行
    avg_df = full_df[full_df['patient_id'] == 'Average'].copy()
    
    # 生成MSE比較報表
    pivot_mse_by_expand = avg_df.pivot_table(
        index=['method', 'feature', 'matcher'], 
        columns='expand', 
        values='mse', 
        aggfunc='mean'
    )
    pivot_mse_by_expand.to_csv(f'{output_dir}/comparison_mse_by_expand.csv', float_format='%.4f')
    
    # 生成PSNR比較報表
    pivot_psnr_by_expand = avg_df.pivot_table(
        index=['method', 'feature', 'matcher'], 
        columns='expand', 
        values='psnr', 
        aggfunc='mean'
    )
    pivot_psnr_by_expand.to_csv(f'{output_dir}/comparison_psnr_by_expand.csv', float_format='%.4f')
    
    # 生成SSIM比較報表
    pivot_ssim_by_expand = avg_df.pivot_table(
        index=['method', 'feature', 'matcher'], 
        columns='expand', 
        values='ssim', 
        aggfunc='mean'
    )
    pivot_ssim_by_expand.to_csv(f'{output_dir}/comparison_ssim_by_expand.csv', float_format='%.4f')
    
    # 顯示最佳結果
    print("\n最佳結果:")
    print(f"MSE 最低: {best_results['mse']['method']} - {best_results['mse']['feature']}_{best_results['mse']['matcher']}_{best_results['mse']['expand']} (值: {best_results['mse']['value']:.4f}±{best_results['mse']['std']:.4f})")
    print(f"PSNR 最高: {best_results['psnr']['method']} - {best_results['psnr']['feature']}_{best_results['psnr']['matcher']}_{best_results['psnr']['expand']} (值: {best_results['psnr']['value']:.4f}±{best_results['psnr']['std']:.4f})")
    print(f"SSIM 最高: {best_results['ssim']['method']} - {best_results['ssim']['feature']}_{best_results['ssim']['matcher']}_{best_results['ssim']['expand']} (值: {best_results['ssim']['value']:.4f}±{best_results['ssim']['std']:.4f})")
    
    # 保存最佳結果
    best_results_file = f'{output_dir}/best_results_{distance}.json'
    with open(best_results_file, 'w') as f:
        json.dump(best_results, f, indent=4)
    
    return full_df, best_results

def convert_float32_to_float(obj):
    if isinstance(obj, np.float32):
        return float(obj)
    elif isinstance(obj, dict):
        return {key: convert_float32_to_float(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_float32_to_float(item) for item in obj]
    else:
        return obj

def run_all_experiments(img_path, csv_path, features, matchers, distance, expands, do_feature_matching=True, do_template_match=True):
    """
    執行所有實驗並比較結果
    
    參數:
        img_path (str): 影像路徑
        csv_path (str): CSV檔案路徑
        features (list): 特徵檢測方法列表
        matchers (list): 匹配方法列表
        distance (float): 距離閾值
        expands (list): 擴展像素數列表
        do_feature_matching (bool): 是否使用特徵匹配
        do_template_match (bool): 是否使用模板匹配
    """
    # 創建實驗名稱
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"comparison_{timestamp}"
    
    print(f"開始實驗 {exp_name}...")
    
    # 讀取患者資料
    patient_list, position_list, clinic_0_list, clinic_3_list = tools.get_patient_data(csv_path)
    
    # 創建結果目錄
    result_dir = f'./result/{exp_name}/'
    if not os.path.exists(result_dir):
        os.makedirs(result_dir, exist_ok=True)
    
    # 保存實驗設置
    experiment_config = {
        'exp_name': exp_name,
        'features': features,
        'matchers': matchers,
        'distance': distance,
        'expands': expands,
        'feature_matching': do_feature_matching,
        'template_match': do_template_match,
        'timestamp': timestamp
    }
    
    with open(f'{result_dir}/experiment_config.json', 'w') as f:
        json.dump(experiment_config, f, indent=4)
    
    # 執行feature_matching實驗
    # print("\n執行feature_matching實驗...")
    # for feature in features:
    #     for matcher in matchers:
    #         for expand in expands:
    #             print(f"處理 feature_matching - {feature}_{matcher}_{expand}...")
    #             patient_dict, template_match_count = feature_matching(exp_name, img_path, csv_path, feature, matcher, distance, expand, feature_matching=do_feature_matching, template_match=do_template_match)
                
    #             # 保存結果
    #             patient_dict = convert_float32_to_float(patient_dict)
    #             json_file = f'{result_dir}/original_{feature}_{matcher}_{distance}_{expand}.json'
    #             tools.write_to_json_file(json_file, patient_dict)
    
    # 執行feature_matching_crop實驗
    # print("\n執行feature_matching_crop實驗...")
    # for feature in features:
    #     for matcher in matchers:
    #         for expand in expands:
    #             print(f"處理 feature_matching_crop - {feature}_{matcher}_{expand}...")
    #             patient_dict, template_match_count, matching_methods = feature_matching_crop(exp_name, img_path, csv_path, feature, matcher, distance, expand, feature_matching=do_feature_matching, template_match=do_template_match)
                
    #             # 保存結果
    #             patient_dict = convert_float32_to_float(patient_dict)
    #             json_file = f'{result_dir}/crop_{feature}_{matcher}_{distance}_{expand}.json'
    #             tools.write_to_json_file(json_file, patient_dict)
                
    #             # 保存匹配方法統計
    #             methods_file = f'{result_dir}/methods_crop_{feature}_{matcher}_{expand}.json'
    #             tools.write_to_json_file(methods_file, matching_methods)
    # print("\n執行 feature_matching_direct 實驗...")

    for feature in features:
        for matcher in matchers:
            print(f"處理 feature_matching_direct - {feature}_{matcher}...")
            patient_dict, template_match_count, matching_methods = feature_matching_direct(
                exp_name, img_path, csv_path, feature, matcher, distance,
                feature_matching=do_feature_matching,
                template_match=do_template_match
            )

            # 保存結果
            patient_dict = convert_float32_to_float(patient_dict)
            json_file = f'{result_dir}/direct_{feature}_{matcher}_{distance}.json'
            write_to_json_file(json_file, patient_dict)

            methods_file = f'{result_dir}/methods_direct_{feature}_{matcher}.json'
            write_to_json_file(methods_file, matching_methods)

    # 評估所有實驗結果
    print("\n評估所有實驗結果...")
    full_df, best_results = evaluate_alignments(img_path, patient_list, position_list, clinic_0_list, clinic_3_list, features, matchers, exp_name, distance, do_feature_matching, do_template_match, expands)
    
    print("\n實驗完成！")
    print(f"結果保存在: {result_dir}")
    
    return exp_name, best_results

# 主程式入口
if __name__ == "__main__":
    # 參數設定
    exp_date = '20250504'
    data_date = '20250504'
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_"+ exp_date
    img_path = PATH + FILE + "/"
    
    EXCEL_PATH = f"../../Data/{data_date}_keep_list.xlsx"
    
    # 實驗參數
    flag_feature_matching = True
    flag_template_match = True
    distance = 0.8
    expand = 50
    # features = ['SIFT', 'AKAZE', 'BRISK']
    features = ['SIFT']
    # matchers = ['BF', 'FLANN']
    matchers = ['BF']
    expands = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    # expands = [50, 60, 70, 80]
    
    # 時間計算
    start_time = time.time()
    
    # 執行所有實驗
    exp_name, best_results = run_all_experiments(
        img_path, 
        EXCEL_PATH, 
        features, 
        matchers, 
        distance, 
        expands, 
        do_feature_matching=flag_feature_matching, 
        do_template_match=flag_template_match
    )
    
    end_time = time.time()
    duration = end_time - start_time
    hours, remainder = divmod(duration, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print(f"\n總執行時間: {int(hours)}小時 {int(minutes)}分 {seconds:.2f}秒")
    print("\n最佳結果概要:")
    print(f"MSE 最低: {best_results['mse']['method']} - {best_results['mse']['feature']}_{best_results['mse']['matcher']}_{best_results['mse']['expand']} (值: {best_results['mse']['value']:.4f})")
    print(f"PSNR 最高: {best_results['psnr']['method']} - {best_results['psnr']['feature']}_{best_results['psnr']['matcher']}_{best_results['psnr']['expand']} (值: {best_results['psnr']['value']:.4f})")
    print(f"SSIM 最高: {best_results['ssim']['method']} - {best_results['ssim']['feature']}_{best_results['ssim']['matcher']}_{best_results['ssim']['expand']} (值: {best_results['ssim']['value']:.4f})")                          