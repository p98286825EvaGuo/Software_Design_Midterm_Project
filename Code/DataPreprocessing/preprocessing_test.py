import os
import cv2
import numpy as np
image_path = '../../Data/OCTA/00006202/20220328/R'
img_scp = cv2.imread('../../Data/OCTA/00006202/20220328/R/1.png')
img_scp = cv2.normalize (img_scp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
img_dcp = cv2.imread('../../Data/OCTA/00006202/20220328/R/2.png')
img_dcp = cv2.normalize (img_dcp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
img_or = cv2.imread('../../Data/OCTA/00006202/20220328/R/3.png')
img_or = cv2.normalize (img_or, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
img_cc = cv2.imread('../../Data/OCTA/00006202/20220328/R/4.png')
img_cc = cv2.normalize (img_cc, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        
mask = np.zeros_like(img_scp)

mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
for i in range(img_scp.shape[0]):
    for j in range(img_scp.shape[1]):
        if np.array_equal(img_scp[i][j], img_dcp[i][j]) and not np.array_equal(img_dcp[i][j] , img_or[i][j]) and not np.array_equal(img_dcp[i][j] , img_cc[i][j]):
            mask[i][j] = 255

cv2.imwrite('mask.png', mask)