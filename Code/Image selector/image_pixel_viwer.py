import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton, 
                            QVBoxLayout, QHBoxLayout, QWidget, QFileDialog)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
import numpy as np
from PIL import Image

class ImageViewerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('OCTA影像像素值查看器')
        self.setGeometry(100, 100, 1200, 700)
        
        # 主要佈局
        main_layout = QHBoxLayout()
        
        # 左側信息面板
        info_panel = QVBoxLayout()
        
        # 病患信息
        self.patient_info = QLabel('病患ID: 尚未載入')
        self.position_info = QLabel('眼睛位置: 尚未載入')
        self.date_info = QLabel('日期: 尚未載入')
        
        info_panel.addWidget(self.patient_info)
        info_panel.addWidget(self.position_info)
        info_panel.addWidget(self.date_info)
        
        # 導航按鈕
        nav_layout = QHBoxLayout()
        self.prev_button = QPushButton('上一張')
        self.prev_button.clicked.connect(self.load_prev_image)
        self.next_button = QPushButton('下一張')
        self.next_button.clicked.connect(self.load_next_image)
        
        nav_layout.addWidget(self.prev_button)
        nav_layout.addWidget(self.next_button)
        info_panel.addLayout(nav_layout)
        
        # 圖像資訊
        self.image_info = QLabel('圖像資訊: 尚未載入圖像')
        info_panel.addWidget(self.image_info)
        
        # 像素值資訊
        self.pixel_info = QLabel('像素值: 尚未選擇像素')
        info_panel.addWidget(self.pixel_info)
        
        # 顯示當前進度
        self.progress_info = QLabel('進度: 0/0')
        info_panel.addWidget(self.progress_info)
        
        # 加入空白區域使控制項置頂
        info_panel.addStretch()
        
        # 將信息面板加入主佈局
        left_widget = QWidget()
        left_widget.setLayout(info_panel)
        left_widget.setFixedWidth(300)
        main_layout.addWidget(left_widget)
        
        # 右側圖像顯示區域
        self.image_label = QLabel('尚未載入圖像')
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.mousePressEvent = self.get_pixel_info
        main_layout.addWidget(self.image_label)
        
        # 設置主佈局
        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)
        
        # 初始化狀態列
        self.statusBar()
        
        # 保存圖像參考和數據
        self.image_path = None
        self.image_data = None
        self.image_files = []
        self.current_image_index = -1
        
        # 載入目錄中的圖像
        self.load_image_directory()
        
    def load_image_directory(self):
        """載入指定目錄中的所有圖像檔案"""
        try:
            image_dir = '../../Data/PCV_20250504/have_label_dataset/images'
            if not os.path.exists(image_dir):
                self.statusBar().showMessage(f'目錄不存在: {image_dir}')
                return
                
            # 獲取目錄中所有圖像檔案
            image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
            self.image_files = [
                os.path.join(image_dir, f) for f in os.listdir(image_dir)
                if f.lower().endswith(image_extensions)
            ]
            
            # 排序檔案名稱
            self.image_files.sort()
            
            if self.image_files:
                self.current_image_index = 0
                self.load_current_image()
                self.statusBar().showMessage(f'成功載入 {len(self.image_files)} 張圖像')
            else:
                self.statusBar().showMessage(f'目錄中沒有圖像檔案: {image_dir}')
        except Exception as e:
            self.statusBar().showMessage(f'載入圖像目錄時發生錯誤: {str(e)}')
            
    def parse_filename(self, filename):
        """從檔名解析病患ID、位置和日期"""
        try:
            # 從檔名中提取資訊 (patientID_position_date.png)
            basename = os.path.basename(filename)
            name_without_ext = os.path.splitext(basename)[0]
            parts = name_without_ext.split('_')
            
            if len(parts) >= 3:
                patient_id = parts[0]
                position = parts[1]
                date = parts[2]
                return patient_id, position, date
            else:
                return "未知", "未知", "未知"
        except:
            return "解析錯誤", "解析錯誤", "解析錯誤"
    
    def load_current_image(self):
        """載入當前索引的圖像"""
        if 0 <= self.current_image_index < len(self.image_files):
            filepath = self.image_files[self.current_image_index]
            self.load_image(filepath)
            
            # 更新進度信息
            self.progress_info.setText(f'進度: {self.current_image_index + 1}/{len(self.image_files)}')
            
            # 更新病患信息
            patient_id, position, date = self.parse_filename(filepath)
            self.patient_info.setText(f'病患ID: {patient_id}')
            self.position_info.setText(f'眼睛位置: {position}')
            self.date_info.setText(f'日期: {date}')
    
    def load_prev_image(self):
        """載入上一張圖像"""
        if self.image_files and self.current_image_index > 0:
            self.current_image_index -= 1
            self.load_current_image()
    
    def load_next_image(self):
        """載入下一張圖像"""
        if self.image_files and self.current_image_index < len(self.image_files) - 1:
            self.current_image_index += 1
            self.load_current_image()
    
    def load_image(self, filepath):
        """載入並顯示圖像"""
        try:
            # 使用PIL讀取圖像以獲取像素數據
            pil_image = Image.open(filepath)
            self.image_data = np.array(pil_image)
            
            # 轉換為PyQt的QImage和QPixmap來顯示
            height, width = self.image_data.shape[:2]
            
            # 根據圖像類型處理
            if len(self.image_data.shape) == 2:  # 灰階圖像
                qimg = QImage(self.image_data.data, width, height, width, QImage.Format_Grayscale8)
                channels = 1
            else:  # RGB或RGBA圖像
                channels = self.image_data.shape[2]
                if channels == 3:
                    qimg = QImage(self.image_data.data, width, height, width * 3, QImage.Format_RGB888)
                else:  # RGBA
                    qimg = QImage(self.image_data.data, width, height, width * 4, QImage.Format_RGBA8888)
            
            # 設定圖像
            pixmap = QPixmap.fromImage(qimg)
            self.image_label.setPixmap(pixmap)
            self.image_label.setScaledContents(False)
            
            # 調整圖像大小以適合視窗
            self.adjust_image_size(pixmap)
            
            # 更新圖像資訊
            self.image_path = filepath
            file_size = os.path.getsize(filepath) / 1024  # KB
            self.image_info.setText(f'圖像資訊:\n檔名: {os.path.basename(filepath)}\n'
                                   f'尺寸: {width}x{height}\n'
                                   f'通道數: {channels}\n'
                                   f'檔案大小: {file_size:.1f} KB')
            
            self.statusBar().showMessage(f'成功載入圖像: {filepath}')
            
        except Exception as e:
            self.statusBar().showMessage(f'載入圖像時發生錯誤: {str(e)}')
            self.image_data = None
            self.image_label.setText('載入圖像失敗')
            self.image_info.setText('圖像資訊: 載入失敗')
    
    def adjust_image_size(self, pixmap):
        """調整圖像大小以適合視窗，保持比例"""
        # 獲取圖像標籤的大小
        label_size = self.image_label.size()
        # 縮放圖像以適合標籤，保持原始比例
        scaled_pixmap = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
    
    def get_pixel_info(self, event):
        """點擊圖像獲取像素值"""
        if self.image_data is None or self.image_label.pixmap() is None:
            return
        
        # 獲取點擊座標
        x = event.pos().x()
        y = event.pos().y()
        
        # 計算縮放比例
        pixmap = self.image_label.pixmap()
        img_rect = self.image_label.contentsRect()
        scaled_width = pixmap.width()
        scaled_height = pixmap.height()
        
        # 如果圖像居中顯示，計算偏移
        x_offset = (img_rect.width() - scaled_width) / 2 if img_rect.width() > scaled_width else 0
        y_offset = (img_rect.height() - scaled_height) / 2 if img_rect.height() > scaled_height else 0
        
        # 調整座標
        if x_offset > 0 or y_offset > 0:
            # 檢查點擊是否在圖像範圍內
            if (x < x_offset or x >= x_offset + scaled_width or 
                y < y_offset or y >= y_offset + scaled_height):
                self.statusBar().showMessage('點擊位置超出圖像範圍')
                return
                
            # 調整座標至圖像內的相對位置
            x = int((x - x_offset) * (self.image_data.shape[1] / scaled_width))
            y = int((y - y_offset) * (self.image_data.shape[0] / scaled_height))
        else:
            # 直接根據縮放比例調整座標
            x = int(x * (self.image_data.shape[1] / scaled_width))
            y = int(y * (self.image_data.shape[0] / scaled_height))
        
        # 確認座標在圖像範圍內
        if 0 <= x < self.image_data.shape[1] and 0 <= y < self.image_data.shape[0]:
            # 獲取像素值
            if len(self.image_data.shape) == 2:  # 灰階
                pixel_value = self.image_data[y, x]
                self.pixel_info.setText(f'像素位置: ({x}, {y})\n像素值: {pixel_value}')
            else:  # RGB或RGBA
                pixel_value = self.image_data[y, x]
                channels = len(pixel_value)
                if channels == 3:
                    r, g, b = pixel_value
                    self.pixel_info.setText(f'像素位置: ({x}, {y})\n'
                                           f'RGB: ({r}, {g}, {b})')
                else:  # RGBA
                    r, g, b, a = pixel_value
                    self.pixel_info.setText(f'像素位置: ({x}, {y})\n'
                                           f'RGBA: ({r}, {g}, {b}, {a})')
            
            self.statusBar().showMessage(f'像素座標: ({x}, {y})')
        else:
            self.statusBar().showMessage('點擊位置超出圖像範圍')
    
    def resizeEvent(self, event):
        """視窗調整大小時重新調整圖像"""
        if self.image_label.pixmap() is not None:
            # 獲取原始圖像
            pixmap = QPixmap.fromImage(self.image_label.pixmap().toImage())
            self.adjust_image_size(pixmap)
        super().resizeEvent(event)
            
def main():
    app = QApplication(sys.argv)
    window = ImageViewerApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()