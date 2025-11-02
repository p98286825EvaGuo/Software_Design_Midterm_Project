import sys
import os
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QPushButton, QLabel, QProgressBar,
                            QMessageBox, QSizePolicy)
from PyQt5.QtGui import QPixmap, QImage, QPalette, QColor
from PyQt5.QtCore import Qt, QSize, QObject, QEvent

class ImageReviewer(QMainWindow):
    def __init__(self):
        super().__init__()
        
        # 設定視窗標題和大小
        self.setWindowTitle("OCTA 影像審核系統")
        self.setMinimumSize(1200, 800)
        
        # 初始化變數
        self.current_index = 0
        self.patient_list = []
        self.keep_list = []
        self.delete_list = []
        
        # 載入影像路徑
        self.load_image_paths()
        
        # 設定使用者介面
        self.setup_ui()
        
        # 啟用視窗大小變更事件
        self.resizeEvent = self.on_resize
        
        # 顯示第一張影像
        if self.patient_list:
            self.show_current_images()
    
    def load_image_paths(self):
        """載入所有影像路徑"""
        # 假設影像存放在 images 資料夾
        image_dir = "images"
        
        # 尋找所有 comparison 影像
        if os.path.exists(image_dir):
            all_files = os.listdir(image_dir)
            # 取得所有包含 comparison.png 的檔案（第一張）
            comp_files = [f for f in all_files if f.endswith("comparison.png")]
            
            # 從檔名擷取病患 ID 和 position
            for f in comp_files:
                parts = f.split('_')
                if len(parts) >= 3:
                    patient_id = parts[0]
                    position = parts[1]
                    
                    # 檢查是否存在第二張影像
                    second_image = f"{patient_id}_{position}_comparison2.png"
                    if second_image in all_files:
                        self.patient_list.append({
                            'patient_id': patient_id,
                            'position': position,
                            'image1': os.path.join(image_dir, f),
                            'image2': os.path.join(image_dir, second_image)
                        })
        
        # 如果沒有找到影像，顯示錯誤訊息
        if not self.patient_list:
            QMessageBox.warning(self, "警告", "找不到影像檔案。請確保影像放在 'images' 資料夾中，且命名格式正確。")
    
    def setup_ui(self):
        """設定使用者介面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(5)  # 減少整體佈局間距
        
        # 顯示資訊的 layout
        info_layout = QHBoxLayout()
        info_layout.setSpacing(5)  # 減少資訊區域間距
        self.info_label = QLabel("病患資訊：")
        self.info_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        info_layout.addWidget(self.info_label)
        self.progress_label = QLabel("進度：0/0")
        self.progress_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        info_layout.addWidget(self.progress_label)
        main_layout.addLayout(info_layout)
        
        # 影像顯示區域 layout（水平排列兩張影像）
        image_layout = QHBoxLayout()
        image_layout.setSpacing(2)  # 減少影像之間的間距
        
        # 影像容器（為了更好地控制影像）
        self.image_container = QWidget()
        self.image_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        image_container_layout = QHBoxLayout(self.image_container)
        image_container_layout.setSpacing(2)  # 影像之間的間距極小
        image_container_layout.setContentsMargins(0, 0, 0, 0)  # 移除容器邊距
        
        # 第一張影像
        self.image_label1 = QLabel()
        self.image_label1.setAlignment(Qt.AlignCenter)
        self.image_label1.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label1.setMinimumSize(600, 600)  # 增加最小尺寸
        image_container_layout.addWidget(self.image_label1)
        
        # 第二張影像
        self.image_label2 = QLabel()
        self.image_label2.setAlignment(Qt.AlignCenter)
        self.image_label2.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label2.setMinimumSize(600, 600)  # 增加最小尺寸
        image_container_layout.addWidget(self.image_label2)
        
        main_layout.addWidget(self.image_container, 1)  # 將容器加入主佈局，並給予更高的拉伸優先級
        
        # 按鈕 layout
        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)  # 調整按鈕之間的間距
        
        # 按鈕容器（為了更好地控制按鈕大小）
        self.button_container = QWidget()
        self.button_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button_container_layout = QHBoxLayout(self.button_container)
        button_container_layout.setContentsMargins(50, 5, 50, 5)  # 左右邊距較大，上下邊距較小
        
        # 上一張按鈕
        self.prev_button = QPushButton("上一張")
        self.prev_button.clicked.connect(self.show_previous)
        self.prev_button.setMinimumSize(120, 40)  # 設定按鈕初始大小
        self.prev_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button_container_layout.addWidget(self.prev_button)
        
        # 刪除按鈕
        self.delete_button = QPushButton("刪除")
        self.delete_button.clicked.connect(lambda: self.process_decision(False))
        self.delete_button.setStyleSheet("background-color: #FF6B6B; font-weight: bold;")
        self.delete_button.setMinimumSize(150, 50)  # 操作按鈕稍大
        self.delete_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button_container_layout.addWidget(self.delete_button)
        
        # 保留按鈕
        self.keep_button = QPushButton("保留")
        self.keep_button.clicked.connect(lambda: self.process_decision(True))
        self.keep_button.setStyleSheet("background-color: #4CAF50; font-weight: bold;")
        self.keep_button.setMinimumSize(150, 50)  # 操作按鈕稍大
        self.keep_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button_container_layout.addWidget(self.keep_button)
        
        # 下一張按鈕
        self.next_button = QPushButton("下一張")
        self.next_button.clicked.connect(self.show_next)
        self.next_button.setMinimumSize(120, 40)  # 設定按鈕初始大小
        self.next_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button_container_layout.addWidget(self.next_button)
        
        main_layout.addWidget(self.button_container)
        
        # 進度條
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimumHeight(20)
        self.progress_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        main_layout.addWidget(self.progress_bar)
        
        # 設定進度條範圍
        if self.patient_list:
            self.progress_bar.setMaximum(len(self.patient_list))
            self.progress_bar.setValue(0)
            self.progress_label.setText(f"進度：0/{len(self.patient_list)}")
    
    def show_current_images(self):
        """顯示目前的影像"""
        if 0 <= self.current_index < len(self.patient_list):
            patient = self.patient_list[self.current_index]
            
            # 更新資訊標籤
            self.info_label.setText(f"病患資訊：ID {patient['patient_id']}, 位置 {patient['position']}")
            
            # 更新進度標籤
            self.progress_label.setText(f"進度：{self.current_index + 1}/{len(self.patient_list)}")
            self.progress_bar.setValue(self.current_index + 1)
            
            # 載入原始影像
            self.original_pixmap1 = QPixmap(patient['image1'])
            self.original_pixmap2 = QPixmap(patient['image2'])
            
            # 顯示及縮放影像
            self.update_image_display()
            
            # 更新按鈕狀態
            self.prev_button.setEnabled(self.current_index > 0)
            self.next_button.setEnabled(self.current_index < len(self.patient_list) - 1)
    
    def update_image_display(self):
        """更新影像顯示（配合視窗大小）"""
        if hasattr(self, 'original_pixmap1') and hasattr(self, 'original_pixmap2'):
            # 計算可用空間
            available_width = self.image_label1.width()
            available_height = self.image_label1.height()
            
            # 設定第一張影像
            if not self.original_pixmap1.isNull():
                # 計算縮放比例，使影像盡可能大但仍符合可用空間
                scaled_pixmap1 = self.original_pixmap1.scaled(available_width, available_height, 
                                                             Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.image_label1.setPixmap(scaled_pixmap1)
            else:
                self.image_label1.setText("無法載入影像")
            
            # 設定第二張影像
            if not self.original_pixmap2.isNull():
                scaled_pixmap2 = self.original_pixmap2.scaled(available_width, available_height, 
                                                             Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.image_label2.setPixmap(scaled_pixmap2)
            else:
                self.image_label2.setText("無法載入影像")
    
    def on_resize(self, event):
        """視窗大小改變時呼叫"""
        # 更新影像顯示以適應新的視窗大小
        self.update_image_display()
        # 處理標準 resize 事件
        super().resizeEvent(event)
    
    def show_previous(self):
        """顯示上一張影像"""
        if self.current_index > 0:
            self.current_index -= 1
            self.show_current_images()
    
    def show_next(self):
        """顯示下一張影像"""
        if self.current_index < len(self.patient_list) - 1:
            self.current_index += 1
            self.show_current_images()
    
    def process_decision(self, keep):
        """處理使用者決定"""
        if 0 <= self.current_index < len(self.patient_list):
            patient = self.patient_list[self.current_index]
            
            # 根據使用者選擇，加入保留或刪除清單
            if keep:
                if patient not in self.keep_list:
                    self.keep_list.append(patient)
                if patient in self.delete_list:
                    self.delete_list.remove(patient)
            else:
                if patient not in self.delete_list:
                    self.delete_list.append(patient)
                if patient in self.keep_list:
                    self.keep_list.remove(patient)
            
            # 自動前往下一張影像
            if self.current_index < len(self.patient_list) - 1:
                self.current_index += 1
                self.show_current_images()
            else:
                # 已到達最後一張影像，詢問是否儲存結果
                QMessageBox.information(self, "完成", "已檢視所有影像。")
                self.save_results()
    
    def save_results(self):
        """儲存結果"""
        try:
            # 準備保留的資料
            keep_data = []
            for patient in self.keep_list:
                keep_data.append({
                    'RecordNumber': patient['patient_id'],
                    'position': patient['position']
                })
            
            # 準備刪除的資料
            delete_data = []
            for patient in self.delete_list:
                delete_data.append({
                    'RecordNumber': patient['patient_id'],
                    'position': patient['position']
                })
            
            # 儲存為 Excel 檔案
            if keep_data:
                keep_df = pd.DataFrame(keep_data)
                keep_df.to_excel('0503_keep.xlsx', index=False)
            
            if delete_data:
                delete_df = pd.DataFrame(delete_data)
                delete_df.to_excel('0503_delete.xlsx', index=False)
            
            QMessageBox.information(self, "成功", f"已成功儲存結果！\n保留: {len(keep_data)} 位病患\n刪除: {len(delete_data)} 位病患")
        
        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"儲存結果時發生錯誤：{str(e)}")

# 工具函數：協助處理鍵盤快捷鍵
class KeyPressEater(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        
    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress:
            # 按空白鍵 - 保留
            if event.key() == Qt.Key_Space:
                window = self.parent()
                window.process_decision(True)
                return True
            # 按 D 鍵 - 刪除
            elif event.key() == Qt.Key_D:
                window = self.parent()
                window.process_decision(False)
                return True
            # 按左箭頭 - 上一張
            elif event.key() == Qt.Key_Left:
                window = self.parent()
                window.show_previous()
                return True
            # 按右箭頭 - 下一張
            elif event.key() == Qt.Key_Right:
                window = self.parent()
                window.show_next()
                return True
        return super().eventFilter(obj, event)

# 程式入口點
if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 設定全域風格
    app.setStyle("Fusion")
    
    # 設定深色主題
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(45, 45, 45))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.AlternateBase, QColor(45, 45, 45))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(60, 60, 60))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)
    
    window = ImageReviewer()
    
    # 安裝事件過濾器來處理鍵盤快捷鍵
    key_eater = KeyPressEater(window)
    window.installEventFilter(key_eater)
    
    # 顯示視窗
    window.show()
    
    # 初始設為全螢幕，讓影像能盡量大
    # window.showMaximized()  # 取消註解以啟用全螢幕
    
    sys.exit(app.exec_())