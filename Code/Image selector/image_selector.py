import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton, 
                            QVBoxLayout, QHBoxLayout, QWidget, QFileDialog,
                            QMessageBox, QGroupBox, QGridLayout)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
import pandas as pd
import re

class CombinedImageViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.image_folder = None
        self.image_files = []
        self.current_index = 0
        
        # 初始化 Excel 檔案
        self.keep_df = pd.DataFrame(columns=['RecordNumber', 'position', 'clinic_0', 'clinic_3'])
        self.delete_df = pd.DataFrame(columns=['RecordNumber', 'position', 'clinic_0', 'clinic_3'])
        
        self.init_ui()
        self.select_folder()
        
    def init_ui(self):
        # 設定主視窗
        self.setWindowTitle('組合影像檢視與篩選工具')
        self.setGeometry(100, 100, 1200, 1000)
        
        # 建立中央 widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 建立主垂直布局
        main_layout = QVBoxLayout()
        
        # 資料夾選擇區域
        folder_layout = QHBoxLayout()
        self.folder_button = QPushButton('選擇組合影像資料夾')
        self.folder_button.clicked.connect(self.select_folder)
        folder_layout.addWidget(self.folder_button)
        
        # 顯示當前資料夾路徑
        self.folder_path_label = QLabel('尚未選擇資料夾')
        folder_layout.addWidget(self.folder_path_label, 1)  # 讓標籤佔據更多空間
        
        main_layout.addLayout(folder_layout)
        
        # 影像顯示區域
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(800, 600)
        main_layout.addWidget(self.image_label)
        
        # 影像資訊區域
        info_box = QGroupBox("影像資訊")
        info_layout = QGridLayout()
        
        # 檔案名稱顯示
        info_layout.addWidget(QLabel("檔案名稱:"), 0, 0)
        self.filename_label = QLabel()
        info_layout.addWidget(self.filename_label, 0, 1)
        
        # RecordNumber 顯示
        info_layout.addWidget(QLabel("RecordNumber:"), 1, 0)
        self.record_num_label = QLabel()
        info_layout.addWidget(self.record_num_label, 1, 1)
        
        # Position 顯示
        info_layout.addWidget(QLabel("Position:"), 1, 2)
        self.position_label = QLabel()
        info_layout.addWidget(self.position_label, 1, 3)
        
        # Clinic_0 顯示
        info_layout.addWidget(QLabel("Clinic_0:"), 2, 0)
        self.clinic_0_label = QLabel()
        info_layout.addWidget(self.clinic_0_label, 2, 1)
        
        # Clinic_3 顯示
        info_layout.addWidget(QLabel("Clinic_3:"), 2, 2)
        self.clinic_3_label = QLabel()
        info_layout.addWidget(self.clinic_3_label, 2, 3)
        
        # 進度顯示
        info_layout.addWidget(QLabel("進度:"), 3, 0)
        self.progress_label = QLabel()
        info_layout.addWidget(self.progress_label, 3, 1, 1, 3)
        
        info_box.setLayout(info_layout)
        main_layout.addWidget(info_box)
        
        # 按鈕區域
        button_layout = QHBoxLayout()
        
        # 上一張按鈕
        self.prev_button = QPushButton('上一張 (←)')
        self.prev_button.clicked.connect(self.show_previous)
        self.prev_button.setShortcut(Qt.Key_Left)
        button_layout.addWidget(self.prev_button)
        
        # 保留按鈕
        self.keep_button = QPushButton('保留 (K)')
        self.keep_button.clicked.connect(self.keep_image)
        self.keep_button.setShortcut('K')
        self.keep_button.setStyleSheet('background-color: #99ff99; font-weight: bold; font-size: 14px;')
        button_layout.addWidget(self.keep_button)
        
        # 刪除按鈕
        self.delete_button = QPushButton('刪除 (D)')
        self.delete_button.clicked.connect(self.delete_image)
        self.delete_button.setShortcut('D')
        self.delete_button.setStyleSheet('background-color: #ff9999; font-weight: bold; font-size: 14px;')
        button_layout.addWidget(self.delete_button)
        
        # 下一張按鈕
        self.next_button = QPushButton('下一張 (→)')
        self.next_button.clicked.connect(self.show_next)
        self.next_button.setShortcut(Qt.Key_Right)
        button_layout.addWidget(self.next_button)
        
        # 儲存結果按鈕
        self.save_button = QPushButton('儲存結果 (S)')
        self.save_button.clicked.connect(self.save_results)
        self.save_button.setShortcut('S')
        self.save_button.setStyleSheet('background-color: #99ccff; font-weight: bold;')
        button_layout.addWidget(self.save_button)
        
        # 結束按鈕
        self.exit_button = QPushButton('結束 (Esc)')
        self.exit_button.clicked.connect(self.close)
        self.exit_button.setShortcut(Qt.Key_Escape)
        self.exit_button.setStyleSheet('background-color: #ffcc99; font-weight: bold;')
        button_layout.addWidget(self.exit_button)
        
        main_layout.addLayout(button_layout)
        
        # 設定按鈕間距與大小
        for button in [self.prev_button, self.keep_button, self.delete_button, 
                       self.next_button, self.save_button, self.exit_button]:
            button.setMinimumHeight(50)
        
        central_widget.setLayout(main_layout)
        
        # 初始化按鈕狀態
        self.set_buttons_enabled(False)
        
        # 建立狀態欄
        self.statusBar().showMessage('準備就緒')
    
    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, '選擇組合影像資料夾')
        if folder:
            self.image_folder = folder
            self.folder_path_label.setText(folder)
            
            # 過濾出PNG檔案
            self.image_files = [f for f in os.listdir(folder) if f.endswith('.png') and '_combined.png' in f]
            
            if self.image_files:
                # 載入現有的保留和刪除清單
                self.load_existing_lists()
                
                # 排序檔案名稱
                self.image_files.sort()
                
                # 找出第一個尚未處理的影像
                self.find_first_unprocessed()
                
                self.load_current_image()
                self.set_buttons_enabled(True)
                
                self.statusBar().showMessage(f'已載入 {len(self.image_files)} 張影像')
            else:
                QMessageBox.warning(self, '警告', '選擇的資料夾中沒有合適的組合影像檔')
                self.set_buttons_enabled(False)
    
    def load_existing_lists(self):
        """載入現有的保留和刪除清單"""
        try:
            if os.path.exists('keep_list.xlsx'):
                self.keep_df = pd.read_excel('keep_list.xlsx')
                print(f"已載入 {len(self.keep_df)} 筆保留記錄")
                self.statusBar().showMessage(f'已載入 {len(self.keep_df)} 筆保留記錄', 2000)
            
            if os.path.exists('delete_list.xlsx'):
                self.delete_df = pd.read_excel('delete_list.xlsx')
                print(f"已載入 {len(self.delete_df)} 筆刪除記錄")
                self.statusBar().showMessage(f'已載入 {len(self.delete_df)} 筆刪除記錄', 2000)
        except Exception as e:
            QMessageBox.warning(self, '警告', f'載入現有清單時發生錯誤：{str(e)}')
    
    def find_first_unprocessed(self):
        """找出第一個尚未處理的影像"""
        processed_records = set()
        
        # 合併已處理的記錄號碼
        for df in [self.keep_df, self.delete_df]:
            if not df.empty and 'RecordNumber' in df.columns and 'position' in df.columns:
                for _, row in df.iterrows():
                    record_num = str(row['RecordNumber']).zfill(8) if isinstance(row['RecordNumber'], (int, float)) else str(row['RecordNumber'])
                    position = str(row['position'])
                    processed_records.add(f"{record_num}_{position}")
        
        # 找出第一個尚未處理的影像
        for i, filename in enumerate(self.image_files):
            file_info = self.parse_combined_filename(filename)
            if file_info:
                record_key = f"{file_info['record_num']}_{file_info['position']}"
                if record_key not in processed_records:
                    self.current_index = i
                    print(f"找到第一個未處理的影像：{filename}")
                    return
        
        # 如果全部都已處理，則從第一張開始
        self.current_index = 0
        print("所有影像都已處理過，從第一張開始")
    
    def set_buttons_enabled(self, enabled):
        self.prev_button.setEnabled(enabled)
        self.next_button.setEnabled(enabled)
        self.keep_button.setEnabled(enabled)
        self.delete_button.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
    
    def parse_combined_filename(self, filename):
        """解析組合影像的檔名以提取資訊"""
        # 檔名格式：RecordNumber_position_combined.png
        pattern = r'(\d+)_([LR])_combined\.png'
        match = re.match(pattern, filename)
        
        if match:
            record_num = match.group(1)
            position = match.group(2)
            
            # 從原始Excel中查找clinic_0和clinic_3
            try:
                if os.path.exists('common_records_result.xlsx'):
                    df = pd.read_excel('common_records_result.xlsx', dtype=str)
                    # 尋找對應的記錄
                    record = df[(df['RecordNumber'].astype(str) == record_num) & (df['position'] == position)]
                    if not record.empty:
                        clinic_0 = str(record['clinic_0'].values[0])
                        clinic_3 = str(record['clinic_3'].values[0])
                        return {
                            'record_num': record_num,
                            'position': position,
                            'clinic_0': clinic_0,
                            'clinic_3': clinic_3
                        }
            except Exception as e:
                print(f"查找clinic日期時發生錯誤：{str(e)}")
            
            # 如果找不到或發生錯誤，僅返回已知資訊
            return {
                'record_num': record_num,
                'position': position,
                'clinic_0': 'unknown',
                'clinic_3': 'unknown'
            }
        
        return None
    
    def load_current_image(self):
        if not self.image_files or self.current_index >= len(self.image_files):
            return
            
        try:
            # 載入影像
            image_path = os.path.join(self.image_folder, self.image_files[self.current_index])
            pixmap = QPixmap(image_path)
            
            # 調整影像大小以適應視窗
            scaled_pixmap = pixmap.scaled(1000, 800, Qt.KeepAspectRatio)
            self.image_label.setPixmap(scaled_pixmap)
            
            # 更新檔案資訊
            current_file = self.image_files[self.current_index]
            self.filename_label.setText(current_file)
            
            # 提取並顯示記錄資訊
            file_info = self.parse_combined_filename(current_file)
            if file_info:
                self.record_num_label.setText(file_info['record_num'])
                self.position_label.setText(file_info['position'])
                self.clinic_0_label.setText(file_info['clinic_0'])
                self.clinic_3_label.setText(file_info['clinic_3'])
            
            # 更新進度
            self.progress_label.setText(f'{self.current_index + 1}/{len(self.image_files)}')
            
            # 檢查這張影像是否已經被標記
            already_marked = self.is_image_already_marked(file_info)
            if already_marked:
                self.progress_label.setText(f'{self.current_index + 1}/{len(self.image_files)} ({already_marked})')
            
            # 更新按鈕狀態
            self.prev_button.setEnabled(self.current_index > 0)
            self.next_button.setEnabled(self.current_index < len(self.image_files) - 1)
            
            # 更新狀態欄
            self.statusBar().showMessage(f'正在檢視第 {self.current_index + 1} 張，共 {len(self.image_files)} 張')
            
        except Exception as e:
            QMessageBox.warning(self, '錯誤', f'載入影像時發生錯誤：{str(e)}')
    
    def is_image_already_marked(self, file_info):
        """檢查此影像是否已經被標記為保留或刪除"""
        if not file_info:
            return False
            
        record_num = file_info['record_num']
        position = file_info['position']
        
        # 檢查保留清單
        if not self.keep_df.empty:
            # 轉換為字串進行比較
            keep_match = self.keep_df[(self.keep_df['RecordNumber'].astype(str) == record_num) & 
                                       (self.keep_df['position'] == position)]
            if not keep_match.empty:
                return "已標記為保留"
        
        # 檢查刪除清單
        if not self.delete_df.empty:
            # 轉換為字串進行比較
            delete_match = self.delete_df[(self.delete_df['RecordNumber'].astype(str) == record_num) & 
                                          (self.delete_df['position'] == position)]
            if not delete_match.empty:
                return "已標記為刪除"
        
        return False
    
    def show_previous(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_image()
    
    def show_next(self):
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.load_current_image()
    
    def save_to_excel(self, df, filename):
        try:
            df.to_excel(filename, index=False)
            print(f"已儲存 {len(df)} 筆記錄到 {filename}")
            return True
        except Exception as e:
            QMessageBox.warning(self, '錯誤', f'儲存 Excel 時發生錯誤：{str(e)}')
            return False
    
    def get_current_image_info(self):
        """獲取當前影像的資訊"""
        if not self.image_files:
            return None
            
        current_file = self.image_files[self.current_index]
        return self.parse_combined_filename(current_file)
    
    def process_image(self, target_df, list_name):
        """處理影像（保留或刪除）"""
        file_info = self.get_current_image_info()
        if not file_info:
            return False
            
        # 檢查是否已經在另一個清單中
        other_df = self.delete_df if target_df is self.keep_df else self.keep_df
        other_list_name = "刪除" if target_df is self.keep_df else "保留"
        
        # 檢查是否已在另一清單中
        match_in_other = other_df[(other_df['RecordNumber'].astype(str) == file_info['record_num']) & 
                                 (other_df['position'] == file_info['position'])]
        
        if not match_in_other.empty:
            reply = QMessageBox.question(self, '確認', 
                f"此影像已標記為{other_list_name}，是否改為{list_name}？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                
            if reply == QMessageBox.Yes:
                # 從其他清單中移除
                other_df = other_df.drop(match_in_other.index)
                if target_df is self.keep_df:
                    self.delete_df = other_df
                    self.save_to_excel(self.delete_df, 'delete_list.xlsx')
                else:
                    self.keep_df = other_df
                    self.save_to_excel(self.keep_df, 'keep_list.xlsx')
            else:
                return False
        
        # 檢查是否已在目標清單中
        match_in_target = target_df[(target_df['RecordNumber'].astype(str) == file_info['record_num']) & 
                                   (target_df['position'] == file_info['position'])]
        
        if match_in_target.empty:
            # 添加到目標清單
            new_row = pd.DataFrame({
                'RecordNumber': [file_info['record_num']],
                'position': [file_info['position']],
                'clinic_0': [file_info['clinic_0']],
                'clinic_3': [file_info['clinic_3']]
            })
            
            if target_df is self.keep_df:
                self.keep_df = pd.concat([self.keep_df, new_row], ignore_index=True)
                success = self.save_to_excel(self.keep_df, 'keep_list.xlsx')
                print(f"已將記錄 {file_info['record_num']}_{file_info['position']} 添加到保留清單，結果: {'成功' if success else '失敗'}")
            else:
                self.delete_df = pd.concat([self.delete_df, new_row], ignore_index=True)
                success = self.save_to_excel(self.delete_df, 'delete_list.xlsx')
                print(f"已將記錄 {file_info['record_num']}_{file_info['position']} 添加到刪除清單，結果: {'成功' if success else '失敗'}")
        
        return True
    
    def keep_image(self):
        """標記當前影像為保留"""
        if self.process_image(self.keep_df, "保留"):
            # 顯示成功訊息
            self.statusBar().showMessage('已標記為保留', 2000)
            # 自動前進到下一張
            self.show_next()
    
    def delete_image(self):
        """標記當前影像為刪除"""
        if self.process_image(self.delete_df, "刪除"):
            # 顯示成功訊息
            self.statusBar().showMessage('已標記為刪除', 2000)
            # 自動前進到下一張
            self.show_next()
    
    def save_results(self):
        """手動儲存結果"""
        keep_saved = self.save_to_excel(self.keep_df, 'keep_list.xlsx')
        delete_saved = self.save_to_excel(self.delete_df, 'delete_list.xlsx')
        
        if keep_saved and delete_saved:
            QMessageBox.information(self, '成功', 
                f'已儲存 {len(self.keep_df)} 筆保留記錄和 {len(self.delete_df)} 筆刪除記錄')
    
    def closeEvent(self, event):
        """關閉視窗時的事件"""
        try:
            # 儲存結果
            keep_saved = self.save_to_excel(self.keep_df, 'keep_list.xlsx')
            delete_saved = self.save_to_excel(self.delete_df, 'delete_list.xlsx')
            
            # 顯示統計資訊
            QMessageBox.information(self, '統計資訊', 
                f'已處理 {len(self.keep_df) + len(self.delete_df)} / {len(self.image_files)} 張影像\n'
                f'保留: {len(self.keep_df)} 張\n'
                f'刪除: {len(self.delete_df)} 張')
        except Exception as e:
            QMessageBox.warning(self, '錯誤', f'關閉程式時儲存檔案發生錯誤：{str(e)}')
        
        event.accept()

def main():
    # 設定高DPI支援
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)
    viewer = CombinedImageViewer()
    viewer.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()