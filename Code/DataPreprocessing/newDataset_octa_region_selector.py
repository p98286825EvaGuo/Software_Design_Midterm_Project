import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import json
import os

class OCTARegionSelector:
    def __init__(self, root):
        self.root = root
        self.root.title("OCTA影像區域選擇工具")
        self.root.geometry("1400x900")
        
        # 初始化變數
        self.image = None
        self.photo = None
        self.canvas_image = None
        self.scale_factor = 1.0
        self.zoom_factor = 1.0
        
        # 選擇區域相關變數
        self.selecting = False
        self.start_x = 0
        self.start_y = 0
        self.current_rect = None
        self.regions = []  # 儲存選擇的區域 [(x1, y1, x2, y2), ...]
        self.region_rects = []  # 儲存canvas上的矩形物件
        
        # 建立介面
        self.create_widgets()
        
    def create_widgets(self):
        # 主要框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 控制面板
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 按鈕
        ttk.Button(control_frame, text="載入影像", command=self.load_image).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="放大", command=self.zoom_in).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="縮小", command=self.zoom_out).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="重置縮放", command=self.zoom_reset).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="清除選擇", command=self.clear_regions).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="保存座標", command=self.save_coordinates).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="載入座標", command=self.load_coordinates).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="預覽裁切", command=self.preview_crops).pack(side=tk.LEFT, padx=(0, 5))
        
        # 右側資訊標籤
        info_frame = ttk.Frame(control_frame)
        info_frame.pack(side=tk.RIGHT)
        
        # 當前方框大小標籤
        self.size_label = ttk.Label(info_frame, text="", foreground="red", font=("Arial", 10, "bold"))
        self.size_label.pack(side=tk.RIGHT, padx=(0, 10))
        
        # 縮放比例標籤
        self.zoom_label = ttk.Label(info_frame, text="縮放: 100%")
        self.zoom_label.pack(side=tk.RIGHT, padx=(0, 10))
        
        # 狀態標籤
        self.status_label = ttk.Label(info_frame, text="請載入影像開始選擇區域")
        self.status_label.pack(side=tk.RIGHT, padx=(0, 10))
        
        # 畫布框架
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        # 建立畫布和滾動條
        self.canvas = tk.Canvas(canvas_frame, bg='white')
        h_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        v_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        
        self.canvas.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
        
        # 佈局滾動條和畫布
        self.canvas.grid(row=0, column=0, sticky="nsew")
        h_scrollbar.grid(row=1, column=0, sticky="ew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)
        
        # 綁定滑鼠事件
        self.canvas.bind("<Button-1>", self.start_selection)
        self.canvas.bind("<B1-Motion>", self.update_selection)
        self.canvas.bind("<ButtonRelease-1>", self.end_selection)
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)  # Windows
        self.canvas.bind("<Button-4>", self.on_mousewheel)    # Linux/Mac
        self.canvas.bind("<Button-5>", self.on_mousewheel)    # Linux/Mac
        
        # 綁定鍵盤事件
        self.root.bind("<KeyPress-plus>", lambda e: self.zoom_in())
        self.root.bind("<KeyPress-minus>", lambda e: self.zoom_out())
        self.root.bind("<KeyPress-0>", lambda e: self.zoom_reset())
        self.root.focus_set()
        
    def load_image(self):
        """載入影像"""
        file_path = filedialog.askopenfilename(
            title="選擇OCTA影像",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff")]
        )
        
        if file_path:
            try:
                # 使用numpy和cv2讀取包含中文路徑的影像
                import numpy as np
                
                # 方法1: 使用numpy讀取二進制數據
                with open(file_path, 'rb') as f:
                    image_data = f.read()
                
                # 轉換為numpy array
                image_array = np.frombuffer(image_data, np.uint8)
                
                # 使用cv2解碼
                self.image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                
                if self.image is None:
                    raise ValueError("無法解碼影像檔案")
                
                # 轉換顏色空間
                self.image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
                
                print(f"成功載入影像: {file_path}")
                print(f"影像尺寸: {self.image.shape}")
                
            except Exception as e:
                messagebox.showerror("錯誤", f"無法載入影像檔案:\n{str(e)}\n\n請確認:\n1. 檔案路徑正確\n2. 檔案格式支援\n3. 檔案未損壞")
                return
                
            # 計算縮放比例以適應畫布
            max_width, max_height = 1200, 700
            h, w = self.image.shape[:2]
            
            scale_w = max_width / w
            scale_h = max_height / h
            self.scale_factor = min(scale_w, scale_h, 1.0)  # 不放大，只縮小
            self.zoom_factor = 1.0  # 重置縮放
            
            # 更新顯示
            self.update_image_display()
            
            # 清除之前的選擇
            self.clear_regions()
            
            self.status_label.config(text=f"影像已載入 ({w}x{h}) - 請框選兩個正方形區域")
            self.zoom_label.config(text=f"縮放: {int(self.zoom_factor * 100)}%")
            
    def update_image_display(self):
        """更新影像顯示"""
        if self.image is None:
            return
            
        h, w = self.image.shape[:2]
        
        # 計算總縮放比例
        total_scale = self.scale_factor * self.zoom_factor
        
        # 縮放影像以顯示
        display_w = int(w * total_scale)
        display_h = int(h * total_scale)
        display_image = cv2.resize(self.image, (display_w, display_h))
        
        # 轉換為PIL格式並顯示
        pil_image = Image.fromarray(display_image)
        self.photo = ImageTk.PhotoImage(pil_image)
        
        # 更新畫布
        self.canvas.delete("all")
        self.canvas_image = self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        
        # 重新繪製現有的區域
        self.redraw_regions()
        
    def redraw_regions(self):
        """重新繪製已選擇的區域"""
        self.region_rects.clear()
        
        if self.image is not None:
            total_scale = self.scale_factor * self.zoom_factor
            
            for i, (x1, y1, x2, y2) in enumerate(self.regions):
                # 轉換為畫布座標
                canvas_x1 = x1 * total_scale
                canvas_y1 = y1 * total_scale
                canvas_x2 = x2 * total_scale
                canvas_y2 = y2 * total_scale
                
                rect = self.canvas.create_rectangle(
                    canvas_x1, canvas_y1, canvas_x2, canvas_y2,
                    outline='green', width=3, fill='', stipple='gray50'
                )
                self.region_rects.append(rect)
                
    def zoom_in(self):
        """放大"""
        if self.image is None:
            return
        self.zoom_factor = min(self.zoom_factor * 1.2, 5.0)  # 最大放大5倍
        self.update_image_display()
        self.zoom_label.config(text=f"縮放: {int(self.zoom_factor * 100)}%")
        
    def zoom_out(self):
        """縮小"""
        if self.image is None:
            return
        self.zoom_factor = max(self.zoom_factor / 1.2, 0.1)  # 最小縮小到10%
        self.update_image_display()
        self.zoom_label.config(text=f"縮放: {int(self.zoom_factor * 100)}%")
        
    def zoom_reset(self):
        """重置縮放"""
        if self.image is None:
            return
        self.zoom_factor = 1.0
        self.update_image_display()
        self.zoom_label.config(text=f"縮放: {int(self.zoom_factor * 100)}%")
        
    def on_mousewheel(self, event):
        """滑鼠滾輪縮放"""
        if self.image is None:
            return
            
        # 根據不同平台處理滾輪事件
        if event.delta:  # Windows
            delta = event.delta / 120
        elif event.num == 4:  # Linux/Mac 向上滾動
            delta = 1
        elif event.num == 5:  # Linux/Mac 向下滾動
            delta = -1
        else:
            return
            
        # 縮放
        if delta > 0:
            self.zoom_factor = min(self.zoom_factor * 1.1, 5.0)
        else:
            self.zoom_factor = max(self.zoom_factor / 1.1, 0.1)
            
        self.update_image_display()
        self.zoom_label.config(text=f"縮放: {int(self.zoom_factor * 100)}%")
            
    def start_selection(self, event):
        """開始選擇區域"""
        if self.image is None:
            return
            
        if len(self.regions) >= 2:
            messagebox.showwarning("警告", "最多只能選擇兩個區域！")
            return
            
        # 獲取畫布上的座標
        self.start_x = self.canvas.canvasx(event.x)
        self.start_y = self.canvas.canvasy(event.y)
        self.selecting = True
        
    def update_selection(self, event):
        """更新選擇區域"""
        if not self.selecting:
            return
            
        # 獲取當前座標
        current_x = self.canvas.canvasx(event.x)
        current_y = self.canvas.canvasy(event.y)
        
        # 計算正方形大小（以較小的邊為準）
        width = abs(current_x - self.start_x)
        height = abs(current_y - self.start_y)
        size = min(width, height)
        
        # 確定正方形的座標
        if current_x >= self.start_x:
            x2 = self.start_x + size
        else:
            x2 = self.start_x - size
            
        if current_y >= self.start_y:
            y2 = self.start_y + size
        else:
            y2 = self.start_y - size
        
        # 刪除之前的臨時矩形
        if self.current_rect:
            self.canvas.delete(self.current_rect)
            
        # 繪製新的矩形
        self.current_rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, x2, y2,
            outline='red', width=2, fill='', stipple='gray50'
        )
        
        # 計算實際影像中的方框大小並顯示
        total_scale = self.scale_factor * self.zoom_factor
        real_size = int(size / total_scale)
        self.size_label.config(text=f"方框大小: {real_size}x{real_size}")
        
    def end_selection(self, event):
        """結束選擇區域"""
        if not self.selecting:
            return
            
        self.selecting = False
        
        # 獲取最終座標
        current_x = self.canvas.canvasx(event.x)
        current_y = self.canvas.canvasy(event.y)
        
        # 計算正方形大小
        width = abs(current_x - self.start_x)
        height = abs(current_y - self.start_y)
        size = min(width, height)
        
        # 確保最小大小
        if size < 20:
            if self.current_rect:
                self.canvas.delete(self.current_rect)
                self.current_rect = None
            self.size_label.config(text="")
            return
            
        # 計算實際影像座標（考慮縮放比例）
        total_scale = self.scale_factor * self.zoom_factor
        real_x1 = int(min(self.start_x, current_x) / total_scale)
        real_y1 = int(min(self.start_y, current_y) / total_scale)
        real_size = int(size / total_scale)
        
        # 確保座標在影像範圍內
        h, w = self.image.shape[:2]
        real_x1 = max(0, min(real_x1, w - real_size))
        real_y1 = max(0, min(real_y1, h - real_size))
        real_x2 = real_x1 + real_size
        real_y2 = real_y1 + real_size
        
        # 保存區域座標
        self.regions.append((real_x1, real_y1, real_x2, real_y2))
        
        # 保存畫布上的矩形
        if self.current_rect:
            self.region_rects.append(self.current_rect)
            # 更改顏色表示已確認
            self.canvas.itemconfig(self.current_rect, outline='green', width=3)
            self.current_rect = None
            
        # 更新狀態
        self.status_label.config(
            text=f"已選擇 {len(self.regions)}/2 個區域 - 區域{len(self.regions)}: ({real_x1},{real_y1}) 大小:{real_size}x{real_size}"
        )
        # 清除方框大小顯示
        self.size_label.config(text="")
        
    def clear_regions(self):
        """清除所有選擇的區域"""
        self.regions.clear()
        for rect in self.region_rects:
            self.canvas.delete(rect)
        self.region_rects.clear()
        
        if self.current_rect:
            self.canvas.delete(self.current_rect)
            self.current_rect = None
            
        self.selecting = False
        self.status_label.config(text="已清除所有選擇")
        self.size_label.config(text="")
        
    def save_coordinates(self):
        """保存座標到檔案"""
        if len(self.regions) != 2:
            messagebox.showwarning("警告", "請先選擇兩個區域！")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="保存座標檔案",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")]
        )
        
        if file_path:
            coordinates_data = {
                "regions": self.regions,
                "image_shape": self.image.shape[:2] if self.image is not None else None,
                "description": "OCTA影像裁切區域座標 - 格式: (x1, y1, x2, y2)"
            }
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(coordinates_data, f, indent=2, ensure_ascii=False)
                
            messagebox.showinfo("成功", f"座標已保存至: {file_path}")
            
    def load_coordinates(self):
        """從檔案載入座標"""
        file_path = filedialog.askopenfilename(
            title="載入座標檔案",
            filetypes=[("JSON files", "*.json")]
        )
        
        if file_path:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                self.clear_regions()
                self.regions = data.get("regions", [])
                
                # 在畫布上重新繪製區域
                if self.image is not None:
                    total_scale = self.scale_factor * self.zoom_factor
                    
                    for i, (x1, y1, x2, y2) in enumerate(self.regions):
                        # 轉換為畫布座標
                        canvas_x1 = x1 * total_scale
                        canvas_y1 = y1 * total_scale
                        canvas_x2 = x2 * total_scale
                        canvas_y2 = y2 * total_scale
                        
                        rect = self.canvas.create_rectangle(
                            canvas_x1, canvas_y1, canvas_x2, canvas_y2,
                            outline='green', width=3, fill='', stipple='gray50'
                        )
                        self.region_rects.append(rect)
                        
                self.status_label.config(text=f"已載入 {len(self.regions)} 個區域座標")
                messagebox.showinfo("成功", "座標載入成功！")
                
            except Exception as e:
                messagebox.showerror("錯誤", f"載入座標失敗: {str(e)}")
                
    def preview_crops(self):
        """預覽裁切結果"""
        if self.image is None or len(self.regions) != 2:
            messagebox.showwarning("警告", "請先載入影像並選擇兩個區域！")
            return
            
        # 建立預覽視窗
        preview_window = tk.Toplevel(self.root)
        preview_window.title("裁切預覽")
        preview_window.geometry("800x500")
        
        # 裁切並縮放圖片
        crops = []
        for i, (x1, y1, x2, y2) in enumerate(self.regions):
            # 裁切
            crop = self.image[y1:y2, x1:x2]
            # 縮放至314x314
            crop_resized = cv2.resize(crop, (314, 314))
            crops.append(crop_resized)
            
        # 顯示預覽
        for i, crop in enumerate(crops):
            frame = ttk.LabelFrame(preview_window, text=f"區域 {i+1} (314x314)")
            frame.pack(side=tk.LEFT, padx=10, pady=10)
            
            # 轉換為PIL並顯示
            pil_crop = Image.fromarray(crop)
            photo_crop = ImageTk.PhotoImage(pil_crop)
            
            label = ttk.Label(frame, image=photo_crop)
            label.image = photo_crop  # 保持引用
            label.pack(padx=5, pady=5)
            
        # 顯示座標資訊
        info_frame = ttk.Frame(preview_window)
        info_frame.pack(fill=tk.X, padx=10, pady=5)
        
        info_text = "裁切座標資訊:\n"
        for i, (x1, y1, x2, y2) in enumerate(self.regions):
            info_text += f"區域 {i+1}: ({x1}, {y1}) -> ({x2}, {y2}) 大小: {x2-x1}x{y2-y1}\n"
            
        ttk.Label(info_frame, text=info_text, justify=tk.LEFT).pack()

def main():
    root = tk.Tk()
    app = OCTARegionSelector(root)
    root.mainloop()

if __name__ == "__main__":
    main()