# Label Refinement Refactoring

## 概述

此重構將原始的 `reLabel` 類別重構為更清晰、可維護的程式碼，使用**策略設計模式 (Strategy Design Pattern)** 來分離不同的處理方法。

## 檔案結構

```
DataPreprocessing/
├── relabels.py                              # 原始實作 (保持不變)
├── label_refiner.py                         # 重構後的主類別
├── refinement_strategies.py                 # 策略模式實作
├── tests/test_LabelRefiner_class.py         # 單元測試
└── LabelRefiner_refactoring_README.md       # 本文件
```

## 主要改進

### 1. 類別重命名
- **原始**: `reLabel` → **重構**: `LabelRefiner`
- 解決 **Operation Class Code Smell**，新名稱更能表達類別的職責

### 2. 修正拼寫錯誤
- `mathod` → `method`
- `intput_dir` → `input_dir`
- 提高程式碼可讀性

### 3. 方法拆分
原本的 `relabel()` 方法超過 50 行，現在拆分為：
- `refine_labels()` - 主要入口點
- `_process_layer()` - 處理單一圖層
- `_setup_directories()` - 設置目錄結構
- `_process_single_image()` - 處理單一影像
- `_load_and_resize_image()` - 載入和調整影像大小
- `_save_results()` - 儲存處理結果

### 4. 策略設計模式

#### 策略介面
```python
class RefinementStrategy(ABC):
    @abstractmethod
    def refine(self, image, label, **kwargs) -> dict:
        pass
    
    @abstractmethod
    def get_output_subdirectories(self) -> list:
        pass
```

#### 具體策略
1. **ThresholdRefinementStrategy** - Otsu 閾值法
2. **ConnectedComponentRefinementStrategy** - 連通域分析法

#### 策略工廠
```python
StrategyFactory.create_strategy('threshold')
StrategyFactory.create_strategy('connectedComponent')
```

### 5. 消除魔術數字
定義為類別常數：
```python
class LabelRefiner:
    IMAGE_SIZE = (304, 304)
    DEFAULT_MIN_AREA = 50
    DEFAULT_LAYERS = {"4": "CC"}

class ConnectedComponentRefinementStrategy:
    BILATERAL_FILTER_D = 3
    CLAHE_CLIP_LIMIT = 1.5
    # ... 等
```

### 6. 使用 pathlib.Path
- 原始使用字串拼接: `self.path + '/' + output_name + '_' + ...`
- 重構使用 Path 物件: `self.base_path / output_name / 'images'`

### 7. 加入型別提示
```python
def refine_labels(
    self,
    output_name: str,
    method: str = 'threshold',
    min_area: int = DEFAULT_MIN_AREA
) -> None:
```

## 使用方式

### 原始版本
```python
from relabels import reLabel

label = reLabel(PATH_BASE)
label.relabel(OUTPUT_NAME, mathod='connectedComponent', min_area=50)
```

### 重構版本
```python
from label_refiner import LabelRefiner

refiner = LabelRefiner(PATH_BASE)
refiner.refine_labels(OUTPUT_NAME, method='connectedComponent', min_area=50)
```

## 執行測試

### 測試總覽

測試套件包含 **3 個測試類別**，全面驗證重構的正確性：

1. **TestRefinementStrategies** (8 個測試) - 策略功能測試
2. **TestLabelRefinerClass** (3 個測試) - 類別功能測試
3. **TestRefactoringEquivalence** (2 個測試) - 等價性測試

### 詳細測試案例

#### 1️⃣ TestRefinementStrategies - 策略模式測試

**`test_threshold_strategy_basic`**
- **測試目的**: 驗證閾值策略返回正確的輸出結構
- **驗證項目**: 
  - 返回字典包含 `refined_label` 鍵
  - 輸出形狀和資料型別正確

**`test_threshold_strategy_removes_background`**
- **測試目的**: 驗證閾值策略能正確移除背景
- **測試場景**: 影像只有部分區域有訊號，標註覆蓋全部
- **預期結果**: 背景區域的標註被移除（精煉後像素總和 < 原始的 50%）

**`test_connected_component_strategy_basic`**
- **測試目的**: 驗證連通域策略返回所有預期輸出
- **驗證項目**: 
  - 返回 `refined_label`、`binary_image`、`connected_visualization`
  - 所有輸出的形狀正確

**`test_connected_component_filters_small_areas`**
- **測試目的**: 驗證小面積連通域會被過濾
- **測試場景**: 
  - 大區域：100×100 = 10,000 像素
  - 小區域：5×5 = 25 像素
  - `min_area = 30`
- **預期結果**: 大區域保留，小區域被移除

**`test_strategy_factory`**
- **測試目的**: 驗證工廠類別能創建正確的策略實例
- **驗證項目**:
  - `'threshold'` → `ThresholdRefinementStrategy`
  - `'connectedComponent'` → `ConnectedComponentRefinementStrategy`

**`test_strategy_factory_invalid_method`**
- **測試目的**: 驗證無效的方法名稱會拋出錯誤
- **預期結果**: 使用無效方法名稱應拋出 `ValueError`

**`test_strategy_output_directories`**
- **測試目的**: 驗證策略報告正確的輸出目錄
- **驗證項目**:
  - 閾值策略 → `['masks']`
  - 連通域策略 → `['masks', 'threshold', 'connected']`

#### 2️⃣ TestLabelRefinerClass - 主類別功能測試

**`test_initialization`**
- **測試目的**: 驗證類別初始化正確
- **驗證項目**:
  - 預設 layers 設定正確
  - 自訂 layers 設定正確
  - Path 物件正確轉換

**`test_refine_labels_creates_output`**
- **測試目的**: 驗證閾值方法能創建輸出檔案
- **測試場景**: 使用 `method='threshold'` 處理測試影像
- **驗證項目**:
  - ✅ 輸出目錄結構建立
  - ✅ `images/` 和 `masks/` 目錄存在
  - ✅ 輸出的影像和遮罩檔案存在

**`test_refine_labels_connected_component`**
- **測試目的**: 驗證連通域方法創建所有輸出
- **測試場景**: 使用 `method='connectedComponent'` 處理測試影像
- **驗證項目**:
  - ✅ 所有目錄建立：`images/`, `masks/`, `threshold/`, `connected/`
  - ✅ 所有輸出檔案存在

#### 3️⃣ TestRefactoringEquivalence - 等價性驗證測試

**`test_threshold_method_equivalence`** ⭐
- **測試目的**: 驗證閾值方法的輸出完全相同
- **測試流程**:
  1. 創建相同的測試資料（影像 + 標註）
  2. 分別用原始 `reLabel` 和重構後 `LabelRefiner` 處理
  3. 使用 `np.testing.assert_array_equal` 逐像素比較
- **預期結果**: 輸出必須 100% 相同

**`test_connected_component_method_similar_results`** ⭐
- **測試目的**: 驗證連通域方法的核心輸出相同
- **測試流程**:
  1. 使用相同的 `min_area=20` 參數
  2. 分別處理相同的測試資料
  3. 比較 masks 輸出
- **預期結果**: 
  - ✅ 遮罩輸出完全相同
  - ✅ 重構版本有額外的 `threshold/` 和 `connected/` 輸出

### 測試資料設定

#### 測試影像
```python
# 304×304 灰階影像
test_image = np.zeros((304, 304), dtype=np.uint8)
cv2.rectangle(test_image, (50, 50), (150, 150), 255, -1)  # 大亮區
cv2.rectangle(test_image, (200, 200), (250, 250), 200, -1)  # 中亮區
```

#### 測試標註
```python
test_label = np.zeros((304, 304), dtype=np.uint8)
cv2.rectangle(test_label, (50, 50), (150, 150), 255, -1)  # 對應區域
cv2.rectangle(test_label, (100, 200), (105, 205), 255, -1)  # 小雜訊
```

#### 臨時目錄結構
```
test_dir/
├── test_data/
│   └── CC/
│       ├── images/
│       │   └── test_image.png
│       └── masks/
│           └── test_image.png
```

## 優點總結

### 可維護性 ✓
- 方法更短、更專注
- 職責分離清楚
- 易於理解和修改

### 可擴展性 ✓
- 新增處理方法只需實作新策略
- 不需修改主類別程式碼
- 符合開放封閉原則 (OCP)

### 可測試性 ✓
- 每個策略可獨立測試
- 方法更小，更容易測試
- 包含完整的單元測試套件

### 可讀性 ✓
- 消除魔術數字
- 修正拼寫錯誤
- 加入型別提示和文件字串

## 向後兼容性

- 原始 `relabels.py` 檔案**保持不變**
- 現有程式碼可以繼續使用
- 新程式碼建議使用 `LabelRefiner`

## 未來改進建議

1. ✅ 使用策略模式 (已完成)
2. ✅ 提取魔術數字 (已完成)
3. ✅ 方法拆分 (已完成)
4. ⬜ 加入日誌記錄 (logging)
5. ⬜ 加入設定檔支援
6. ⬜ 加入進度條顯示
7. ⬜ 加入錯誤處理和驗證
8. ⬜ 支援批次處理多個資料集

## 設計模式應用

### Strategy Pattern (策略模式)
- **目的**: 定義一系列演算法，把它們封裝起來，並使它們可以互換
- **應用**: `RefinementStrategy` 及其具體實作
- **優點**: 易於新增新的處理方法，不影響現有程式碼

### Factory Pattern (工廠模式)
- **目的**: 提供創建物件的介面
- **應用**: `StrategyFactory`
- **優點**: 集中管理策略的創建邏輯

## 程式碼品質指標

| 指標 | 原始 | 重構後 |
|------|------|--------|
| 最長方法行數 | ~60 | ~25 |
| 魔術數字 | 多處 | 0 |
| 類別職責 | 不明確 | 清晰 |
| 可測試性 | 低 | 高 |
| 策略耦合度 | 高 | 低 |