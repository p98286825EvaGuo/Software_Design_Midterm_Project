from label_manager import LabelManager
from image_data_extractor import ImageDataExtractor
from label_refiner import LabelRefiner
from preprocessing import *
from get_have_label import *
from get_and_image import *
from get_preCC import *
from path_config import PathConfig

if __name__ == "__main__":

    # 使用 PathConfig 類別設定所有路徑
    config = PathConfig(exp_date='20250602', data_date='20250602')
    config.create_base_folder()
    
    # 取得路徑變數
    PATH_BASE = config.PATH_BASE
    PATH_LABEL = config.PATH_LABEL
    PATH_IMAGE = config.PATH_IMAGE
    KEEP_LIST_PATH = config.KEEP_LIST_PATH
    FILE = config.FILE
    
    # 使用重構後的類別
    # LabelManager 負責標籤管理
    label_manager = LabelManager(config, "label")
    # 載入需要保留的 patientID 列表
    label_manager.load_keep_list(KEEP_LIST_PATH)
    # 篩選後的標籤資料
    label_manager.labelDict("label")
    disease = label_manager.getLabelDict()
    # 寫入篩選後的標籤資料
    label_manager.writeLabelJson('./record/filtered_label_dict.json')
    
    # ImageDataExtractor 負責影像資料提取
    image_extractor = ImageDataExtractor(config, "label")
    image_extractor.getData(
        disease, PATH_BASE, 'disease', 
        toinpaint=True, copy_image=True, copy_label=True, erase=True, clean=False, 
        keep_list=label_manager.keep_list)
    print(f"已完成處理，只保留了 {KEEP_LIST_PATH} 中列出的 patientID 影像")

    # 使用重構後的 LabelRefiner
    refiner = LabelRefiner(PATH_BASE)
    
    # 使用指定的輸出路徑
    min_area = 0
    refiner.refine_labels(FILE + f'_connectedComponent_{min_area}', method='connectedComponent', min_area=min_area)

    # 雙邊濾波和 CLAHE
    preprocess = EnhancementPipeline(PATH_BASE)
    preprocess.apply_filters_and_enhancements(FILE +'_connectedComponent_0' ,FILE + '_connectedComponent_bil31010_clah0712_0',parm = {"4":[3,10,10,0.7,12]},fastNlMeansDenoising=False,cut = False,bilateralFilter =True ,Unsharp = False,clahe =True, save_img =True,new_parameter = False,path = './record/')

    # get_have_label 物件 
    source_dir = f'../../Data/PCV_{exp_date}/PCV_{exp_date}_connectedComponent_bil31010_clah0712_0_CC'
    target_dir = f'../../Data/PCV_{exp_date}/have_label_dataset'
    excel_path = f'../../Data/{data_date}_keep_list.xlsx'  # 請替換成實際的 Excel 檔案路徑 50302
    get_have_label_dataset(source_dir, target_dir, excel_path)
    print("已完成處理，符合條件的影像和遮罩已複製到目標資料夾。")

    # get_and_image 物件
    data_path = r'../../Data/PCV_20250602/have_label_dataset'
    threshold_process_images(data_path, threshold= 115, min_area=25)

    # get_preCC 物件
    # img_source_dir = f"../../Data/PCV_{exp_date}/have_label_dataset/images"
    # img_target_dir = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/images"
    # mask_source_dir = f"../../Data/PCV_{exp_date}/have_label_dataset/masks"
    # mask_target_dir = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/masks"
    # and_source_dir = f"../../Data/PCV_{exp_date}/have_label_dataset/and_images"
    # and_target_dir = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/and_images"
    
    # # 執行移動
    # move_clinic_0_images(excel_path, img_source_dir, img_target_dir)
    # move_clinic_0_images(excel_path, mask_source_dir, mask_target_dir)
    # move_clinic_0_images(excel_path, and_source_dir, and_target_dir)

    move_leaf_folders_only(excel_path, exp_date)
    os.rename(f"../../Data/PCV_{exp_date}/have_label_dataset", f"../../Data/PCV_{exp_date}/have_label_dataset_postCC")