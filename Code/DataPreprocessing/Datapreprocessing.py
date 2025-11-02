from getData import *
from relabels import *
from preprocessing import *
from get_have_label import *
from get_and_image import *
from get_preCC import *

if __name__ == "__main__":
    exp_date = '20250602'
    data_date = '20250602'

    # 設定基本路徑和檔案名稱
    disease = 'PCV'
    PATH = "../../Data/"
    FILE = disease + "_" + exp_date
    PATH_BASE =  PATH + "/" + disease + "_"+ exp_date # 基本資料夾路徑 (被創建的，根據疾病和實驗日期命名)
    PATH_LABEL = PATH + "/" + "20250504_all_labeled" # 目前最新標註檔案
    PATH_IMAGE = PATH + "/" + "OCTA"
    KEEP_LIST_PATH = PATH + "/" + "20250602_keep_list.xlsx"
    tools.makefolder(PATH_BASE)
    
    # getData 物件
    data = getData(PATH_BASE, PATH_IMAGE, PATH_LABEL, "label")
    # 載入需要保留的 patientID 列表
    data.load_keep_list(KEEP_LIST_PATH)
    # 篩選後的標籤資料
    data.labelDict("label")
    disease = data.getLabelDict()
    # 寫入篩選後的標籤資料
    data.writeLabelJson('./record/filtered_label_dict.json')
    # 處理資料
    data.getData(disease, PATH_BASE, 'disease', toinpaint=True, copy_image=True, copy_label=True, erase=True, clean=False)
    print(f"已完成處理，只保留了 {KEEP_LIST_PATH} 中列出的 patientID 影像")

    # relabels 物件
    label = reLabel(PATH_BASE)
    
    # 使用指定的輸出路徑
    min_area = 0
    label.relabel(FILE + f'_connectedComponent_{min_area}', mathod='connectedComponent', min_area= min_area)

    # preprocessing 物件
    preprocess = PreprocessData(PATH_BASE)
    preprocess.preprocess(FILE +'_connectedComponent_0' ,FILE + '_connectedComponent_bil31010_clah0712_0',parm = {"4":[3,10,10,0.7,12]},fastNlMeansDenoising=False,cut = False,bilateralFilter =True ,Unsharp = False,clahe =True, save_img =True,new_parameter = False,path = './record/')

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