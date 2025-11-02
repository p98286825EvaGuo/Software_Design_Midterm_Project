import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import re


def natural_sort_key(s):
    """用於自然排序的函數"""
    return [
        int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)
    ]


def parse_filename(filename):
    """解析檔名為 patient_id, position, date"""
    base = os.path.basename(filename)
    name_part = os.path.splitext(base)[0]  # 去掉副檔名
    parts = name_part.split("_")
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2]
    return None, None, None


def get_patient_images(
    pre_folder, post_folder, pre_mask_fold, post_mask_fold, pre_and_fold, post_and_fold, ground_truth_folder
):
    """取得所有病患的影像配對"""
    # 取得所有preCC影像
    pre_images = sorted(
        [
            f
            for f in os.listdir(pre_folder)
            if os.path.isfile(os.path.join(pre_folder, f))
        ],
        key=natural_sort_key,
    )

    # 取得所有postCC影像
    post_images = sorted(
        [
            f
            for f in os.listdir(post_folder)
            if os.path.isfile(os.path.join(post_folder, f))
        ],
        key=natural_sort_key,
    )
    pre_mask_images = sorted(
        [
            f
            for f in os.listdir(pre_mask_fold)
            if os.path.isfile(os.path.join(pre_mask_fold, f))
        ],
        key=natural_sort_key,
    )
    post_mask_images = sorted(
        [
            f
            for f in os.listdir(post_mask_fold)
            if os.path.isfile(os.path.join(post_mask_fold, f))
        ],
        key=natural_sort_key,
    )

    pre_and_images = sorted(
        [
            f
            for f in os.listdir(pre_and_fold)
            if os.path.isfile(os.path.join(pre_and_fold, f))
        ],
        key=natural_sort_key,
    )
    post_and_images = sorted(
        [
            f
            for f in os.listdir(post_and_fold)
            if os.path.isfile(os.path.join(post_and_fold, f))
        ],
        key=natural_sort_key,
    )

    # 取得所有ground_truth影像
    gt_images = []
    if ground_truth_folder and os.path.exists(ground_truth_folder):
        gt_images = sorted(
            [
                f
                for f in os.listdir(ground_truth_folder)
                if os.path.isfile(os.path.join(ground_truth_folder, f))
            ],
            key=natural_sort_key,
        )

    # 確保影像數量相等
    min_count = min(len(pre_images), len(post_images))
    if gt_images:
        min_count = min(min_count, len(gt_images))

    # 組合成病患影像配對
    patient_images = []
    for i in range(min_count):
        patient_pair = {
            "pre": os.path.join(pre_folder, pre_images[i]),
            "post": os.path.join(post_folder, post_images[i]),
            "pre_mask": (
                os.path.join(pre_mask_fold, pre_mask_images[i])
                if i < len(pre_mask_images)
                else None
            ),
            "post_mask": (
                os.path.join(post_mask_fold, post_mask_images[i])
                if i < len(post_mask_images)
                else None
            ),
            "pre_and": (
                os.path.join(pre_and_fold, pre_and_images[i])
                if i < len(pre_and_images)
                else None
            ),
            "post_and": (
                os.path.join(post_and_fold, post_and_images[i])
                if i < len(post_and_images)
                else None
            ),
            "gt": (
                os.path.join(ground_truth_folder, gt_images[i])
                if i < len(gt_images)
                else None
            ),
        }
        patient_images.append(patient_pair)

    return patient_images


def parse_filename(filename):
    base = os.path.basename(filename)
    name_part = os.path.splitext(base)[0]
    parts = name_part.split("_")
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2]
    return None, None, None


def get_patient_images(
    SCP_folder,
    aligned_SCP_folder,
    pre_folder,
    post_folder,
    label4_path,
    pre_and_fold,
    post_and_fold,
    ground_truth_folder,
    csv_path,
):
    """取得所有病患的影像配對"""
    # 讀取患者資料
    patient_list, position_list, clinic_0_list, clinic_3_list = tools.get_patient_data(
        csv_path
    )
    patient_images = []
    for i in range(len(patient_list)):
        patient_id = patient_list[i]
        position = position_list[i]
        clinic_0 = clinic_0_list[i]
        clinic_3 = clinic_3_list[i]
        pre_SCP = os.path.join(SCP_folder, f"{patient_id}_{position}_{clinic_0}.png")
        post_SCP = os.path.join(SCP_folder, f"{patient_id}_{position}_{clinic_3}.png")
        aligned_post_SCP = os.path.join(
            aligned_SCP_folder, f"{patient_id}_{position}_{clinic_3}_Aligned.png"
        )
        pre_image = os.path.join(pre_folder, f"{patient_id}_{position}_{clinic_0}.png")
        post_image = os.path.join(
            post_folder, f"{patient_id}_{position}_{clinic_3}.png"
        )
        pre_and_image = os.path.join(
            pre_and_fold, f"{patient_id}_{position}_{clinic_0}.png"
        )
        post_and_image = os.path.join(
            post_and_fold, f"{patient_id}_{position}_{clinic_3}.png"
        )
        gt_image = os.path.join(
            ground_truth_folder, f"{patient_id}_{position}_{clinic_3}.png"
        )
        pre_label4_path = os.path.join(
            label4_path, f"{patient_id}/{clinic_0}/{position}/label_4.png"
        )
        post_label4_path = os.path.join(
            label4_path, f"{patient_id}/{clinic_3}/{position}/label_4.png"
        )
        patient_pair = {
            "patient_id": patient_id,
            "position": position,
            "clinic_0": clinic_0,
            "clinic_3": clinic_3,
            "pre_SCP": pre_SCP,
            "post_SCP": post_SCP,
            "aligned_post_SCP": aligned_post_SCP,
            "pre": pre_image,
            "post": post_image,
            "pre_CC_label": pre_label4_path,
            "post_CC_label": post_label4_path,
            "pre_and": pre_and_image,
            "post_and": post_and_image,
            "gt": gt_image,
        }
        patient_images.append(patient_pair)
    return patient_images


def create_comparison_image(patient_data, output_path, patient_index):
    fig, axs = plt.subplots(6, 2, figsize=(12, 20))
    pre_SCP_img = np.array(Image.open(patient_data["pre_SCP"]))
    post_SCP_img = np.array(Image.open(patient_data["post_SCP"]))
    axs[0, 0].imshow(pre_SCP_img, cmap="gray")
    axs[0, 0].set_title(
        f"{patient_data['patient_id']}_{patient_data['position']}_{patient_data['clinic_0']}\n SCP"
    )
    axs[0, 0].axis("off")
    axs[0, 1].imshow(post_SCP_img, cmap="gray")
    axs[0, 1].set_title(
        f"{patient_data['patient_id']}_{patient_data['position']}_{patient_data['clinic_3']}\n SCP"
    )
    axs[0, 1].axis("off")

    aligned_post_SCP_img = np.array(Image.open(patient_data["aligned_post_SCP"]))
    axs[1, 0].axis("off")
    # 先顯示原始的 pre_SCP 影像
    # 先顯示原始的 pre_SCP 影像
    axs[1, 0].imshow(pre_SCP_img, cmap="gray")

    # 將 aligned_post_SCP_img 轉換為紅色透明影像
    # 創建一個與 aligned_post_SCP_img 同大小的四通道 RGBA 陣列
    red_overlay = np.zeros((*aligned_post_SCP_img.shape, 4), dtype=np.uint8)

    # 設定紅色通道 (R) 為原始影像的亮度
    red_overlay[..., 0] = aligned_post_SCP_img  # R 通道設為原始影像值
    red_overlay[..., 1] = 0  # G 通道設為 0
    red_overlay[..., 2] = 0  # B 通道設為 0

    # 設定透明度通道 (A)：僅在有影像的地方顯示，背景部分完全透明
    # 假設影像背景為 0，非背景部分為大於 0 的值
    # 使用 30% 的透明度
    alpha_value = 0.75 * 255  # 30% 透明度
    red_overlay[..., 3] = np.where(aligned_post_SCP_img > 0, alpha_value, 0).astype(
        np.uint8
    )

    # 疊加紅色透明的 aligned_post_SCP 影像
    axs[1, 0].imshow(red_overlay)
    axs[1, 0].set_title("Pre SCP + Aligned Post SCP")
    axs[1, 0].axis("off")
    axs[1, 1].imshow(aligned_post_SCP_img, cmap="gray")
    axs[1, 1].set_title("Aligned Post SCP")
    axs[1, 1].axis("off")

    pre_img = np.array(Image.open(patient_data["pre"]))
    post_img = np.array(Image.open(patient_data["post"]))
    axs[2, 0].imshow(pre_img, cmap="gray")
    axs[2, 0].set_title(
        f"{patient_data['patient_id']}_{patient_data['position']}_{patient_data['clinic_0']}\n CC"
    )
    axs[2, 0].axis("off")
    axs[2, 1].imshow(post_img, cmap="gray")
    axs[2, 1].set_title(
        f"{patient_data['patient_id']}_{patient_data['position']}_{patient_data['clinic_3']}\n CC"
    )
    axs[2, 1].axis("off")

    try:
        pre_label4_img = np.array(Image.open(patient_data["pre_CC_label"]))
        axs[3, 0].imshow(pre_label4_img, cmap="gray")
        axs[3, 0].set_title("pre label4")
    except Exception:
        axs[3, 0].text(0.5, 0.5, "no pre label4", ha="center", va="center")
    axs[3, 0].axis("off")

    try:
        post_label4_img = np.array(Image.open(patient_data["post_CC_label"]))
        axs[3, 1].imshow(post_label4_img, cmap="gray")
        axs[3, 1].set_title("post label4")
    except Exception:
        axs[3, 1].text(0.5, 0.5, "no post label4 ", ha="center", va="center")
    axs[3, 1].axis("off")

    pre_and_img = np.array(Image.open(patient_data["pre_and"]))
    post_and_img = np.array(Image.open(patient_data["post_and"]))
    axs[4, 0].imshow(pre_and_img, cmap="gray")
    axs[4, 0].set_title("pre vessel")
    axs[4, 0].axis("off")
    axs[4, 1].imshow(post_and_img, cmap="gray")
    axs[4, 1].set_title("post vessel")
    axs[4, 1].axis("off")

    axs[5, 0].axis("off")
    if patient_data["gt"]:
        gt_img = np.array(Image.open(patient_data["gt"]))
        axs[5, 1].imshow(gt_img, cmap="gray")
        axs[5, 1].set_title("Ground Truth (alignmented)")
    else:
        axs[5, 1].text(0.5, 0.5, "Ground Truth 未提供", ha="center", va="center")
    axs[5, 1].axis("off")

    plt.tight_layout()
    output_file = os.path.join(
        output_path,
        f"{patient_data['patient_id']}_{patient_data['position']}_comparison.png",
    )
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()
    return output_file


def main():
    # 設定資料夾路徑
    exp_date = "20250504"
    pre_folder = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/images"
    post_folder = f"../../Data/PCV_{exp_date}/have_label_dataset_postCC/images"
    pre_mask_fold = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/masks"
    post_mask_fold = f"../../Data/PCV_{exp_date}/have_label_dataset_postCC/masks"

    pre_and_fold = f"../../Data/PCV_{exp_date}/have_label_dataset_preCC/and_images"
    post_and_fold = f"../../Data/PCV_{exp_date}/have_label_dataset_postCC/and_images"
    ground_truth_folder = f"../../Data/PCV_{exp_date}/ground_truth/filled"

    # 建立輸出目錄
    output_path = "comparison_results"
    os.makedirs(output_path, exist_ok=True)

    # 獲取所有病患的影像配對
    patient_images = get_patient_images(
        pre_folder, post_folder, pre_mask_fold, post_mask_fold, pre_and_fold, post_and_fold, ground_truth_folder
    )

    # 生成每個病患的比較圖
    for i, patient_data in enumerate(patient_images):
        output_file = create_comparison_image(patient_data, output_path, i)

        print(f"已生成比較圖: {output_file}")


if __name__ == "__main__":
    main()