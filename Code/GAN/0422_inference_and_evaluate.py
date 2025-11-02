import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import numpy as np
import pandas as pd
import cv2
from scipy import ndimage
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops
from pix2pixHD_perceptual_0318 import GlobalGenerator, TreatmentDataset, calculate_dice, calculate_ssim
from pretrain_0518 import EncoderDecoderWithPretrain

class ContourDiceLoss:
    """基於輪廓的 Dice 損失函數"""
    def __init__(self):
        pass

    def __call__(self, preds, targets):
        """
        計算基於輪廓的 Dice 損失
        
        Args:
            preds: 預測圖像，形狀為 (B, 1, H, W)，範圍 [-1, 1]
            targets: 目標圖像，形狀為 (B, 1, H, W)，範圍 [-1, 1]
        
        Returns:
            float: 批次平均的輪廓 Dice 係數（1 - loss）
        """
        # 將值從 [-1, 1] 映射到 [0, 1]
        preds = (preds + 1) / 2
        targets = (targets + 1) / 2

        preds_np = preds.detach().cpu().numpy()
        targets_np = targets.detach().cpu().numpy()

        dice_scores = []
        for i in range(preds_np.shape[0]):
            pred = np.squeeze(preds_np[i])
            target = np.squeeze(targets_np[i])

            # 二值化
            _, pred_bin = cv2.threshold(
                (pred * 255).astype(np.uint8), 127, 255, cv2.THRESH_BINARY
            )
            _, target_bin = cv2.threshold(
                (target * 255).astype(np.uint8), 127, 255, cv2.THRESH_BINARY
            )

            # 找尋輪廓
            pred_contours, _ = cv2.findContours(
                pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            target_contours, _ = cv2.findContours(
                target_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # 創建輪廓遮罩
            pred_mask = np.zeros_like(pred_bin)
            target_mask = np.zeros_like(target_bin)
            cv2.drawContours(pred_mask, pred_contours, -1, 255, -1)
            cv2.drawContours(target_mask, target_contours, -1, 255, -1)

            # 形態學操作
            kernel = np.ones((3, 3), np.uint8)
            pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_CLOSE, kernel)
            target_mask = cv2.morphologyEx(target_mask, cv2.MORPH_CLOSE, kernel)

            # 計算 Dice 係數
            intersection = np.sum((pred_mask > 0) & (target_mask > 0))
            union = np.sum(pred_mask > 0) + np.sum(target_mask > 0)

            dice = 1.0 if union == 0 else (2.0 * intersection) / union
            dice_scores.append(dice)

        return np.mean(dice_scores)


def calculate_vessel_tortuosity(binary_image, min_vessel_length=5):
    """
    計算血管彎曲度（針對病灶血管優化版本）
    
    Args:
        binary_image: 二值化血管影像 (numpy array)
        min_vessel_length: 最小血管長度閾值
    
    Returns:
        dict: 包含彎曲度相關指標
    """
    if np.sum(binary_image) == 0:
        return {
            'mean_tortuosity': 1.0,
            'weighted_mean_tortuosity': 1.0,
            'std_tortuosity': 0.0,
            'max_tortuosity': 1.0,
            'valid_segments': 0,
            'fragment_segments': 0,
            'quality_score': 0
        }
    
    # 骨架化處理
    skeleton = skeletonize(binary_image.astype(bool))
    labeled_skeleton = label(skeleton)
    
    valid_tortuosities = []
    vessel_lengths = []
    fragment_count = 0
    
    for region in regionprops(labeled_skeleton):
        coords = region.coords
        
        if len(coords) < min_vessel_length:
            fragment_count += 1
            continue
            
        # 計算弧長
        arc_length = 0
        for i in range(1, len(coords)):
            distance = np.sqrt(np.sum((coords[i] - coords[i-1])**2))
            arc_length += distance
        
        # 計算弦長
        start_point = coords[0]
        end_point = coords[-1]
        chord_length = np.sqrt(np.sum((end_point - start_point)**2))
        
        if chord_length > 0:
            tortuosity = arc_length / chord_length
            valid_tortuosities.append(tortuosity)
            vessel_lengths.append(arc_length)
    
    # 計算統計值
    if valid_tortuosities:
        mean_tortuosity = np.mean(valid_tortuosities)
        std_tortuosity = np.std(valid_tortuosities)
        max_tortuosity = np.max(valid_tortuosities)
        
        # 長度加權平均
        if vessel_lengths:
            weights = np.array(vessel_lengths) / np.sum(vessel_lengths)
            weighted_mean_tortuosity = np.average(valid_tortuosities, weights=weights)
        else:
            weighted_mean_tortuosity = mean_tortuosity
    else:
        mean_tortuosity = 1.0
        std_tortuosity = 0.0
        max_tortuosity = 1.0
        weighted_mean_tortuosity = 1.0
    
    # 質量評分
    quality_score = 0
    if len(valid_tortuosities) >= 3:  # 至少3個有效片段
        quality_score += 1
    if fragment_count / (len(valid_tortuosities) + fragment_count) < 0.5:  # 碎片比例 < 50%
        quality_score += 1
    if np.sum(binary_image) / binary_image.size > 0.01:  # 血管密度 > 1%
        quality_score += 1
    
    return {
        'mean_tortuosity': mean_tortuosity,
        'weighted_mean_tortuosity': weighted_mean_tortuosity,
        'std_tortuosity': std_tortuosity,
        'max_tortuosity': max_tortuosity,
        'valid_segments': len(valid_tortuosities),
        'fragment_segments': fragment_count,
        'quality_score': quality_score
    }


def calculate_fractal_dimension(binary_image):
    """
    使用盒計數法計算碎形維度
    
    Args:
        binary_image: 二值化血管影像 (numpy array)
    
    Returns:
        dict: 包含碎形維度相關指標
    """
    if np.sum(binary_image) == 0:
        return {
            'fractal_dimension': 1.0,
            'r_squared': 0.0,
            'quality_score': 0
        }
    
    # 獲取血管像素坐標
    vessel_pixels = np.where(binary_image > 0)
    
    if len(vessel_pixels[0]) == 0:
        return {
            'fractal_dimension': 1.0,
            'r_squared': 0.0,
            'quality_score': 0
        }
    
    # 設置不同的盒子大小
    min_box_size = 2
    max_box_size = min(binary_image.shape) // 4
    
    # 確保有足夠的盒子大小範圍
    if max_box_size <= min_box_size:
        max_box_size = min_box_size * 4
    
    box_sizes = np.logspace(np.log10(min_box_size), np.log10(max_box_size), num=8).astype(int)
    box_sizes = np.unique(box_sizes)
    
    if len(box_sizes) < 3:  # 需要至少3個點來做回歸
        return {
            'fractal_dimension': 1.0,
            'r_squared': 0.0,
            'quality_score': 0
        }
    
    counts = []
    
    for box_size in box_sizes:
        count = 0
        
        # 創建網格並計算包含血管像素的盒子數量
        for i in range(0, binary_image.shape[0], box_size):
            for j in range(0, binary_image.shape[1], box_size):
                box_region = binary_image[i:i+box_size, j:j+box_size]
                if np.any(box_region > 0):
                    count += 1
        
        counts.append(count)
    
    # 線性回歸求斜率
    log_box_sizes = np.log10(box_sizes)
    log_counts = np.log10(counts)
    
    # 使用最小二乘法擬合直線
    coefficients = np.polyfit(log_box_sizes, log_counts, 1)
    fractal_dimension = -coefficients[0]  # 斜率的負值
    
    # 計算R²值
    y_pred = np.polyval(coefficients, log_box_sizes)
    ss_res = np.sum((log_counts - y_pred) ** 2)
    ss_tot = np.sum((log_counts - np.mean(log_counts)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # 質量評分
    quality_score = 0
    if 1.0 <= fractal_dimension <= 2.0:  # 合理的FD範圍
        quality_score += 1
    if r_squared > 0.8:  # 良好的回歸擬合
        quality_score += 1
    if len(box_sizes) >= 5:  # 足夠的數據點
        quality_score += 1
    
    return {
        'fractal_dimension': fractal_dimension,
        'r_squared': r_squared,
        'quality_score': quality_score
    }


def calculate_vessel_morphology_metrics(image_tensor):
    """
    計算血管形態學指標
    
    Args:
        image_tensor: 影像tensor，形狀為 (1, 1, H, W)，範圍 [-1, 1]
    
    Returns:
        dict: 包含形態學指標
    """
    # 轉換為numpy並二值化
    image_np = image_tensor.cpu().numpy()[0, 0]
    image_np = (image_np + 1) / 2  # 從[-1,1]轉換到[0,1]
    binary_image = (image_np > 0.5).astype(np.uint8)
    
    # 計算彎曲度
    tortuosity_metrics = calculate_vessel_tortuosity(binary_image)
    
    # 計算碎形維度
    fractal_metrics = calculate_fractal_dimension(binary_image)
    
    return {
        # 彎曲度指標
        'mean_tortuosity': tortuosity_metrics['mean_tortuosity'],
        'weighted_mean_tortuosity': tortuosity_metrics['weighted_mean_tortuosity'],
        'std_tortuosity': tortuosity_metrics['std_tortuosity'],
        'max_tortuosity': tortuosity_metrics['max_tortuosity'],
        'tortuosity_valid_segments': tortuosity_metrics['valid_segments'],
        'tortuosity_quality_score': tortuosity_metrics['quality_score'],
        
        # 碎形維度指標
        'fractal_dimension': fractal_metrics['fractal_dimension'],
        'fractal_r_squared': fractal_metrics['r_squared'],
        'fractal_quality_score': fractal_metrics['quality_score'],
    }


def calculate_vessel_density_change(before_images, generated_images, ground_truth_images, threshold=0.5):
    """
    計算血管密度變化的準確性
    
    Args:
        before_images: 治療前影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        generated_images: 生成的治療後影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        ground_truth_images: 真實的治療後影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        threshold: 血管二值化閾值
    
    Returns:
        dict: 包含各種血管密度變化指標
    """
    # 將影像從[-1,1]正規化到[0,1]範圍
    before = torch.clamp((before_images + 1) / 2, 0, 1)
    generated = torch.clamp((generated_images + 1) / 2, 0, 1)
    ground_truth = torch.clamp((ground_truth_images + 1) / 2, 0, 1)
    
    # 二值化處理
    before_binary = (before > threshold).float()
    generated_binary = (generated > threshold).float()
    gt_binary = (ground_truth > threshold).float()
    
    # 計算每個影像的血管密度
    before_density = torch.mean(before_binary, dim=[2, 3])  # [batch_size, 1]
    generated_density = torch.mean(generated_binary, dim=[2, 3])  # [batch_size, 1]
    gt_density = torch.mean(gt_binary, dim=[2, 3])  # [batch_size, 1]
    
    # 計算血管密度變化量
    generated_change = generated_density - before_density  # 生成影像的密度變化
    gt_change = gt_density - before_density  # 真實的密度變化
    
    # 計算變化量的誤差
    change_diff = torch.abs(generated_change - gt_change)  # 變化量的絕對誤差
    change_mse = torch.mean((generated_change - gt_change) ** 2)  # 變化量的MSE
    change_mae = torch.mean(change_diff)  # 變化量的MAE
    
    # 計算相關係數
    gt_change_flat = gt_change.flatten()
    generated_change_flat = generated_change.flatten()
    
    if len(gt_change_flat) > 1:
        # 檢查是否有足夠的變異性來計算相關係數
        if torch.std(gt_change_flat) > 1e-8 and torch.std(generated_change_flat) > 1e-8:
            correlation = torch.corrcoef(torch.stack([gt_change_flat, generated_change_flat]))[0, 1]
            if torch.isnan(correlation):
                correlation = torch.tensor(0.0)
        else:
            correlation = torch.tensor(0.0)
    else:
        correlation = torch.tensor(0.0)
    
    # 計算密度變化方向的準確性（增加/減少/不變）
    gt_direction = torch.sign(gt_change)  # -1: 減少, 0: 不變, 1: 增加
    generated_direction = torch.sign(generated_change)
    direction_accuracy = torch.mean((gt_direction == generated_direction).float())
    
    return {
        'vessel_density_change_mae': change_mae.item(),
        'vessel_density_change_mse': change_mse.item(),
        'vessel_density_change_correlation': correlation.item(),
        'vessel_density_direction_accuracy': direction_accuracy.item(),
        'mean_gt_density_change': torch.mean(gt_change).item(),
        'mean_generated_density_change': torch.mean(generated_change).item(),
        'std_gt_density_change': torch.std(gt_change).item(),
        'std_generated_density_change': torch.std(generated_change).item(),
    }


def calculate_vessel_density_binary_trend_accuracy(before_images, generated_images, ground_truth_images, threshold=0.5):
    """
    計算血管密度變化趨勢的二分類準確率（僅增加 vs 減少，忽略穩定）
    比較 (治療前→真實治療後) 與 (治療前→生成治療後) 的變化趨勢是否一致
    
    Args:
        before_images: 治療前影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        generated_images: 生成的治療後影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        ground_truth_images: 真實的治療後影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        threshold: 血管二值化閾值
    
    Returns:
        dict: 包含二分類趨勢預測準確率和詳細統計
    """
    # 將影像從[-1,1]正規化到[0,1]範圍
    before = torch.clamp((before_images + 1) / 2, 0, 1)
    generated = torch.clamp((generated_images + 1) / 2, 0, 1)
    ground_truth = torch.clamp((ground_truth_images + 1) / 2, 0, 1)
    
    # 二值化處理
    before_binary = (before > threshold).float()
    generated_binary = (generated > threshold).float()
    gt_binary = (ground_truth > threshold).float()
    
    # 計算每個影像的血管密度
    before_density = torch.mean(before_binary, dim=[2, 3])  # [batch_size, 1]
    generated_density = torch.mean(generated_binary, dim=[2, 3])  # [batch_size, 1]
    gt_density = torch.mean(gt_binary, dim=[2, 3])  # [batch_size, 1]
    
    # 計算血管密度變化量
    generated_change = generated_density - before_density  # 生成影像的密度變化
    gt_change = gt_density - before_density  # 真實的密度變化
    
    # 二分類：增加(1) vs 減少(0)，忽略接近零的變化
    # 使用閾值過濾掉微小變化
    change_threshold = 0.001  # 可以根據需要調整
    
    # 找出有明顯變化的樣本（忽略穩定的樣本）
    significant_change_mask = torch.abs(gt_change) > change_threshold
    
    if torch.sum(significant_change_mask) == 0:
        # 如果沒有明顯變化的樣本，返回空結果
        return {
            'binary_trend_accuracy': 0.0,
            'increase_accuracy': 0.0,
            'decrease_accuracy': 0.0,
            'precision_increase': 0.0,
            'recall_increase': 0.0,
            'f1_score_increase': 0.0,
            'real_increase_count': 0,
            'real_decrease_count': 0,
            'pred_increase_count': 0,
            'pred_decrease_count': 0,
            'total_significant_samples': 0,
            'filtered_stable_samples': len(gt_change),
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'true_negatives': 0,
        }
    
    # 只保留有明顯變化的樣本
    filtered_gt_change = gt_change[significant_change_mask]
    filtered_generated_change = generated_change[significant_change_mask]
    
    # 將變化量轉換為二分類標籤：增加=1, 減少=0
    gt_binary_trend = (filtered_gt_change > 0).float()  # 真實趨勢
    generated_binary_trend = (filtered_generated_change > 0).float()  # 預測趨勢
    
    # 計算二分類準確率
    correct_predictions = (gt_binary_trend == generated_binary_trend).float()
    binary_accuracy = torch.mean(correct_predictions).item()
    
    # 統計各類別數量
    real_increase_count = torch.sum(gt_binary_trend == 1).item()
    real_decrease_count = torch.sum(gt_binary_trend == 0).item()
    pred_increase_count = torch.sum(generated_binary_trend == 1).item()
    pred_decrease_count = torch.sum(generated_binary_trend == 0).item()
    
    # 計算各類別的預測準確率
    increase_correct = torch.sum((gt_binary_trend == 1) & (generated_binary_trend == 1)).item()
    decrease_correct = torch.sum((gt_binary_trend == 0) & (generated_binary_trend == 0)).item()
    
    increase_accuracy = increase_correct / real_increase_count if real_increase_count > 0 else 0
    decrease_accuracy = decrease_correct / real_decrease_count if real_decrease_count > 0 else 0
    
    # 計算精確率、召回率、F1分數（以增加趨勢為正類）
    true_positives = increase_correct
    false_positives = pred_increase_count - increase_correct
    false_negatives = real_increase_count - increase_correct
    
    precision = true_positives / pred_increase_count if pred_increase_count > 0 else 0
    recall = true_positives / real_increase_count if real_increase_count > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'binary_trend_accuracy': binary_accuracy,
        'increase_accuracy': increase_accuracy,
        'decrease_accuracy': decrease_accuracy,
        'precision_increase': precision,
        'recall_increase': recall,
        'f1_score_increase': f1_score,
        'real_increase_count': real_increase_count,
        'real_decrease_count': real_decrease_count,
        'pred_increase_count': pred_increase_count,
        'pred_decrease_count': pred_decrease_count,
        'total_significant_samples': len(filtered_gt_change),
        'filtered_stable_samples': len(gt_change) - len(filtered_gt_change),
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'true_negatives': decrease_correct,
    }


def calculate_enhanced_metrics(before, generated, ground_truth):
    """
    計算增強的評估指標，包括基本指標、contour dice、血管密度變化準確率和形態學指標
    
    Args:
        before: 治療前影像 tensor
        generated: 生成的治療後影像 tensor  
        ground_truth: 真實的治療後影像 tensor
    
    Returns:
        dict: 包含所有評估指標的字典
    """
    # 基本指標
    mse_loss = torch.nn.MSELoss()
    mse = mse_loss(generated, ground_truth).item()
    mse_255 = mse_loss(generated * 255, ground_truth * 255).item()
    psnr = 10 * torch.log10(1 / torch.tensor(mse)).item()
    ssim_val = calculate_ssim(generated, ground_truth)
    dice_val = calculate_dice(generated, ground_truth)
    
    # Contour Dice
    contour_dice_loss = ContourDiceLoss()
    contour_dice = contour_dice_loss(generated, ground_truth)
    
    # 血管密度變化指標
    vessel_metrics = calculate_vessel_density_change(before, generated, ground_truth)
    
    # 二分類血管密度變化趨勢預測準確率
    binary_trend_metrics = calculate_vessel_density_binary_trend_accuracy(before, generated, ground_truth)
    
    # 血管形態學指標
    before_morphology = calculate_vessel_morphology_metrics(before)
    generated_morphology = calculate_vessel_morphology_metrics(generated)
    ground_truth_morphology = calculate_vessel_morphology_metrics(ground_truth)
    
    return {
        # 基本指標
        "mse": mse_255,
        "psnr": psnr,
        "ssim": ssim_val,
        "dice": dice_val,
        "contour_dice": contour_dice,
        
        # 血管密度變化指標
        "vessel_density_change_mae": vessel_metrics["vessel_density_change_mae"],
        "vessel_density_change_correlation": vessel_metrics["vessel_density_change_correlation"],
        "vessel_density_direction_accuracy": vessel_metrics["vessel_density_direction_accuracy"],
        "mean_gt_density_change": vessel_metrics["mean_gt_density_change"],
        "mean_generated_density_change": vessel_metrics["mean_generated_density_change"],
        
        # 二分類血管密度變化趨勢預測準確率
        "binary_trend_accuracy": binary_trend_metrics["binary_trend_accuracy"],
        "increase_accuracy": binary_trend_metrics["increase_accuracy"],
        "decrease_accuracy": binary_trend_metrics["decrease_accuracy"],
        "precision_increase": binary_trend_metrics["precision_increase"],
        "recall_increase": binary_trend_metrics["recall_increase"],
        "f1_score_increase": binary_trend_metrics["f1_score_increase"],
        "real_increase_count": binary_trend_metrics["real_increase_count"],
        "real_decrease_count": binary_trend_metrics["real_decrease_count"],
        "total_significant_samples": binary_trend_metrics["total_significant_samples"],
        "filtered_stable_samples": binary_trend_metrics["filtered_stable_samples"],
        
        # 治療前形態學指標
        "before_mean_tortuosity": before_morphology["mean_tortuosity"],
        "before_weighted_mean_tortuosity": before_morphology["weighted_mean_tortuosity"],
        "before_fractal_dimension": before_morphology["fractal_dimension"],
        "before_tortuosity_quality": before_morphology["tortuosity_quality_score"],
        "before_fractal_quality": before_morphology["fractal_quality_score"],
        
        # 生成治療後形態學指標
        "generated_mean_tortuosity": generated_morphology["mean_tortuosity"],
        "generated_weighted_mean_tortuosity": generated_morphology["weighted_mean_tortuosity"],
        "generated_fractal_dimension": generated_morphology["fractal_dimension"],
        "generated_tortuosity_quality": generated_morphology["tortuosity_quality_score"],
        "generated_fractal_quality": generated_morphology["fractal_quality_score"],
        
        # 真實治療後形態學指標
        "gt_mean_tortuosity": ground_truth_morphology["mean_tortuosity"],
        "gt_weighted_mean_tortuosity": ground_truth_morphology["weighted_mean_tortuosity"],
        "gt_fractal_dimension": ground_truth_morphology["fractal_dimension"],
        "gt_tortuosity_quality": ground_truth_morphology["tortuosity_quality_score"],
        "gt_fractal_quality": ground_truth_morphology["fractal_quality_score"],
        
        # 形態學變化指標
        "tortuosity_change_accuracy": abs(
            (generated_morphology["mean_tortuosity"] - before_morphology["mean_tortuosity"]) -
            (ground_truth_morphology["mean_tortuosity"] - before_morphology["mean_tortuosity"])
        ),
        "fractal_change_accuracy": abs(
            (generated_morphology["fractal_dimension"] - before_morphology["fractal_dimension"]) -
            (ground_truth_morphology["fractal_dimension"] - before_morphology["fractal_dimension"])
        ),
    }


def run_enhanced_inference(
    weight_path,
    before_image_dir,
    after_image_dir,
    save_dir="inference_results",
    batch_size=4,
    save_images=True,
    save_contour_overlays=True
):
    """
    增強的推論與評估程式，包含contour dice、血管密度變化準確率和形態學指標
    影像名稱會放在CSV的第一列
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")

    # 模型初始化與權重載入
    model = EncoderDecoderWithPretrain(
        encoder_name='resnet50',
        input_nc=1,
        output_nc=1,
        ngf=64
    ).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()
    print(f"✅ 模型權重載入完成: {weight_path}")

    # 前處理轉換
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 建立資料集與 DataLoader
    dataset = TreatmentDataset(before_dir=before_image_dir, after_dir=after_image_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    print(f"資料集大小: {len(dataset)} 張影像")

    os.makedirs(save_dir, exist_ok=True)
    if save_images:
        os.makedirs(os.path.join(save_dir, "generated_images"), exist_ok=True)
    if save_contour_overlays:
        os.makedirs(os.path.join(save_dir, "contour_overlays"), exist_ok=True)

    # 收集所有批次的結果用於計算整體血管密度變化指標
    all_before_images = []
    all_generated_images = []
    all_after_images = []
    individual_results = []

    print("開始推論與評估...")
    with torch.no_grad():
        for batch_idx, (before, after, image_paths) in enumerate(dataloader):
            before = before.to(device)
            after = after.to(device)
            generated = model(before)

            # 收集影像用於整體血管密度變化計算
            all_before_images.append(before)
            all_generated_images.append(generated)
            all_after_images.append(after)

            # 計算每個影像的個別指標
            for j in range(before.size(0)):
                image_name = os.path.splitext(os.path.basename(image_paths[j]))[0]
                
                # 單張影像的tensor
                single_before = before[j:j+1]
                single_generated = generated[j:j+1]
                single_after = after[j:j+1]
                
                # 計算指標
                metrics = calculate_enhanced_metrics(single_before, single_generated, single_after)
                
                # 將 image 名稱放在字典的開頭
                result_dict = {"image": image_name}
                result_dict.update(metrics)
                individual_results.append(result_dict)
                
                print(f"  處理影像 {len(individual_results)}/{len(dataset)}: {image_name}")

                # 儲存生成圖片
                if save_images:
                    save_image(single_generated * 0.5 + 0.5, 
                             os.path.join(save_dir, "generated_images", f"{image_name}_generated.png"))

                # 儲存輪廓重疊圖
                if save_contour_overlays:
                    # 轉換三張影像到 numpy 格式
                    before_np = (single_before.cpu().numpy()[0, 0] * 0.5 + 0.5) * 255
                    gt_np = (single_after.cpu().numpy()[0, 0] * 0.5 + 0.5) * 255
                    gen_np = (single_generated.cpu().numpy()[0, 0] * 0.5 + 0.5) * 255

                    before_np = before_np.astype(np.uint8)
                    gt_np = gt_np.astype(np.uint8)
                    gen_np = gen_np.astype(np.uint8)

                    # 二值化處理
                    _, before_bin = cv2.threshold(before_np, 127, 255, cv2.THRESH_BINARY)
                    _, gt_bin = cv2.threshold(gt_np, 127, 255, cv2.THRESH_BINARY)
                    _, gen_bin = cv2.threshold(gen_np, 127, 255, cv2.THRESH_BINARY)

                    # 找尋輪廓
                    before_contours, _ = cv2.findContours(before_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    gt_contours, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    gen_contours, _ = cv2.findContours(gen_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    # 創建三通道圖像用於顯示不同顏色的輪廓
                    contour_img = np.zeros((gt_np.shape[0], gt_np.shape[1], 3), dtype=np.uint8)
                    
                    # 繪製輪廓：藍色=治療前，紅色=真實治療後，綠色=生成治療後
                    cv2.drawContours(contour_img, before_contours, -1, (255, 0, 0), 2)  # 藍色: 真實治療前
                    cv2.drawContours(contour_img, gt_contours, -1, (0, 0, 255), 2)     # 紅色: 真實治療後
                    cv2.drawContours(contour_img, gen_contours, -1, (0, 255, 0), 2)    # 綠色: 生成治療後

                    contour_path = os.path.join(save_dir, "contour_overlays", f"{image_name}_contour.png")
                    cv2.imwrite(contour_path, contour_img)

    # 計算整體血管密度變化指標
    print("計算整體血管密度變化指標...")
    all_before = torch.cat(all_before_images, dim=0)
    all_generated = torch.cat(all_generated_images, dim=0)
    all_after = torch.cat(all_after_images, dim=0)

    overall_vessel_metrics = calculate_vessel_density_change(all_before, all_generated, all_after)
    overall_binary_trend_metrics = calculate_vessel_density_binary_trend_accuracy(all_before, all_generated, all_after)

    # 建立DataFrame時確保欄位順序
    df = pd.DataFrame(individual_results)
    
    # 基本指標統計
    basic_metrics = ["mse", "psnr", "ssim", "dice", "contour_dice"]
    morphology_metrics = [
        "before_mean_tortuosity", "generated_mean_tortuosity", "gt_mean_tortuosity",
        "before_fractal_dimension", "generated_fractal_dimension", "gt_fractal_dimension",
        "tortuosity_change_accuracy", "fractal_change_accuracy"
    ]
    
    avg_metrics = {}
    for metric in basic_metrics + morphology_metrics:
        if metric in df.columns:
            avg_metrics[f"avg_{metric}"] = df[metric].mean()
            avg_metrics[f"std_{metric}"] = df[metric].std()

    # 建立平均值行時確保欄位順序
    avg_row = {
        "image": "Average",  # 確保 image 在第一個
        **{metric: df[metric].mean() for metric in basic_metrics + morphology_metrics if metric in df.columns},
        # 整體血管密度變化指標
        "vessel_density_change_mae": overall_vessel_metrics["vessel_density_change_mae"],
        "vessel_density_change_correlation": overall_vessel_metrics["vessel_density_change_correlation"],
        "vessel_density_direction_accuracy": overall_vessel_metrics["vessel_density_direction_accuracy"],
        "mean_gt_density_change": overall_vessel_metrics["mean_gt_density_change"],
        "mean_generated_density_change": overall_vessel_metrics["mean_generated_density_change"],
        # 整體二分類趨勢預測準確率
        "binary_trend_accuracy": overall_binary_trend_metrics["binary_trend_accuracy"],
        "increase_accuracy": overall_binary_trend_metrics["increase_accuracy"],
        "decrease_accuracy": overall_binary_trend_metrics["decrease_accuracy"],
        "precision_increase": overall_binary_trend_metrics["precision_increase"],
        "recall_increase": overall_binary_trend_metrics["recall_increase"],
        "f1_score_increase": overall_binary_trend_metrics["f1_score_increase"],
        "real_increase_count": overall_binary_trend_metrics["real_increase_count"],
        "real_decrease_count": overall_binary_trend_metrics["real_decrease_count"],
        "total_significant_samples": overall_binary_trend_metrics["total_significant_samples"],
        "filtered_stable_samples": overall_binary_trend_metrics["filtered_stable_samples"],
    }

    # 建立標準差行時確保欄位順序
    std_row = {
        "image": "StdDev",  # 確保 image 在第一個
        **{metric: df[metric].std() for metric in basic_metrics + morphology_metrics if metric in df.columns},
        # 血管指標的標準差設為0（因為是整體計算）
        **{k: 0.0 for k in avg_row.keys() if k.startswith(("vessel_", "binary_", "increase_", "decrease_", "precision_", "recall_", "f1_", "real_", "total_", "filtered_"))},
        "mean_gt_density_change": 0.0,
        "mean_generated_density_change": 0.0,
    }

    # 添加平均值和標準差行到DataFrame
    df = pd.concat([df, pd.DataFrame([avg_row, std_row])], ignore_index=True)

    # 明確設定欄位順序，確保 image 在第一列
    desired_columns = ["image"] + [col for col in df.columns if col != "image"]
    df = df[desired_columns]

    # 儲存詳細結果
    csv_path = os.path.join(save_dir, "enhanced_metrics_with_morphology.csv")
    df.to_csv(csv_path, index=False, float_format="%.4f")

    # 儲存血管密度變化趨勢分析（二分類版本）
    trend_analysis_path = os.path.join(save_dir, "vessel_binary_trend_analysis.csv")
    trend_df = pd.DataFrame([{
        "metric": "binary_trend_accuracy",
        "value": overall_binary_trend_metrics["binary_trend_accuracy"],
        "real_increase_count": overall_binary_trend_metrics["real_increase_count"],
        "real_decrease_count": overall_binary_trend_metrics["real_decrease_count"],
        "pred_increase_count": overall_binary_trend_metrics["pred_increase_count"],
        "pred_decrease_count": overall_binary_trend_metrics["pred_decrease_count"],
        "increase_accuracy": overall_binary_trend_metrics["increase_accuracy"],
        "decrease_accuracy": overall_binary_trend_metrics["decrease_accuracy"],
        "precision_increase": overall_binary_trend_metrics["precision_increase"],
        "recall_increase": overall_binary_trend_metrics["recall_increase"],
        "f1_score_increase": overall_binary_trend_metrics["f1_score_increase"],
        "total_significant_samples": overall_binary_trend_metrics["total_significant_samples"],
        "filtered_stable_samples": overall_binary_trend_metrics["filtered_stable_samples"],
        "true_positives": overall_binary_trend_metrics["true_positives"],
        "false_positives": overall_binary_trend_metrics["false_positives"],
        "false_negatives": overall_binary_trend_metrics["false_negatives"],
        "true_negatives": overall_binary_trend_metrics["true_negatives"],
    }])
    trend_df.to_csv(trend_analysis_path, index=False, float_format="%.4f")

    # 儲存形態學指標分析
    morphology_analysis_path = os.path.join(save_dir, "vessel_morphology_analysis.csv")
    morphology_summary = []
    
    for metric_base in ["mean_tortuosity", "fractal_dimension"]:
        before_col = f"before_{metric_base}"
        generated_col = f"generated_{metric_base}"
        gt_col = f"gt_{metric_base}"
        
        if all(col in df.columns for col in [before_col, generated_col, gt_col]):
            # 排除統計行
            data_rows = df[df['image'].str.contains('Average|StdDev') == False]
            
            before_mean = data_rows[before_col].mean()
            generated_mean = data_rows[generated_col].mean()
            gt_mean = data_rows[gt_col].mean()
            
            real_change = gt_mean - before_mean
            predicted_change = generated_mean - before_mean
            change_error = abs(predicted_change - real_change)
            
            morphology_summary.append({
                "metric": metric_base,
                "before_mean": before_mean,
                "gt_mean": gt_mean,
                "generated_mean": generated_mean,
                "real_change": real_change,
                "predicted_change": predicted_change,
                "change_error": change_error,
                "change_correlation": np.corrcoef(
                    data_rows[gt_col] - data_rows[before_col], 
                    data_rows[generated_col] - data_rows[before_col]
                )[0,1] if len(data_rows) > 1 else 0.0
            })
    
    morphology_df = pd.DataFrame(morphology_summary)
    morphology_df.to_csv(morphology_analysis_path, index=False, float_format="%.4f")

    # 列印結果摘要
    print(f"\n{'='*80}")
    print(f"推論與評估完成！結果保存在：{save_dir}")
    print(f"{'='*80}")
    print(f"評估影像數量: {len(individual_results)}")
    
    print(f"\n基本指標平均值:")
    for metric in basic_metrics:
        print(f"  {metric.upper()}: {avg_metrics[f'avg_{metric}']:.4f} ± {avg_metrics[f'std_{metric}']:.4f}")
    
    print(f"\n血管密度變化指標:")
    print(f"  變化量相關係數: {overall_vessel_metrics['vessel_density_change_correlation']:.4f}")
    print(f"  變化方向準確率: {overall_vessel_metrics['vessel_density_direction_accuracy']:.4f}")
    print(f"  變化量MAE: {overall_vessel_metrics['vessel_density_change_mae']:.4f}")
    
    print(f"\n血管密度變化趨勢預測（二分類）:")
    print(f"  總體二分類準確率: {overall_binary_trend_metrics['binary_trend_accuracy']:.4f}")
    print(f"  有效樣本數: {overall_binary_trend_metrics['total_significant_samples']} (過濾掉 {overall_binary_trend_metrics['filtered_stable_samples']} 個穩定樣本)")
    print(f"  真實變化趨勢分布: 增加={overall_binary_trend_metrics['real_increase_count']}, 減少={overall_binary_trend_metrics['real_decrease_count']}")
    print(f"  預測變化趨勢分布: 增加={overall_binary_trend_metrics['pred_increase_count']}, 減少={overall_binary_trend_metrics['pred_decrease_count']}")
    print(f"  各趨勢預測準確率:")
    print(f"    - 增加趨勢準確率: {overall_binary_trend_metrics['increase_accuracy']:.4f}")
    print(f"    - 減少趨勢準確率: {overall_binary_trend_metrics['decrease_accuracy']:.4f}")
    print(f"  增加趨勢分類指標:")
    print(f"    - 精確率: {overall_binary_trend_metrics['precision_increase']:.4f}")
    print(f"    - 召回率: {overall_binary_trend_metrics['recall_increase']:.4f}")
    print(f"    - F1分數: {overall_binary_trend_metrics['f1_score_increase']:.4f}")
    
    print(f"\n血管形態學指標:")
    if morphology_summary:
        for summary in morphology_summary:
            metric_name = summary['metric'].replace('_', ' ').title()
            print(f"  {metric_name}:")
            print(f"    - 變化預測誤差: {summary['change_error']:.4f}")
            print(f"    - 變化相關係數: {summary['change_correlation']:.4f}")
            print(f"    - 真實變化: {summary['real_change']:.4f}")
            print(f"    - 預測變化: {summary['predicted_change']:.4f}")
    
    print(f"\n檔案輸出:")
    print(f"  詳細指標: {csv_path}")
    print(f"  二分類趨勢分析: {trend_analysis_path}")
    print(f"  形態學分析: {morphology_analysis_path}")
    if save_images:
        print(f"  生成影像: {os.path.join(save_dir, 'generated_images')}")
    if save_contour_overlays:
        print(f"  輪廓重疊: {os.path.join(save_dir, 'contour_overlays')} (藍色=治療前, 紅色=真實治療後, 綠色=生成治療後)")

    return avg_metrics, overall_vessel_metrics, overall_binary_trend_metrics


# 使用範例
if __name__ == "__main__":
    run_enhanced_inference(
        weight_path="./pix2pixHD_checkpoint/seed_123_20250601_vessel_precision_ablation_study_100.0,0.0,10.0,0.0,500,flip_affine_2/best_fold_2_epoch_458_score_0.5924.pth",
        before_image_dir="../../Data/PCV_20250613/have_label_dataset_preCC/and_images_threshold/T_115_25_del",
        after_image_dir="../../Data/PCV_20250613/ground_truth/T_115_0_del/SIFT_filled",
        save_dir="../../Data/PCV_20250613/inference_results/T_115_0_del",
        batch_size=4,
        save_images=True,
        save_contour_overlays=True
    )