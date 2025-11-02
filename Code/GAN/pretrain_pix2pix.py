import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from sklearn.model_selection import train_test_split, KFold
import copy
from PIL import Image
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim
from datetime import datetime
import pandas as pd
from tqdm import tqdm
import argparse
import random
import torch.nn.functional as F
import torchvision.models as models
import shutil
import cv2
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops
import functools
# -------------------------------------------------
# 工具函式
# -------------------------------------------------


def get_unique_folder_name(base_path):
    """
    檢查資料夾是否存在，如果存在則在後面加上編號
    例如: folder -> folder_1 -> folder_2

    Args:
        base_path (str): 原始資料夾路徑

    Returns:
        str: 不重複的資料夾路徑
    """
    if not os.path.exists(base_path):
        return base_path

    counter = 1
    while True:
        new_path = f"{base_path}_{counter}"
        if not os.path.exists(new_path):
            return new_path
        counter += 1


def calculate_vessel_density_change(
    before_images, generated_images, ground_truth_images, threshold=0.5
):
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
            correlation = torch.corrcoef(
                torch.stack([gt_change_flat, generated_change_flat])
            )[0, 1]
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
        "vessel_density_change_mae": change_mae.item(),
        "vessel_density_change_mse": change_mse.item(),
        "vessel_density_change_correlation": correlation.item(),
        "vessel_density_direction_accuracy": direction_accuracy.item(),
        "mean_gt_density_change": torch.mean(gt_change).item(),
        "mean_generated_density_change": torch.mean(generated_change).item(),
        "std_gt_density_change": torch.std(gt_change).item(),
        "std_generated_density_change": torch.std(generated_change).item(),
    }


# -------------------------------------------------
# Dataset 類別
# -------------------------------------------------


class TreatmentDataset(Dataset):
    """基本的治療資料集類別"""

    def __init__(self, before_dir, after_dir, transform=None):
        self.before_dir = before_dir
        self.after_dir = after_dir
        self.transform = transform
        self.image_pairs = self._load_image_pairs()

    def _load_image_pairs(self):
        """載入配對的治療前後影像"""
        image_pairs = []
        before_files = sorted(os.listdir(self.before_dir))
        after_files = sorted(os.listdir(self.after_dir))

        for before_name, after_name in zip(before_files, after_files):
            if before_name.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif")
            ) and after_name.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif")
            ):
                image_pairs.append(
                    {
                        "before": os.path.join(self.before_dir, before_name),
                        "after": os.path.join(self.after_dir, after_name),
                        "filename": before_name,
                    }
                )
        return image_pairs

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        """返回正確的元組格式"""
        try:
            if idx >= len(self.image_pairs):
                idx = 0

            pair = self.image_pairs[idx]
            before_image = Image.open(pair["before"]).convert("L")
            after_image = Image.open(pair["after"]).convert("L")

            if self.transform:
                before_image = self.transform(before_image)
                after_image = self.transform(after_image)
            else:
                # 如果沒有變換，至少要轉為 tensor
                to_tensor = transforms.ToTensor()
                before_image = to_tensor(before_image)
                after_image = to_tensor(after_image)

                # 正規化到 [-1, 1]
                normalize = transforms.Normalize((0.5,), (0.5,))
                before_image = normalize(before_image)
                after_image = normalize(after_image)

            # 關鍵：返回元組格式，和您原始版本一樣
            return before_image, after_image, pair["before"]

        except Exception as e:
            print(f"處理圖像時出錯 idx={idx}: {e}")
            # 返回預設圖像
            before_image = torch.zeros(1, 256, 256)
            after_image = torch.zeros(1, 256, 256)
            before_image = transforms.Normalize((0.5,), (0.5,))(before_image)
            after_image = transforms.Normalize((0.5,), (0.5,))(after_image)
            return before_image, after_image, "error_default.png"


class TreatmentDatasetWithAug(Dataset):
    """支援資料增強的治療資料集類別"""

    def __init__(
        self, before_dir, after_dir, transform=None, aug_factor=5, indices=None
    ):
        self.before_dir = before_dir
        self.after_dir = after_dir
        self.transform = transform
        self.aug_factor = aug_factor  # 每個圖像增強的次數
        self.image_pairs = self._load_image_pairs()

        # 僅保留指定索引的圖像對
        if indices is not None:
            self.image_pairs = [self.image_pairs[i] for i in indices]

    def _load_image_pairs(self):
        """載入配對的治療前後影像"""
        image_pairs = []
        before_files = sorted(os.listdir(self.before_dir))
        after_files = sorted(os.listdir(self.after_dir))

        for before_name, after_name in zip(before_files, after_files):
            if before_name.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif")
            ) and after_name.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif")
            ):
                image_pairs.append(
                    {
                        "before": os.path.join(self.before_dir, before_name),
                        "after": os.path.join(self.after_dir, after_name),
                    }
                )
        return image_pairs

    def __len__(self):
        return len(self.image_pairs) * self.aug_factor

    def __getitem__(self, idx):
        # 決定使用哪個基本圖像對
        orig_idx = idx // self.aug_factor
        aug_idx = idx % self.aug_factor

        try:
            pair = self.image_pairs[orig_idx]
            before_image = Image.open(pair["before"]).convert("L")
            after_image = Image.open(pair["after"]).convert("L")

            # 建立隨機種子以確保配對圖像獲得相同的空間變換
            seed = torch.randint(0, 2**32, (1,)).item() + aug_idx

            # 應用標準變換
            if self.transform:
                # 設定種子以確保一致性
                torch.manual_seed(seed)
                random.seed(seed)
                before_image = self.transform(before_image)

                torch.manual_seed(seed)
                random.seed(seed)
                after_image = self.transform(after_image)
        except Exception as e:
            print(f"處理圖像時出錯 idx={idx}, orig_idx={orig_idx}: {e}")
            # 返回預設圖像
            before_image = torch.zeros(1, 256, 256)
            after_image = torch.zeros(1, 256, 256)
            before_image = transforms.Normalize((0.5,), (0.5,))(before_image)
            after_image = transforms.Normalize((0.5,), (0.5,))(after_image)

        return (
            before_image,
            after_image,
            pair["before"] if "pair" in locals() else "error.jpg",
        )


# -------------------------------------------------
# Pix2Pix Generator 類別 (UNet架構)
# -------------------------------------------------


class UnetGenerator(nn.Module):
    """Create a Unet-based generator"""

    def __init__(
        self,
        input_nc,
        output_nc,
        num_downs=8,
        ngf=64,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
    ):
        """Construct a Unet generator
        Parameters:
            input_nc (int)  -- the number of channels in input images
            output_nc (int) -- the number of channels in output images
            num_downs (int) -- the number of downsamplings in UNet. For example, if |num_downs| == 8,
                              image of size 256x256 will become of size 1x1 at the bottleneck
            ngf (int)       -- the number of filters in the last conv layer
            norm_layer      -- normalization layer
            use_dropout (bool) -- if use dropout layers
        """
        super(UnetGenerator, self).__init__()
        # construct unet structure
        unet_block = UnetSkipConnectionBlock(
            ngf * 8,
            ngf * 8,
            input_nc=None,
            submodule=None,
            norm_layer=norm_layer,
            innermost=True,
        )
        for i in range(num_downs - 5):  # add intermediate layers with ngf * 8 filters
            unet_block = UnetSkipConnectionBlock(
                ngf * 8,
                ngf * 8,
                input_nc=None,
                submodule=unet_block,
                norm_layer=norm_layer,
                use_dropout=use_dropout,
            )
        # gradually reduce the number of filters from ngf * 8 to ngf
        unet_block = UnetSkipConnectionBlock(
            ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        self.model = UnetSkipConnectionBlock(
            output_nc,
            ngf,
            input_nc=input_nc,
            submodule=unet_block,
            outermost=True,
            norm_layer=norm_layer,
        )

    def forward(self, input):
        """Standard forward"""
        return self.model(input)


class UnetSkipConnectionBlock(nn.Module):
    """Defines the Unet submodule with skip connection.
    X -------------------identity----------------------
    |-- downsampling -- |submodule| -- upsampling --|
    """

    def __init__(
        self,
        outer_nc,
        inner_nc,
        input_nc=None,
        submodule=None,
        outermost=False,
        innermost=False,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
    ):
        """Construct a Unet submodule with skip connections.

        Parameters:
            outer_nc (int) -- the number of filters in the outer conv layer
            inner_nc (int) -- the number of filters in the inner conv layer
            input_nc (int) -- the number of channels in input images/features
            submodule (UnetSkipConnectionBlock) -- previously defined submodules
            outermost (bool)    -- if this module is the outermost module
            innermost (bool)    -- if this module is the innermost module
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers.
        """
        super(UnetSkipConnectionBlock, self).__init__()
        self.outermost = outermost
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(
            input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
        )
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1
            )
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(
                inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
            )
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2,
                outer_nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            )
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]

            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:  # add skip connections
            return torch.cat([x, self.model(x)], 1)


# -------------------------------------------------
# Pix2Pix Discriminator 類別
# -------------------------------------------------


class NLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator"""

    def __init__(self, input_nc, ndf=64, n_layers=4, norm_layer=nn.BatchNorm2d):
        """Construct a PatchGAN discriminator

        Parameters:
            input_nc (int)  -- the number of channels in input images
            ndf (int)       -- the number of filters in the last conv layer
            n_layers (int)  -- the number of conv layers in the discriminator
            norm_layer      -- normalization layer
        """
        super(NLayerDiscriminator, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = 1
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True),
        ]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=kw,
                    stride=2,
                    padding=padw,
                    bias=use_bias,
                ),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            nn.Conv2d(
                ndf * nf_mult_prev,
                ndf * nf_mult,
                kernel_size=kw,
                stride=1,
                padding=padw,
                bias=use_bias,
            ),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
        ]

        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)
        ]  # output 1 channel prediction map
        self.model = nn.Sequential(*sequence)

    def forward(self, before, after):
        """Standard forward."""
        x = torch.cat((before, after), dim=1)
        return self.model(x)


# -------------------------------------------------
# 工具函式 (SSIM, Dice, evaluate_model)
# -------------------------------------------------


def preprocess_images(generated, ground_truth):
    """將影像從 [-1,1] 轉換到 [0,1] 範圍並轉為 numpy"""
    generated = generated.cpu().numpy()
    ground_truth = ground_truth.cpu().numpy()
    generated = (generated + 1) / 2
    ground_truth = (ground_truth + 1) / 2
    generated = np.clip(generated, 0, 1)
    ground_truth = np.clip(ground_truth, 0, 1)
    return generated, ground_truth


def calculate_ssim(generated, ground_truth):
    """計算 SSIM 指標"""
    generated, ground_truth = preprocess_images(generated, ground_truth)
    ssim_sum = 0.0
    for gen, gt in zip(generated, ground_truth):
        gen = np.squeeze(gen)
        gt = np.squeeze(gt)
        ssim_value = ssim(gen, gt, data_range=1.0)
        ssim_sum += ssim_value
    avg_ssim = ssim_sum / generated.shape[0]
    return avg_ssim


def calculate_dice(generated, ground_truth):
    """計算 Dice 係數"""
    generated, ground_truth = preprocess_images(generated, ground_truth)
    dice_sum = 0.0
    for gen, gt in zip(generated, ground_truth):
        gen = np.squeeze(gen)
        gt = np.squeeze(gt)
        gen = (gen > 0.5).astype(np.float32)
        gt = (gt > 0.5).astype(np.float32)
        intersection = np.sum(gen * gt)
        union = np.sum(gen) + np.sum(gt)
        if union == 0:
            dice = 1.0
        else:
            dice = (2.0 * intersection) / union
        dice_sum += dice
    avg_dice = dice_sum / generated.shape[0]
    return avg_dice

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
    
    # 需要額外import
    from skimage.morphology import skeletonize
    from skimage.measure import label, regionprops
    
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

def calculate_vessel_density_trend_accuracy(
    before_images, generated_images, ground_truth_images, threshold=0.5
):
    """
    計算血管密度變化趨勢的二分類準確率
    比較 (治療前→真實治療後) 與 (治療前→生成治療後) 的變化趨勢是否一致

    Args:
        before_images: 治療前影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        generated_images: 生成的治療後影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        ground_truth_images: 真實的治療後影像 [batch_size, 1, H, W], 範圍 [-1, 1]
        threshold: 血管二值化閾值

    Returns:
        dict: 包含趨勢預測準確率和詳細統計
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
    gt_change = gt_density - before_density  # 真實的密度變化 (這是我們的「標籤」)

    # 將變化量轉換為趨勢（增加=1, 減少=-1, 不變=0）
    # 使用小的閾值來避免微小變化被歸類為"變化"
    change_threshold = 0.001  # 可以根據需要調整

    # 真實趨勢（從治療前到真實治療後）
    gt_trend = torch.zeros_like(gt_change)
    gt_trend[gt_change > change_threshold] = 1  # 增加
    gt_trend[gt_change < -change_threshold] = -1  # 減少
    # gt_trend[abs(gt_change) <= change_threshold] = 0  # 不變（已經是0）

    # 預測趨勢（從治療前到生成治療後）
    generated_trend = torch.zeros_like(generated_change)
    generated_trend[generated_change > change_threshold] = 1  # 增加
    generated_trend[generated_change < -change_threshold] = -1  # 減少

    # 計算趨勢預測準確率（二分類：趨勢一致 vs 趨勢不一致）
    correct_predictions = (gt_trend == generated_trend).float()
    trend_accuracy = torch.mean(correct_predictions).item()

    # 統計真實趨勢的分布
    real_increase_count = torch.sum(gt_trend == 1).item()
    real_decrease_count = torch.sum(gt_trend == -1).item()
    real_stable_count = torch.sum(gt_trend == 0).item()

    # 統計預測趨勢的分布
    pred_increase_count = torch.sum(generated_trend == 1).item()
    pred_decrease_count = torch.sum(generated_trend == -1).item()
    pred_stable_count = torch.sum(generated_trend == 0).item()

    # 計算各真實趨勢下的預測準確率
    increase_correct = torch.sum((gt_trend == 1) & (generated_trend == 1)).item()
    decrease_correct = torch.sum((gt_trend == -1) & (generated_trend == -1)).item()
    stable_correct = torch.sum((gt_trend == 0) & (generated_trend == 0)).item()

    increase_accuracy = (
        increase_correct / real_increase_count if real_increase_count > 0 else 0
    )
    decrease_accuracy = (
        decrease_correct / real_decrease_count if real_decrease_count > 0 else 0
    )
    stable_accuracy = stable_correct / real_stable_count if real_stable_count > 0 else 0

    return {
        "vessel_density_trend_accuracy": trend_accuracy,
        "real_increase_count": real_increase_count,
        "real_decrease_count": real_decrease_count,
        "real_stable_count": real_stable_count,
        "pred_increase_count": pred_increase_count,
        "pred_decrease_count": pred_decrease_count,
        "pred_stable_count": pred_stable_count,
        "increase_trend_accuracy": increase_accuracy,
        "decrease_trend_accuracy": decrease_accuracy,
        "stable_trend_accuracy": stable_accuracy,
        "total_samples": len(gt_trend),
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
    contour_dice = (1.0 - contour_dice_loss(generated, ground_truth).item())
    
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

def evaluate_model(model, data_loader, device, fold, test_results_path):
    """評估模型性能並保存結果，包含血管密度變化分析、趨勢預測準確率和形態學指標"""
    model.eval()
    results = []
    save_dir = f"{test_results_path}/fold_{fold}"
    images_dir = os.path.join(save_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # 收集所有批次的影像用於計算血管密度變化
    all_before_images = []
    all_generated_images = []
    all_after_images = []

    with torch.no_grad():
        for batch_idx, (before, after, image_paths) in enumerate(
            tqdm(data_loader, desc=f"評估測試集 Fold {fold}")
        ):
            before = before.to(device)
            after = after.to(device)
            generated = model(before)

            # 收集影像用於後續血管密度變化計算
            all_before_images.append(before)
            all_generated_images.append(generated)
            all_after_images.append(after)

            for i in range(before.size(0)):
                image_name = os.path.splitext(os.path.basename(image_paths[i]))[0]
                single_before = before[i : i + 1]
                single_after = after[i : i + 1]
                single_generated = generated[i : i + 1]

                # 儲存比較圖片
                comparison = torch.cat(
                    [single_before, single_generated, single_after], dim=3
                )
                save_image(
                    comparison * 0.5 + 0.5,
                    os.path.join(images_dir, f"{image_name}_comparison.png"),
                )

                # 儲存生成的圖片
                save_image(
                    single_generated * 0.5 + 0.5,
                    os.path.join(images_dir, f"{image_name}_generated.png"),
                )

                # 儲存輪廓重疊圖
                gt_np = (single_after.cpu().numpy()[0, 0] * 0.5 + 0.5) * 255
                gen_np = (single_generated.cpu().numpy()[0, 0] * 0.5 + 0.5) * 255
                before_np = (single_before.cpu().numpy()[0, 0] * 0.5 + 0.5) * 255

                gt_np = gt_np.astype(np.uint8)
                gen_np = gen_np.astype(np.uint8)
                before_np = before_np.astype(np.uint8)

                _, gt_bin = cv2.threshold(gt_np, 127, 255, cv2.THRESH_BINARY)
                _, gen_bin = cv2.threshold(gen_np, 127, 255, cv2.THRESH_BINARY)
                _, before_bin = cv2.threshold(before_np, 127, 255, cv2.THRESH_BINARY)

                gt_contours, _ = cv2.findContours(
                    gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                gen_contours, _ = cv2.findContours(
                    gen_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                before_contours, _ = cv2.findContours(
                    before_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )

                contour_img = np.zeros(
                    (gt_np.shape[0], gt_np.shape[1], 3), dtype=np.uint8
                )

                # 藍色=治療前，紅色=真實治療後，綠色=生成治療後
                cv2.drawContours(contour_img, before_contours, -1, (255, 0, 0), 2)
                cv2.drawContours(contour_img, gt_contours, -1, (0, 0, 255), 2)
                cv2.drawContours(contour_img, gen_contours, -1, (0, 255, 0), 2)

                contour_path = os.path.join(images_dir, f"{image_name}_contour.png")
                cv2.imwrite(contour_path, contour_img)

                # 計算基本評估指標
                mse = nn.MSELoss()(single_generated, single_after).item()
                mse_255 = nn.MSELoss()(
                    single_generated * 255, single_after * 255
                ).item()
                psnr = 10 * torch.log10(1 / torch.tensor(mse)).item()
                ssim_value = calculate_ssim(single_generated, single_after)
                dice = calculate_dice(single_generated, single_after)
                contour_dice = (
                    1.0 - ContourDiceLoss()(single_generated, single_after).item()
                )

                # 計算形態學指標
                before_morphology = calculate_vessel_morphology_metrics(single_before)
                generated_morphology = calculate_vessel_morphology_metrics(single_generated)
                gt_morphology = calculate_vessel_morphology_metrics(single_after)

                # 計算形態學變化指標
                tortuosity_change_accuracy = abs(
                    (generated_morphology["mean_tortuosity"] - before_morphology["mean_tortuosity"]) -
                    (gt_morphology["mean_tortuosity"] - before_morphology["mean_tortuosity"])
                )
                fractal_change_accuracy = abs(
                    (generated_morphology["fractal_dimension"] - before_morphology["fractal_dimension"]) -
                    (gt_morphology["fractal_dimension"] - before_morphology["fractal_dimension"])
                )

                # 整合所有結果
                result_dict = {
                    "image_name": image_name,
                    "mse": mse_255,
                    "psnr": psnr,
                    "ssim": ssim_value,
                    "dice": dice,
                    "contour_dice": contour_dice,
                    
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
                    "gt_mean_tortuosity": gt_morphology["mean_tortuosity"],
                    "gt_weighted_mean_tortuosity": gt_morphology["weighted_mean_tortuosity"],
                    "gt_fractal_dimension": gt_morphology["fractal_dimension"],
                    "gt_tortuosity_quality": gt_morphology["tortuosity_quality_score"],
                    "gt_fractal_quality": gt_morphology["fractal_quality_score"],
                    
                    # 形態學變化指標
                    "tortuosity_change_accuracy": tortuosity_change_accuracy,
                    "fractal_change_accuracy": fractal_change_accuracy,
                }
                
                results.append(result_dict)

    # 計算血管密度變化指標
    all_before = torch.cat(all_before_images, dim=0)
    all_generated = torch.cat(all_generated_images, dim=0)
    all_after = torch.cat(all_after_images, dim=0)

    vessel_density_metrics = calculate_vessel_density_change(
        all_before, all_generated, all_after
    )

    # 計算血管密度變化趨勢預測準確率（原始三分類）
    trend_metrics = calculate_vessel_density_trend_accuracy(
        all_before, all_generated, all_after
    )

    # 計算血管密度變化趨勢預測準確率（新增：二分類）
    binary_trend_metrics = calculate_vessel_density_binary_trend_accuracy(
        all_before, all_generated, all_after
    )

    # 計算平均指標
    avg_mse = np.mean([r["mse"] for r in results])
    avg_psnr = np.mean([r["psnr"] for r in results])
    avg_ssim = np.mean([r["ssim"] for r in results])
    avg_dice = np.mean([r["dice"] for r in results])
    avg_contour_dice = np.mean([r["contour_dice"] for r in results])

    # 計算形態學指標平均值
    morphology_metrics = [
        "before_mean_tortuosity", "generated_mean_tortuosity", "gt_mean_tortuosity",
        "before_fractal_dimension", "generated_fractal_dimension", "gt_fractal_dimension",
        "tortuosity_change_accuracy", "fractal_change_accuracy"
    ]
    
    avg_morphology = {}
    for metric in morphology_metrics:
        avg_morphology[f"avg_{metric}"] = np.mean([r[metric] for r in results])

    # 整合所有結果
    avg_results = {
        "mse": avg_mse,
        "psnr": avg_psnr,
        "ssim": avg_ssim,
        "dice": avg_dice,
        "contour_dice": avg_contour_dice,
        
        # 血管密度變化指標
        "vessel_density_change_mae": vessel_density_metrics["vessel_density_change_mae"],
        "vessel_density_change_mse": vessel_density_metrics["vessel_density_change_mse"],
        "vessel_density_change_correlation": vessel_density_metrics["vessel_density_change_correlation"],
        "vessel_density_direction_accuracy": vessel_density_metrics["vessel_density_direction_accuracy"],
        "mean_gt_density_change": vessel_density_metrics["mean_gt_density_change"],
        "mean_generated_density_change": vessel_density_metrics["mean_generated_density_change"],
        
        # 三分類血管密度變化趨勢預測準確率
        "vessel_density_trend_accuracy": trend_metrics["vessel_density_trend_accuracy"],
        "real_increase_count": trend_metrics["real_increase_count"],
        "real_decrease_count": trend_metrics["real_decrease_count"],
        "real_stable_count": trend_metrics["real_stable_count"],
        "increase_trend_accuracy": trend_metrics["increase_trend_accuracy"],
        "decrease_trend_accuracy": trend_metrics["decrease_trend_accuracy"],
        "stable_trend_accuracy": trend_metrics["stable_trend_accuracy"],
        
        # 二分類血管密度變化趨勢預測準確率
        "binary_trend_accuracy": binary_trend_metrics["binary_trend_accuracy"],
        "binary_increase_accuracy": binary_trend_metrics["increase_accuracy"],
        "binary_decrease_accuracy": binary_trend_metrics["decrease_accuracy"],
        "precision_increase": binary_trend_metrics["precision_increase"],
        "recall_increase": binary_trend_metrics["recall_increase"],
        "f1_score_increase": binary_trend_metrics["f1_score_increase"],
        "total_significant_samples": binary_trend_metrics["total_significant_samples"],
        "filtered_stable_samples": binary_trend_metrics["filtered_stable_samples"],
        
        # 形態學指標
        **avg_morphology,
    }

    # wandb 記錄（添加所有新指標）
    wandb_log_dict = {
        f"fold_{fold}/test_metrics/avg_mse": avg_mse,
        f"fold_{fold}/test_metrics/avg_psnr": avg_psnr,
        f"fold_{fold}/test_metrics/avg_ssim": avg_ssim,
        f"fold_{fold}/test_metrics/avg_dice": avg_dice,
        f"fold_{fold}/test_metrics/avg_contour_dice": avg_contour_dice,
        
        # 血管密度變化指標
        f"fold_{fold}/test_metrics/vessel_density_change_mae": vessel_density_metrics["vessel_density_change_mae"],
        f"fold_{fold}/test_metrics/vessel_density_change_correlation": vessel_density_metrics["vessel_density_change_correlation"],
        f"fold_{fold}/test_metrics/vessel_density_direction_accuracy": vessel_density_metrics["vessel_density_direction_accuracy"],
        
        # 三分類趨勢預測準確率
        f"fold_{fold}/test_metrics/vessel_density_trend_accuracy": trend_metrics["vessel_density_trend_accuracy"],
        f"fold_{fold}/test_metrics/increase_trend_accuracy": trend_metrics["increase_trend_accuracy"],
        f"fold_{fold}/test_metrics/decrease_trend_accuracy": trend_metrics["decrease_trend_accuracy"],
        f"fold_{fold}/test_metrics/stable_trend_accuracy": trend_metrics["stable_trend_accuracy"],
        
        # 二分類趨勢預測準確率
        f"fold_{fold}/test_metrics/binary_trend_accuracy": binary_trend_metrics["binary_trend_accuracy"],
        f"fold_{fold}/test_metrics/binary_increase_accuracy": binary_trend_metrics["increase_accuracy"],
        f"fold_{fold}/test_metrics/binary_decrease_accuracy": binary_trend_metrics["decrease_accuracy"],
        f"fold_{fold}/test_metrics/precision_increase": binary_trend_metrics["precision_increase"],
        f"fold_{fold}/test_metrics/recall_increase": binary_trend_metrics["recall_increase"],
        f"fold_{fold}/test_metrics/f1_score_increase": binary_trend_metrics["f1_score_increase"],
        
        # 形態學指標
        f"fold_{fold}/test_metrics/avg_tortuosity_change_accuracy": avg_morphology["avg_tortuosity_change_accuracy"],
        f"fold_{fold}/test_metrics/avg_fractal_change_accuracy": avg_morphology["avg_fractal_change_accuracy"],
    }
    
    wandb.log(wandb_log_dict)

    # 儲存詳細結果到 CSV（包含形態學指標）
    results_df = pd.DataFrame(results)
    
    # 計算並添加平均值行
    avg_basic_metrics = {
        "image_name": "Average",
        "mse": avg_mse,
        "psnr": avg_psnr,
        "ssim": avg_ssim,
        "dice": avg_dice,
        "contour_dice": avg_contour_dice,
    }
    
    # 添加形態學指標的平均值
    for metric in morphology_metrics:
        avg_basic_metrics[metric] = avg_morphology[f"avg_{metric}"]
    
    avg_row_df = pd.DataFrame([avg_basic_metrics])
    results_df = pd.concat([results_df, avg_row_df], ignore_index=True)

    csv_path = f"{save_dir}/evaluation_results_enhanced.csv"
    results_df.to_csv(csv_path, index=False, float_format="%.4f")

    # 儲存血管密度變化詳細結果（三分類版本）
    trend_results_path = f"{save_dir}/vessel_trend_analysis.csv"
    trend_df = pd.DataFrame([{
        "metric": "vessel_density_trend_accuracy_3class",
        "value": trend_metrics["vessel_density_trend_accuracy"],
        "real_increase_count": trend_metrics["real_increase_count"],
        "real_decrease_count": trend_metrics["real_decrease_count"],
        "real_stable_count": trend_metrics["real_stable_count"],
        "increase_trend_accuracy": trend_metrics["increase_trend_accuracy"],
        "decrease_trend_accuracy": trend_metrics["decrease_trend_accuracy"],
        "stable_trend_accuracy": trend_metrics["stable_trend_accuracy"],
        "total_samples": trend_metrics["total_samples"],
    }])
    trend_df.to_csv(trend_results_path, index=False, float_format="%.4f")

    # 儲存血管密度變化詳細結果（二分類版本）
    binary_trend_results_path = f"{save_dir}/vessel_binary_trend_analysis.csv"
    binary_trend_df = pd.DataFrame([{
        "metric": "binary_trend_accuracy",
        "value": binary_trend_metrics["binary_trend_accuracy"],
        "real_increase_count": binary_trend_metrics["real_increase_count"],
        "real_decrease_count": binary_trend_metrics["real_decrease_count"],
        "pred_increase_count": binary_trend_metrics["pred_increase_count"],
        "pred_decrease_count": binary_trend_metrics["pred_decrease_count"],
        "increase_accuracy": binary_trend_metrics["increase_accuracy"],
        "decrease_accuracy": binary_trend_metrics["decrease_accuracy"],
        "precision_increase": binary_trend_metrics["precision_increase"],
        "recall_increase": binary_trend_metrics["recall_increase"],
        "f1_score_increase": binary_trend_metrics["f1_score_increase"],
        "total_significant_samples": binary_trend_metrics["total_significant_samples"],
        "filtered_stable_samples": binary_trend_metrics["filtered_stable_samples"],
        "true_positives": binary_trend_metrics["true_positives"],
        "false_positives": binary_trend_metrics["false_positives"],
        "false_negatives": binary_trend_metrics["false_negatives"],
        "true_negatives": binary_trend_metrics["true_negatives"],
    }])
    binary_trend_df.to_csv(binary_trend_results_path, index=False, float_format="%.4f")

    # 儲存形態學指標分析
    morphology_analysis_path = f"{save_dir}/vessel_morphology_analysis.csv"
    morphology_summary = []
    
    for metric_base in ["mean_tortuosity", "fractal_dimension"]:
        before_col = f"before_{metric_base}"
        generated_col = f"generated_{metric_base}"
        gt_col = f"gt_{metric_base}"
        
        # 排除平均值行
        data_rows = results_df[results_df['image_name'] != 'Average']
        
        if len(data_rows) > 0:
            before_mean = data_rows[before_col].mean()
            generated_mean = data_rows[generated_col].mean()
            gt_mean = data_rows[gt_col].mean()
            
            real_change = gt_mean - before_mean
            predicted_change = generated_mean - before_mean
            change_error = abs(predicted_change - real_change)
            
            # 計算變化的相關係數
            real_changes = data_rows[gt_col] - data_rows[before_col]
            predicted_changes = data_rows[generated_col] - data_rows[before_col]
            
            if len(real_changes) > 1 and real_changes.std() > 1e-8 and predicted_changes.std() > 1e-8:
                change_correlation = np.corrcoef(real_changes, predicted_changes)[0,1]
                if np.isnan(change_correlation):
                    change_correlation = 0.0
            else:
                change_correlation = 0.0
            
            morphology_summary.append({
                "metric": metric_base,
                "before_mean": before_mean,
                "gt_mean": gt_mean,
                "generated_mean": generated_mean,
                "real_change": real_change,
                "predicted_change": predicted_change,
                "change_error": change_error,
                "change_correlation": change_correlation
            })
    
    morphology_df = pd.DataFrame(morphology_summary)
    morphology_df.to_csv(morphology_analysis_path, index=False, float_format="%.4f")

    # 打印結果摘要
    print(f"\n=== Fold {fold} 增強評估結果 ===")
    print(f"基本指標:")
    print(f"  Dice: {avg_dice:.4f}")
    print(f"  SSIM: {avg_ssim:.4f}")
    print(f"  PSNR: {avg_psnr:.4f}")
    print(f"  Contour Dice: {avg_contour_dice:.4f}")
    
    print(f"\n血管密度變化分析:")
    print(f"  密度變化相關係數: {vessel_density_metrics['vessel_density_change_correlation']:.4f}")
    print(f"  密度變化方向準確率: {vessel_density_metrics['vessel_density_direction_accuracy']:.4f}")
    
    print(f"\n血管密度變化趨勢分析 (三分類):")
    print(f"  總體趨勢預測準確率: {trend_metrics['vessel_density_trend_accuracy']:.4f}")
    print(f"  真實變化趨勢分布: 增加={trend_metrics['real_increase_count']}, 減少={trend_metrics['real_decrease_count']}, 穩定={trend_metrics['real_stable_count']}")
    
    print(f"\n血管密度變化趨勢分析 (二分類):")
    print(f"  二分類趨勢預測準確率: {binary_trend_metrics['binary_trend_accuracy']:.4f}")
    print(f"  有效樣本數: {binary_trend_metrics['total_significant_samples']} (過濾掉 {binary_trend_metrics['filtered_stable_samples']} 個穩定樣本)")
    print(f"  增加趨勢 - 精確率: {binary_trend_metrics['precision_increase']:.4f}, 召回率: {binary_trend_metrics['recall_increase']:.4f}, F1: {binary_trend_metrics['f1_score_increase']:.4f}")
    
    print(f"\n血管形態學分析:")
    if morphology_summary:
        for summary in morphology_summary:
            metric_name = summary['metric'].replace('_', ' ').title()
            print(f"  {metric_name}:")
            print(f"    變化預測誤差: {summary['change_error']:.4f}")
            print(f"    變化相關係數: {summary['change_correlation']:.4f}")

    print(f"\n檔案輸出:")
    print(f"  詳細評估結果: {csv_path}")
    print(f"  三分類趨勢分析: {trend_results_path}")
    print(f"  二分類趨勢分析: {binary_trend_results_path}")
    print(f"  形態學分析: {morphology_analysis_path}")
    print(f"  輪廓重疊圖: {images_dir} (藍色=治療前, 紅色=真實治療後, 綠色=生成治療後)")

    return avg_results


def save_test_set_images(base_dataset, test_indices, before_dir, after_dir, save_root):
    """
    將 test set 的影像儲存到指定資料夾中

    Args:
        base_dataset (Dataset): 原始資料集（用於獲取影像路徑）
        test_indices (list[int]): 測試集的索引
        before_dir (str): 治療前影像資料夾路徑
        after_dir (str): 治療後影像資料夾路徑
        save_root (str): 儲存的根目錄
    """
    and_images_dir = os.path.join(save_root, "and_images")
    gt_dir = os.path.join(save_root, "gt")
    os.makedirs(and_images_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    image_pairs = base_dataset._load_image_pairs()

    for idx in test_indices:
        pair = image_pairs[idx]
        before_path = pair["before"]
        after_path = pair["after"]
        image_name = os.path.basename(before_path)

        # 複製到指定資料夾
        shutil.copy(before_path, os.path.join(and_images_dir, image_name))
        shutil.copy(after_path, os.path.join(gt_dir, image_name))

    print(f"已儲存 {len(test_indices)} 張影像至 {save_root}")


def create_augmentation_transform(use_horizontal_flip=False, use_affine=False):
    """根據參數創建資料增強變換"""
    transform_list = []

    # 必須的 Resize 轉換
    transform_list.append(transforms.Resize((256, 256)))

    # 水平翻轉
    if use_horizontal_flip:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    # 仿射變換 (旋轉、平移、縮放)
    if use_affine:
        transform_list.append(
            transforms.RandomAffine(
                degrees=5,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                fill=0,
            )
        )

    # 必須的 ToTensor 和 Normalize 轉換
    transform_list.append(transforms.ToTensor())
    transform_list.append(transforms.Normalize((0.5,), (0.5,)))

    return transforms.Compose(transform_list)


def parse_args(
    weight_l1=100.0,
    weight_dice=0.0,
    weight_perceptual=0.0,
    weight_contour=0.0,
    weight_vessel=50.0,  # 新增：血管結構損失權重
    weight_vessel_density=25.0,  # 新增：血管密度損失權重
    epochs=400,
    project_name="pix2pix_vessel_precision",
):
    """解析命令列參數"""
    parser = argparse.ArgumentParser(description="pix2pix 訓練程式")
    args = parser.parse_args([])  # 創建空的參數

    # 手動設定參數
    args.weight_l1 = weight_l1
    args.weight_dice = weight_dice
    args.weight_perceptual = weight_perceptual
    args.weight_contour = weight_contour
    args.weight_vessel = weight_vessel  # 新增
    args.weight_vessel_density = weight_vessel_density  # 新增
    args.epochs = epochs
    args.project_name = project_name

    return args


# -------------------------------------------------
# 損失函數 (GANLoss, DiceLoss, ContourDiceLoss等)
# -------------------------------------------------


class GANLoss(nn.Module):
    """GAN 損失函數"""

    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer("real_label", torch.tensor(target_real_label))
        self.register_buffer("fake_label", torch.tensor(target_fake_label))
        self.loss = nn.BCEWithLogitsLoss()

    def get_target_tensor(self, prediction, target_is_real):
        """根據真假標籤獲取目標張量"""
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)

    def __call__(self, prediction, target_is_real):
        """計算 GAN 損失"""
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        return self.loss(prediction, target_tensor)


class DiceLoss(nn.Module):
    """Dice 損失函數"""

    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        """計算 Dice 損失"""
        # 先把 [-1,1] 轉到 [0,1]
        targets = (targets + 1) / 2
        predictions = (predictions + 1) / 2
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        intersection = (predictions * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            predictions.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


class ContourDiceLoss(nn.Module):
    """基於輪廓的 Dice 損失函數"""

    def __init__(self):
        super(ContourDiceLoss, self).__init__()

    def forward(self, preds, targets):
        """
        計算基於輪廓的 Dice 損失

        Args:
            preds: 預測圖像，形狀為 (B, 1, H, W)，範圍 [-1, 1]
            targets: 目標圖像，形狀為 (B, 1, H, W)，範圍 [-1, 1]

        Returns:
            Tensor: 批次平均的輪廓 Dice 損失
        """
        with torch.no_grad():
            # 將值從 [-1, 1] 映射到 [0, 1]
            preds = (preds + 1) / 2
            targets = (targets + 1) / 2

            preds_np = preds.detach().cpu().numpy()
            targets_np = targets.detach().cpu().numpy()

            losses = []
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
                losses.append(1.0 - dice)  # 轉為 loss

        return torch.tensor(np.mean(losses), dtype=torch.float32, device=preds.device)


class PerceptualLoss(nn.Module):
    """感知損失，使用預訓練的 VGG19 模型"""

    def __init__(self, layers=None, weights=None, device="cuda"):
        """
        初始化感知損失

        Args:
            layers (list): 要使用的 VGG 層索引列表，預設使用特定層組合
            weights (list): 各層損失的權重列表，預設為等權重
            device (str): 計算設備
        """
        super(PerceptualLoss, self).__init__()

        if layers is None:
            # VGG19 的特定層: relu1_1, relu2_1, relu3_1, relu4_1
            self.layers = [1, 6, 11, 20]
        else:
            self.layers = layers

        if weights is None:
            # 預設每層權重相同
            self.weights = [1.0 / len(self.layers)] * len(self.layers)
        else:
            assert len(weights) == len(layers), "層數量與權重數量不匹配"
            self.weights = weights

        # 載入預訓練的 VGG19 模型
        vgg = models.vgg19(pretrained=True).to(device)
        vgg.eval()

        # 提取需要的 VGG 特徵層
        self.slices = nn.ModuleList()
        start = 0
        for idx in self.layers:
            self.slices.append(
                nn.Sequential(*list(vgg.features.children())[start : idx + 1])
            )
            start = idx + 1

        # 凍結 VGG 參數
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, pred, target):
        """
        計算預測圖像與目標圖像之間的感知損失

        Args:
            pred (Tensor): 生成的圖像，形狀為 [B, C, H, W]
            target (Tensor): 目標圖像，形狀為 [B, C, H, W]

        Returns:
            loss (Tensor): 總感知損失
        """
        # 將像素值從 [-1,1] 轉換到 [0,1]
        pred = (pred + 1) / 2
        target = (target + 1) / 2

        # 處理單通道圖像 (灰度) -> 轉為三通道
        if pred.size(1) == 1:
            pred = pred.repeat(1, 3, 1, 1)
        if target.size(1) == 1:
            target = target.repeat(1, 3, 1, 1)

        # 標準化為 VGG 輸入
        pred = self._normalize(pred)
        target = self._normalize(target)

        loss = 0.0

        # 逐層提取特徵並計算損失
        for i, slice in enumerate(self.slices):
            pred = slice(pred)
            target = slice(target)

            # 計算當前層的特徵差異
            layer_loss = F.l1_loss(pred, target)
            loss += self.weights[i] * layer_loss

        return loss

    def _normalize(self, x):
        """標準化為 VGG 輸入格式"""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
        return (x - mean) / std


def vessel_loss(generated, target):
    """
    血管保持損失函數 - 強調血管結構的相似性
    """
    batch_size, channels, height, width = generated.shape

    # 使用Sobel算子檢測血管邊緣
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=torch.float32,
        device=generated.device,
    )
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        dtype=torch.float32,
        device=generated.device,
    )

    # 擴展維度以符合卷積要求
    sobel_x = sobel_x.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    sobel_y = sobel_y.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)

    # 計算梯度（血管邊緣）
    gen_grad_x = F.conv2d(generated, sobel_x, padding=1, groups=channels)
    gen_grad_y = F.conv2d(generated, sobel_y, padding=1, groups=channels)
    target_grad_x = F.conv2d(target, sobel_x, padding=1, groups=channels)
    target_grad_y = F.conv2d(target, sobel_y, padding=1, groups=channels)

    # 計算梯度強度（血管強度）
    gen_gradient_magnitude = torch.sqrt(gen_grad_x**2 + gen_grad_y**2 + 1e-8)
    target_gradient_magnitude = torch.sqrt(target_grad_x**2 + target_grad_y**2 + 1e-8)

    return F.l1_loss(gen_gradient_magnitude, target_gradient_magnitude)


def vessel_density_loss(generated, target, threshold=0.5):
    """
    血管密度損失函數 - 確保血管密度的一致性
    適用於anti-VEGF治療前後血管密度變化的預測

    Args:
        generated: 生成影像 [batch_size, channels, height, width]
        target: 目標影像 [batch_size, channels, height, width]
        threshold: 血管二值化閾值
    """
    # 將影像從[-1,1]正規化到[0,1]範圍
    generated = (generated + 1) / 2
    target = (target + 1) / 2
    generated = torch.clamp(generated, 0, 1)
    target = torch.clamp(target, 0, 1)

    # 二值化：將影像轉換為血管/非血管區域
    gen_binary = (generated > threshold).float()
    target_binary = (target > threshold).float()

    # 計算每個影像的血管密度（血管像素佔總像素的比例）
    gen_density = torch.mean(gen_binary, dim=[2, 3])  # [batch_size, channels]
    target_density = torch.mean(target_binary, dim=[2, 3])  # [batch_size, channels]

    # 計算密度差異
    density_diff = F.l1_loss(gen_density, target_density)

    return density_diff


def combined_vessel_loss(
    generated, target, vessel_weight=1.0, density_weight=0.5, threshold=0.5
):
    """
    組合血管損失函數

    Args:
        generated: 生成影像
        target: 目標影像
        vessel_weight: 血管結構損失權重
        density_weight: 血管密度損失權重
        threshold: 血管密度計算的二值化閾值
    """
    # 血管結構損失（邊緣保持）
    v_loss = vessel_loss(generated, target)

    # 血管密度損失
    d_loss = vessel_density_loss(generated, target, threshold)

    # 組合損失
    total_loss = vessel_weight * v_loss + density_weight * d_loss

    return total_loss, v_loss, d_loss


# -------------------------------------------------
# 訓練函式：使用Pix2Pix架構
# -------------------------------------------------


def train_model(
    generator,
    discriminator,
    train_loader,
    val_loader,
    num_epochs,
    device,
    fold,
    checkpoint_dir,
    samples_dir,
    weight_l1,
    weight_dice,
    weight_perceptual=0.0,
    weight_contour_dice=0.0,
    weight_vessel=25.0,  # 新增
    weight_vessel_density=400.0,  # 新增
):
    """
    Pix2Pix模型訓練函式

    Args:
        generator: UNet生成器模型
        discriminator: PatchGAN判別器模型
        train_loader: 訓練資料載入器
        val_loader: 驗證資料載入器
        num_epochs: 訓練 epoch 數
        device: 計算設備
        fold: 當前 fold 編號
        checkpoint_dir: 權重檔儲存目錄
        samples_dir: 樣本圖片儲存目錄
        weight_l1: L1 損失權重
        weight_dice: Dice 損失權重
        weight_perceptual: 感知損失權重
        weight_contour_dice: 輪廓 Dice 損失權重
        weight_vessel: 血管結構損失權重
        weight_vessel_density: 血管密度損失權重

    Returns:
        tuple: (最佳模型狀態, 最佳 Dice, 最佳 epoch)
    """
    # best_val_dice = -float("inf")
    best_val_score = -float("inf")  # 改為使用組合分數
    best_val_epoch = 0
    best_val_model_state = None
    best_val_optimizer_state = None
    best_val_metrics = None
    dice_compare_threshold = int(num_epochs * 0.75)  # 計算 75% 的 epoch 數

    # 初始化損失函數
    criterion_gan = GANLoss().to(device)
    criterion_l1 = nn.L1Loss()
    criterion_dice = DiceLoss().to(device)
    # 感知損失
    criterion_perceptual = PerceptualLoss(device=device).to(device)
    # contour_dice
    criterion_contour_dice = ContourDiceLoss().to(device)

    # 定義優化器
    optimizer_g = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    # 學習率調度器
    scheduler_g = optim.lr_scheduler.MultiStepLR(
        optimizer_g, milestones=[100, 200], gamma=0.5
    )
    scheduler_d = optim.lr_scheduler.MultiStepLR(
        optimizer_d, milestones=[100, 200], gamma=0.5
    )

    os.makedirs(f"{samples_dir}/fold_{fold}", exist_ok=True)

    print(f"\n開始訓練 Fold {fold}")
    final_dice = 0

    # 早停計數器
    no_improve_count = 0
    early_stop_patience = 50

    for epoch in range(num_epochs):
        generator.train()
        discriminator.train()

        epoch_g_losses = []
        epoch_d_losses = []
        epoch_perceptual_losses = []

        train_bar = tqdm(
            train_loader, desc=f"[Fold {fold}] Epoch {epoch+1}/{num_epochs}"
        )

        for i, (before, after, _) in enumerate(train_bar):
            before, after = before.to(device), after.to(device)

            # ---- (1) 訓練判別器 ----
            optimizer_d.zero_grad()
            with torch.no_grad():
                fake_after = generator(before)
            real_preds = discriminator(before, after)
            d_real_loss = criterion_gan(real_preds, True)

            fake_preds = discriminator(before, fake_after.detach())
            d_fake_loss = criterion_gan(fake_preds, False)

            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_loss.backward()
            optimizer_d.step()

            # ---- (2) 訓練生成器 ----
            optimizer_g.zero_grad()
            fake_after = generator(before)
            fake_preds = discriminator(before, fake_after)

            # (2.1) GAN Loss
            g_loss_gan = criterion_gan(fake_preds, True)

            # (2.2) L1 Loss + Dice Loss
            g_loss_l1 = criterion_l1(fake_after, after)
            g_loss_dice = criterion_dice(fake_after, after)

            # (2.3) Perceptual Loss
            g_loss_perceptual = criterion_perceptual(fake_after, after)
            epoch_perceptual_losses.append(g_loss_perceptual.item())

            g_loss_contour_dice = criterion_contour_dice(fake_after, after)

            # (2.4) 血管相關損失 - 新增
            g_vessel_loss, vessel_struct_loss, vessel_dens_loss = combined_vessel_loss(
                fake_after, after, vessel_weight=1.0, density_weight=0.5
            )

            # (2.5) 組合總損失 - 修改
            g_loss = (
                g_loss_gan
                + weight_l1 * g_loss_l1
                + weight_dice * g_loss_dice
                + weight_perceptual * g_loss_perceptual
                + weight_contour_dice * g_loss_contour_dice
                + weight_vessel * vessel_struct_loss  # 新增：血管結構損失
                + weight_vessel_density * vessel_dens_loss  # 新增：血管密度損失
            )

            g_loss.backward()
            optimizer_g.step()

            epoch_g_losses.append(g_loss.item())
            epoch_d_losses.append(d_loss.item())

            train_bar.set_postfix(
                {
                    "G_Loss": f"{g_loss.item():.4f}",
                    "D_Loss": f"{d_loss.item():.4f}",
                    "Percept": f"{g_loss_perceptual.item():.4f}",
                }
            )

        # 更新學習率
        scheduler_g.step()
        scheduler_d.step()

        avg_g_loss = np.mean(epoch_g_losses)
        avg_d_loss = np.mean(epoch_d_losses)
        avg_perceptual_loss = np.mean(epoch_perceptual_losses)

        # ---- (3) 驗證 ----
        generator.eval()
        val_individual_results = []
        all_val_before_images = []
        all_val_generated_images = []
        all_val_after_images = []
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc="Validating")
            for before, after, _ in val_bar:
                before, after = before.to(device), after.to(device)
                generated = generator(before)
                
                # 收集影像用於整體血管密度變化計算
                all_val_before_images.append(before)
                all_val_generated_images.append(generated)
                all_val_after_images.append(after)
                
                # 計算每個影像的增強指標
                for j in range(before.size(0)):
                    single_before = before[j:j+1]
                    single_generated = generated[j:j+1]
                    single_after = after[j:j+1]
                    
                    enhanced_metrics = calculate_enhanced_metrics(single_before, single_generated, single_after)
                    val_individual_results.append(enhanced_metrics)

        # 計算整體血管密度變化指標
        all_val_before = torch.cat(all_val_before_images, dim=0)
        all_val_generated = torch.cat(all_val_generated_images, dim=0)
        all_val_after = torch.cat(all_val_after_images, dim=0)

        overall_vessel_metrics = calculate_vessel_density_change(
            all_val_before, all_val_generated, all_val_after
        )
        overall_binary_trend_metrics = calculate_vessel_density_binary_trend_accuracy(
            all_val_before, all_val_generated, all_val_after
        )

        # 計算驗證指標的平均值
        basic_metrics = ["mse", "psnr", "ssim", "dice", "contour_dice"]
        avg_val_metrics = {}
        for metric in basic_metrics:
            values = [r[metric] for r in val_individual_results]
            avg_val_metrics[metric] = np.mean(values)

        # 更新最佳模型選擇標準
        final_dice = avg_val_metrics['dice']
        vessel_corr = overall_vessel_metrics['vessel_density_change_correlation']
        binary_trend_acc = overall_binary_trend_metrics['binary_trend_accuracy']

        # 組合分數：Dice (40%) + 血管密度相關係數 (30%) + 二分類趨勢準確率 (30%)
        dice_weight = 0.4
        correlation_weight = 0.3
        trend_weight = 0.3

        normalized_correlation = (vessel_corr + 1) / 2
        combined_score = (
            dice_weight * final_dice + 
            correlation_weight * normalized_correlation +
            trend_weight * binary_trend_acc
        )

        current_val_metrics = {
            "mse": avg_val_metrics['mse'],
            "psnr": avg_val_metrics['psnr'],
            "ssim": avg_val_metrics['ssim'],
            "dice": final_dice,
            "contour_dice": avg_val_metrics['contour_dice'],
            "vessel_density_correlation": vessel_corr,
            "binary_trend_accuracy": binary_trend_acc,
            "combined_score": combined_score,
        }

        # 只在後 75% 的 epoch 中更新最佳模型
        if epoch >= dice_compare_threshold:
            if combined_score > best_val_score:
                best_val_score = combined_score
                best_val_epoch = epoch + 1
                best_val_model_state = copy.deepcopy(generator.state_dict())
                best_val_optimizer_state = copy.deepcopy(optimizer_g.state_dict())
                best_val_metrics = current_val_metrics
                no_improve_count = 0
                print(
                    f"\n[Fold {fold}] 在 Epoch {epoch+1} 找到新的最佳模型!"
                    f"\n  組合分數: {combined_score:.4f} (Dice: {final_dice:.4f}, 血管相關係數: {vessel_corr:.4f}, 趨勢準確率: {binary_trend_acc:.4f})"
                    f"\n  其他指標 - MSE: {avg_val_metrics['mse']:.4f}, PSNR: {avg_val_metrics['psnr']:.4f}, SSIM: {avg_val_metrics['ssim']:.4f}"
                )
            else:
                no_improve_count += 1

        # 早停機制
        if no_improve_count >= early_stop_patience:
            print(
                f"\n[Fold {fold}] 早停: 組合分數 {early_stop_patience} 個 epoch 未改善"
            )
            break

        # wandb 紀錄
        wandb_log_dict = {
            f"fold_{fold}/epoch": epoch + 1,
            f"fold_{fold}/g_loss": avg_g_loss,
            f"fold_{fold}/d_loss": avg_d_loss,
            f"fold_{fold}/perceptual_loss": avg_perceptual_loss,
            f"fold_{fold}/vessel_struct_loss": vessel_struct_loss.item(),
            f"fold_{fold}/vessel_density_loss": vessel_dens_loss.item(),
            f"fold_{fold}/val_combined_score": combined_score,
            f"fold_{fold}/lr_g": optimizer_g.param_groups[0]["lr"],
            f"fold_{fold}/lr_d": optimizer_d.param_groups[0]["lr"],
        }
        
        # 添加基本驗證指標
        for metric in basic_metrics:
            wandb_log_dict[f"fold_{fold}/val_{metric}"] = avg_val_metrics[metric]
        
        # 添加血管密度變化指標
        wandb_log_dict[f"fold_{fold}/val_vessel_correlation"] = vessel_corr
        
        # 添加二分類趨勢預測指標
        wandb_log_dict[f"fold_{fold}/val_binary_trend_accuracy"] = binary_trend_acc
        wandb_log_dict[f"fold_{fold}/val_increase_accuracy"] = overall_binary_trend_metrics['increase_accuracy']
        wandb_log_dict[f"fold_{fold}/val_decrease_accuracy"] = overall_binary_trend_metrics['decrease_accuracy']
        wandb_log_dict[f"fold_{fold}/val_f1_score_increase"] = overall_binary_trend_metrics['f1_score_increase']

        wandb.log(wandb_log_dict)

        # 每 200 個 epoch 儲存一次權重
        if (epoch + 1) % 200 == 0 and (epoch + 1) >= 400:
            date_str = datetime.now().strftime("%m%d_%H%M")
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f"fold{fold}_checkpoint_epoch_{epoch+1}_dice_{final_dice:.4f}_{date_str}.pth",
            )
            torch.save(generator.state_dict(), checkpoint_path)
            print(
                f"\n[Fold {fold}] 已儲存 Epoch {epoch+1} 的權重檔至: {checkpoint_path}"
            )

        # 每 50 個 epoch 儲存一次樣本
        if (epoch + 1) % 50 == 0:
            print(f"\n[Fold {fold}] 儲存 Epoch {epoch+1} 的樣本...")
            with torch.no_grad():
                sample_batch = next(iter(val_loader))
                sample_before = sample_batch[0][:4].to(device)
                sample_after = sample_batch[1][:4].to(device)
                sample_generated = generator(sample_before)

                # 將所有圖像都轉換為 3 通道
                sample_before = sample_before.repeat(1, 3, 1, 1)
                sample_after = sample_after.repeat(1, 3, 1, 1)
                sample_generated = sample_generated.repeat(1, 3, 1, 1)

                # 做簡單拼接
                sample_images = torch.cat(
                    [sample_before, sample_generated, sample_after], dim=0
                )
                save_path = f"{samples_dir}/fold_{fold}/epoch_{epoch+1}.png"
                save_image(sample_images * 0.5 + 0.5, save_path, nrow=4)
                wandb.log(
                    {
                        f"fold_{fold}/samples": wandb.Image(
                            save_path, caption=f"Fold {fold}, Epoch {epoch+1}"
                        )
                    }
                )

    return best_val_model_state, best_val_score, best_val_epoch


# -------------------------------------------------
# 主函式：使用Pix2Pix架構
# -------------------------------------------------


def main_pix2pix(
    args=None,
    aug_params=None,
    only_save_test=False,
    only_split_data=False,
    data_date="20250622",
    random_state=123,
):
    """
    使用Pix2Pix架構的主訓練函式

    Args:
        args: 訓練參數
        aug_params: 資料增強參數
        only_save_test: 是否只儲存測試集
        only_split_data: 是否只切分資料集但不進行訓練
        data_date: 資料日期
        random_state: 隨機種子
    """

    # 解析命令列參數
    if args is None:
        args = parse_args()

    # 設定默認的資料擴增參數
    if aug_params is None:
        aug_params = {"use_horizontal_flip": True, "use_affine": True}

    exp_date = "20250623"
    epochs = args.epochs

    prefix = "pix2pix_vessel_precision"
    # dataset 路徑設定
    before_dir = f"../../Data/PCV_{data_date}/have_label_dataset_preCC/and_images"
    after_dir = f"../../Data/PCV_{data_date}/ground_truth/SIFT_filled"

    # 建立實驗名稱，包含資料擴增資訊
    aug_info = []
    if aug_params["use_horizontal_flip"]:
        aug_info.append("flip")
    if aug_params["use_affine"]:
        aug_info.append("affine")

    aug_name = "_".join(aug_info) if aug_info else "no_aug"
    exp_name = f"{exp_date}_seed_{random_state}_{prefix}_{args.weight_l1},{args.weight_dice},{args.weight_perceptual},{args.weight_contour},{args.weight_vessel},{args.weight_vessel_density},{epochs},{aug_name}"

    if not only_save_test:
        # 檢查並建立不重複的資料夾路徑
        test_results_path = f"test_results/{exp_name}"
        samples_path = f"samples/{exp_name}"
        checkpoint_path = f"pix2pix_checkpoint/{exp_name}"

        # 如果資料夾已存在，自動加上編號
        test_results_path = get_unique_folder_name(test_results_path)
        samples_path = get_unique_folder_name(samples_path)
        checkpoint_path = get_unique_folder_name(checkpoint_path)

        # 從完整路徑中取得新的 exp_name（用於 wandb）
        exp_name = os.path.basename(test_results_path)

        # 建立所需的資料夾
        for path in [test_results_path, samples_path, checkpoint_path]:
            os.makedirs(path, exist_ok=True)

        print(f"將使用以下資料夾：")
        print(f"測試結果：{test_results_path}")
        print(f"樣本：{samples_path}")
        print(f"權重檔：{checkpoint_path}")

        # 更新wandb配置
        wandb_config = {
            "architecture": f"Pix2Pix + UNet + PatchGAN + Perceptual + DataAug_5 + ContourDice + VesselDensityCorrelation",
            "dataset": f"{data_date}_treatment_dataset",
            "before_dir": before_dir,
            "after_dir": after_dir,
            "epochs": epochs,
            "batch_size": 4,
            "learning_rate": 0.0002,
            "beta1": 0.5,
            "beta2": 0.999,
            "n_folds": 3,
            "random_state": random_state,
            "weight_l1": args.weight_l1,
            "weight_dice": args.weight_dice,
            "weight_perceptual": args.weight_perceptual,
            "weight_contour_dice": args.weight_contour,
            "weight_vessel": args.weight_vessel,
            "weight_vessel_density": args.weight_vessel_density,
            "model_selection": "dice(40%) + vessel_density_correlation(30%) + trend_accuracy(30%)",
            "vessel_density_trend_prediction": True,
        }

        wandb.init(
            project=args.project_name,
            name=exp_name,
            config=wandb_config,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用設備: {device}")

    # 訓練集數據增強
    train_transform = create_augmentation_transform(
        use_horizontal_flip=aug_params["use_horizontal_flip"],
        use_affine=aug_params["use_affine"],
    )

    # 驗證集 & 測試集只做基本處理 (無數據增強)
    val_test_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # 建立基礎資料集，用於獲取索引
    base_dataset = TreatmentDataset(
        before_dir=before_dir,
        after_dir=after_dir,
        transform=None,
    )

    # K-Fold
    k_folds = 3
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_state)
    dataset_size = len(base_dataset)
    indices = list(range(dataset_size))

    best_overall_score = -float("inf")  # 改為使用組合分數
    best_overall_fold = 0
    final_generator_states = {}

    # 用來收集每個 fold 的「整體測試集」各指標，包含血管密度變化指標和趨勢預測準確率
    fold_test_result = {
        "dice": [],
        "mse": [],
        "psnr": [],
        "ssim": [],
        "contour_dice": [],
        "vessel_density_correlation": [],
        "combined_score": [],
        "vessel_density_trend_accuracy": [],
        "increase_trend_accuracy": [],
        "decrease_trend_accuracy": [],
        "stable_trend_accuracy": [],
        # 新增：二分類趨勢預測指標
        "binary_trend_accuracy": [],
        "binary_increase_accuracy": [],
        "binary_decrease_accuracy": [],
        "precision_increase": [],
        "recall_increase": [],
        "f1_score_increase": [],
        "total_significant_samples": [],
        "filtered_stable_samples": [],
        # 新增：形態學指標
        "avg_tortuosity_change_accuracy": [],
        "avg_fractal_change_accuracy": [],
        "avg_before_mean_tortuosity": [],
        "avg_generated_mean_tortuosity": [],
        "avg_gt_mean_tortuosity": [],
        "avg_before_fractal_dimension": [],
        "avg_generated_fractal_dimension": [],
        "avg_gt_fractal_dimension": [],
    }
    for fold, (train_val_idx, test_idx) in enumerate(kf.split(indices), 1):
        print(f"\n{'='*50}")
        print(f"開始 Fold {fold} - 使用 Pix2Pix 架構")
        print(f"模型選擇標準: 組合分數 (Dice 40% + 血管密度相關係數 30% + 趨勢準確率 30%)")
        print(f"{'='*50}")

        if not only_save_test:
            wandb.log({"current_fold": fold})

        # 分割訓練集和驗證集
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.2, random_state=random_state
        )

        # 創建資料集
        if aug_params["use_horizontal_flip"] or aug_params["use_affine"]:
            train_dataset = TreatmentDatasetWithAug(
                before_dir=before_dir,
                after_dir=after_dir,
                transform=train_transform,
                aug_factor=5,
                indices=train_idx,
            )
        else:
            train_dataset = TreatmentDataset(
                before_dir=before_dir,
                after_dir=after_dir,
                transform=train_transform,
            )
            train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)

        val_dataset = TreatmentDataset(
            before_dir=before_dir,
            after_dir=after_dir,
            transform=val_test_transform,
        )

        test_dataset = TreatmentDataset(
            before_dir=before_dir,
            after_dir=after_dir,
            transform=val_test_transform,
        )

        val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)
        test_sampler = torch.utils.data.SubsetRandomSampler(test_idx)

        # 建立 DataLoader
        if aug_params["use_horizontal_flip"] or aug_params["use_affine"]:
            train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        else:
            train_loader = DataLoader(
                train_dataset, batch_size=4, sampler=train_sampler
            )
        val_loader = DataLoader(val_dataset, batch_size=4, sampler=val_sampler)
        test_loader = DataLoader(test_dataset, batch_size=4, sampler=test_sampler)

        print(
            f"資料集大小: 訓練集={len(train_dataset)} 驗證集={len(val_idx)} 測試集={len(test_idx)}"
        )

        if only_save_test:
            save_test_set_images(
                base_dataset=base_dataset,
                test_indices=test_idx,
                before_dir=before_dir,
                after_dir=after_dir,
                save_root=f"../../Data/PCV_{data_date}/test_set/fold_{fold}",
            )
            continue

        # 初始化Pix2Pix模型
        print(f"使用 Pix2Pix 架構 (UNet Generator + PatchGAN Discriminator)...")
        generator = UnetGenerator(
            input_nc=1, output_nc=1, num_downs=8, ngf=64, norm_layer=nn.BatchNorm2d
        ).to(device)
        
        discriminator = NLayerDiscriminator(
            input_nc=2, ndf=64, n_layers=4, norm_layer=nn.BatchNorm2d
        ).to(device)

        # 訓練
        final_state, final_score, best_epoch = train_model(
            generator,
            discriminator,
            train_loader,
            val_loader,
            num_epochs=epochs,
            device=device,
            fold=fold,
            checkpoint_dir=checkpoint_path,
            samples_dir=samples_path,
            weight_l1=args.weight_l1,
            weight_dice=args.weight_dice,
            weight_perceptual=args.weight_perceptual,
            weight_contour_dice=args.weight_contour,
            weight_vessel=args.weight_vessel,
            weight_vessel_density=args.weight_vessel_density,
        )
        final_generator_states[fold] = (final_state, final_score, best_epoch)

        # 測試
        print(f"\n開始評估 Fold {fold} 的測試集效能...")
        generator.load_state_dict(final_state)
        test_result = evaluate_model(
            generator,
            test_loader,
            device,
            fold,
            test_results_path=test_results_path,
        )

        # 檢查 test_result 中是否包含所有必要指標
        if "contour_dice" not in test_result:
            test_result["contour_dice"] = 0.0
        if "vessel_density_change_correlation" not in test_result:
            test_result["vessel_density_change_correlation"] = 0.0
        # 檢查趨勢預測準確率指標
        if "vessel_density_trend_accuracy" not in test_result:
            test_result["vessel_density_trend_accuracy"] = 0.0
        if "increase_trend_accuracy" not in test_result:
            test_result["increase_trend_accuracy"] = 0.0
        if "decrease_trend_accuracy" not in test_result:
            test_result["decrease_trend_accuracy"] = 0.0
        if "stable_trend_accuracy" not in test_result:
            test_result["stable_trend_accuracy"] = 0.0

        # 計算測試集的組合分數
        dice_weight = 0.4
        correlation_weight = 0.3
        trend_weight = 0.3
        normalized_test_correlation = (
            test_result["vessel_density_change_correlation"] + 1
        ) / 2
        test_combined_score = (
            dice_weight * test_result["dice"]
            + correlation_weight * normalized_test_correlation
            + trend_weight * test_result.get("binary_trend_accuracy", 0.0)
        )

        # 將每個指標的結果加入對應的列表
        for metric in ["dice", "mse", "psnr", "ssim", "contour_dice"]:
            fold_test_result[metric].append(test_result[metric])

        # 血管密度變化指標
        fold_test_result["vessel_density_correlation"].append(
            test_result["vessel_density_change_correlation"]
        )
        fold_test_result["combined_score"].append(test_combined_score)

        # 趨勢預測準確率指標
        fold_test_result["vessel_density_trend_accuracy"].append(
            test_result["vessel_density_trend_accuracy"]
        )
        fold_test_result["increase_trend_accuracy"].append(
            test_result["increase_trend_accuracy"]
        )
        fold_test_result["decrease_trend_accuracy"].append(
            test_result["decrease_trend_accuracy"]
        )
        fold_test_result["stable_trend_accuracy"].append(
            test_result["stable_trend_accuracy"]
        )
        fold_test_result["binary_trend_accuracy"].append(
            test_result.get("binary_trend_accuracy", 0.0)
        )
        fold_test_result["binary_increase_accuracy"].append(
            test_result.get("binary_increase_accuracy", 0.0)
        )
        fold_test_result["binary_decrease_accuracy"].append(
            test_result.get("binary_decrease_accuracy", 0.0)
        )
        fold_test_result["precision_increase"].append(
            test_result.get("precision_increase", 0.0)
        )
        fold_test_result["recall_increase"].append(
            test_result.get("recall_increase", 0.0)
        )
        fold_test_result["f1_score_increase"].append(
            test_result.get("f1_score_increase", 0.0)
        )
        fold_test_result["total_significant_samples"].append(
            test_result.get("total_significant_samples", 0)
        )
        fold_test_result["filtered_stable_samples"].append(
            test_result.get("filtered_stable_samples", 0)
        )
        
        # 形態學指標
        fold_test_result["avg_tortuosity_change_accuracy"].append(
            test_result.get("avg_tortuosity_change_accuracy", 0.0)
        )
        fold_test_result["avg_fractal_change_accuracy"].append(
            test_result.get("avg_fractal_change_accuracy", 0.0)
        )
        fold_test_result["avg_before_mean_tortuosity"].append(
            test_result.get("avg_before_mean_tortuosity", 1.0)
        )
        fold_test_result["avg_generated_mean_tortuosity"].append(
            test_result.get("avg_generated_mean_tortuosity", 1.0)
        )
        fold_test_result["avg_gt_mean_tortuosity"].append(
            test_result.get("avg_gt_mean_tortuosity", 1.0)
        )
        fold_test_result["avg_before_fractal_dimension"].append(
            test_result.get("avg_before_fractal_dimension", 1.0)
        )
        fold_test_result["avg_generated_fractal_dimension"].append(
            test_result.get("avg_generated_fractal_dimension", 1.0)
        )
        fold_test_result["avg_gt_fractal_dimension"].append(
            test_result.get("avg_gt_fractal_dimension", 1.0)
        )

        # wandb 記錄
        wandb.log(
            {
                f"fold_{fold}/test_dice": test_result["dice"],
                f"fold_{fold}/test_vessel_correlation": test_result[
                    "vessel_density_change_correlation"
                ],
                f"fold_{fold}/test_combined_score": test_combined_score,
                # 趨勢預測準確率
                f"fold_{fold}/test_vessel_trend_accuracy": test_result[
                    "vessel_density_trend_accuracy"
                ],
                f"fold_{fold}/test_increase_trend_accuracy": test_result[
                    "increase_trend_accuracy"
                ],
                f"fold_{fold}/test_decrease_trend_accuracy": test_result[
                    "decrease_trend_accuracy"
                ],
                f"fold_{fold}/test_stable_trend_accuracy": test_result[
                    "stable_trend_accuracy"
                ],
            }
        )

        print(f"Fold {fold} 測試集結果:")
        print(f"  Dice: {test_result['dice']:.4f}")
        print(
            f"  血管密度相關係數: {test_result['vessel_density_change_correlation']:.4f}"
        )
        print(f"  組合分數: {test_combined_score:.4f}")
        print(
            f"  血管密度變化趨勢預測準確率: {test_result['vessel_density_trend_accuracy']:.4f}"
        )
        print(f"    - 增加趨勢準確率: {test_result['increase_trend_accuracy']:.4f}")
        print(f"    - 減少趨勢準確率: {test_result['decrease_trend_accuracy']:.4f}")
        print(f"    - 穩定趨勢準確率: {test_result['stable_trend_accuracy']:.4f}")

        # 更新最佳（基於組合分數）
        if final_score > best_overall_score:
            best_overall_score = final_score
            best_overall_fold = fold
            best_overall_epoch = best_epoch
            print(
                f"\n[Info] 更新最佳模型! Fold {fold}, Epoch {best_epoch}, 組合分數={best_overall_score:.4f}"
            )

    if not only_save_test:
        # 計算每個指標的平均值和標準差（包含所有指標）
        metrics_stats = {}
        all_metrics = [
            "dice",
            "mse", 
            "psnr",
            "ssim",
            "contour_dice",
            "vessel_density_correlation",
            "combined_score",
            "vessel_density_trend_accuracy",
            "increase_trend_accuracy",
            "decrease_trend_accuracy",
            "stable_trend_accuracy",
            # 新增指標
            "binary_trend_accuracy",
            "binary_increase_accuracy", 
            "binary_decrease_accuracy",
            "precision_increase",
            "recall_increase",
            "f1_score_increase",
            "avg_tortuosity_change_accuracy",
            "avg_fractal_change_accuracy",
            "avg_before_mean_tortuosity",
            "avg_generated_mean_tortuosity",
            "avg_gt_mean_tortuosity",
            "avg_before_fractal_dimension",
            "avg_generated_fractal_dimension",
            "avg_gt_fractal_dimension",
        ]
        for metric in all_metrics:
            avg_value = np.mean(fold_test_result[metric])
            std_value = np.std(fold_test_result[metric])
            metrics_stats[f"avg_{metric}"] = avg_value
            metrics_stats[f"std_{metric}"] = std_value
            print(
                f"\n{metric.upper()} - 平均值: {avg_value:.4f}, 標準差: {std_value:.4f}"
            )

        # 建立完整的 DataFrame（包含所有指標）
        df = pd.DataFrame(
            {
                "fold": list(range(1, k_folds + 1)),
                "test_dice": fold_test_result["dice"],
                "test_mse": fold_test_result["mse"],
                "test_psnr": fold_test_result["psnr"],
                "test_ssim": fold_test_result["ssim"],
                "test_contour_dice": fold_test_result["contour_dice"],
                "test_vessel_correlation": fold_test_result["vessel_density_correlation"],
                "test_combined_score": fold_test_result["combined_score"],
                "test_vessel_trend_accuracy": fold_test_result["vessel_density_trend_accuracy"],
                "test_increase_trend_accuracy": fold_test_result["increase_trend_accuracy"],
                "test_decrease_trend_accuracy": fold_test_result["decrease_trend_accuracy"],
                "test_stable_trend_accuracy": fold_test_result["stable_trend_accuracy"],
                # 新增欄位
                "test_binary_trend_accuracy": fold_test_result["binary_trend_accuracy"],
                "test_binary_increase_accuracy": fold_test_result["binary_increase_accuracy"],
                "test_binary_decrease_accuracy": fold_test_result["binary_decrease_accuracy"],
                "test_precision_increase": fold_test_result["precision_increase"],
                "test_recall_increase": fold_test_result["recall_increase"],
                "test_f1_score_increase": fold_test_result["f1_score_increase"],
                "test_avg_tortuosity_change_accuracy": fold_test_result["avg_tortuosity_change_accuracy"],
                "test_avg_fractal_change_accuracy": fold_test_result["avg_fractal_change_accuracy"],
                "test_avg_before_mean_tortuosity": fold_test_result["avg_before_mean_tortuosity"],
                "test_avg_generated_mean_tortuosity": fold_test_result["avg_generated_mean_tortuosity"],
                "test_avg_gt_mean_tortuosity": fold_test_result["avg_gt_mean_tortuosity"],
                "test_avg_before_fractal_dimension": fold_test_result["avg_before_fractal_dimension"],
                "test_avg_generated_fractal_dimension": fold_test_result["avg_generated_fractal_dimension"],
                "test_avg_gt_fractal_dimension": fold_test_result["avg_gt_fractal_dimension"],
            }
        )
        # 添加平均值行
        avg_row = pd.DataFrame(
            {
                "fold": ["average"],
                "test_dice": [metrics_stats["avg_dice"]],
                "test_mse": [metrics_stats["avg_mse"]],
                "test_psnr": [metrics_stats["avg_psnr"]],
                "test_ssim": [metrics_stats["avg_ssim"]],
                "test_contour_dice": [metrics_stats["avg_contour_dice"]],
                "test_vessel_correlation": [metrics_stats["avg_vessel_density_correlation"]],
                "test_combined_score": [metrics_stats["avg_combined_score"]],
                "test_vessel_trend_accuracy": [metrics_stats["avg_vessel_density_trend_accuracy"]],
                "test_increase_trend_accuracy": [metrics_stats["avg_increase_trend_accuracy"]],
                "test_decrease_trend_accuracy": [metrics_stats["avg_decrease_trend_accuracy"]],
                "test_stable_trend_accuracy": [metrics_stats["avg_stable_trend_accuracy"]],
                # 新增：二分類趨勢預測指標的平均值
                "test_binary_trend_accuracy": [metrics_stats["avg_binary_trend_accuracy"]],
                "test_binary_increase_accuracy": [metrics_stats["avg_binary_increase_accuracy"]],
                "test_binary_decrease_accuracy": [metrics_stats["avg_binary_decrease_accuracy"]],
                "test_precision_increase": [metrics_stats["avg_precision_increase"]],
                "test_recall_increase": [metrics_stats["avg_recall_increase"]],
                "test_f1_score_increase": [metrics_stats["avg_f1_score_increase"]],
                # 新增：形態學指標的平均值
                "test_avg_tortuosity_change_accuracy": [metrics_stats["avg_avg_tortuosity_change_accuracy"]],
                "test_avg_fractal_change_accuracy": [metrics_stats["avg_avg_fractal_change_accuracy"]],
                "test_avg_before_mean_tortuosity": [metrics_stats["avg_avg_before_mean_tortuosity"]],
                "test_avg_generated_mean_tortuosity": [metrics_stats["avg_avg_generated_mean_tortuosity"]],
                "test_avg_gt_mean_tortuosity": [metrics_stats["avg_avg_gt_mean_tortuosity"]],
                "test_avg_before_fractal_dimension": [metrics_stats["avg_avg_before_fractal_dimension"]],
                "test_avg_generated_fractal_dimension": [metrics_stats["avg_avg_generated_fractal_dimension"]],
                "test_avg_gt_fractal_dimension": [metrics_stats["avg_avg_gt_fractal_dimension"]],
            }
        )

        # 添加標準差行
        std_row = pd.DataFrame(
            {
                "fold": ["std"],
                "test_dice": [metrics_stats["std_dice"]],
                "test_mse": [metrics_stats["std_mse"]],
                "test_psnr": [metrics_stats["std_psnr"]],
                "test_ssim": [metrics_stats["std_ssim"]],
                "test_contour_dice": [metrics_stats["std_contour_dice"]],
                "test_vessel_correlation": [metrics_stats["std_vessel_density_correlation"]],
                "test_combined_score": [metrics_stats["std_combined_score"]],
                "test_vessel_trend_accuracy": [metrics_stats["std_vessel_density_trend_accuracy"]],
                "test_increase_trend_accuracy": [metrics_stats["std_increase_trend_accuracy"]],
                "test_decrease_trend_accuracy": [metrics_stats["std_decrease_trend_accuracy"]],
                "test_stable_trend_accuracy": [metrics_stats["std_stable_trend_accuracy"]],
                # 新增：二分類趨勢預測指標的標準差
                "test_binary_trend_accuracy": [metrics_stats["std_binary_trend_accuracy"]],
                "test_binary_increase_accuracy": [metrics_stats["std_binary_increase_accuracy"]],
                "test_binary_decrease_accuracy": [metrics_stats["std_binary_decrease_accuracy"]],
                "test_precision_increase": [metrics_stats["std_precision_increase"]],
                "test_recall_increase": [metrics_stats["std_recall_increase"]],
                "test_f1_score_increase": [metrics_stats["std_f1_score_increase"]],
                # 新增：形態學指標的標準差
                "test_avg_tortuosity_change_accuracy": [metrics_stats["std_avg_tortuosity_change_accuracy"]],
                "test_avg_fractal_change_accuracy": [metrics_stats["std_avg_fractal_change_accuracy"]],
                "test_avg_before_mean_tortuosity": [metrics_stats["std_avg_before_mean_tortuosity"]],
                "test_avg_generated_mean_tortuosity": [metrics_stats["std_avg_generated_mean_tortuosity"]],
                "test_avg_gt_mean_tortuosity": [metrics_stats["std_avg_gt_mean_tortuosity"]],
                "test_avg_before_fractal_dimension": [metrics_stats["std_avg_before_fractal_dimension"]],
                "test_avg_generated_fractal_dimension": [metrics_stats["std_avg_generated_fractal_dimension"]],
                "test_avg_gt_fractal_dimension": [metrics_stats["std_avg_gt_fractal_dimension"]],
            }
        )

        # 合併所有資料
        df = pd.concat([df, avg_row, std_row], ignore_index=True)

        date_str = datetime.now().strftime("%m%d_%H%M")
        csv_path = f"{test_results_path}/fold_test_results_pix2pix_{date_str}.csv"
        df.to_csv(csv_path, index=False)
        print(f"已將所有 fold 的測試結果寫入: {csv_path}")

        # 儲存最佳 fold 模型
        best_model_path = f"{checkpoint_path}/best_fold_{best_overall_fold}_epoch_{best_overall_epoch}_score_{best_overall_score:.4f}.pth"
        torch.save(final_generator_states[best_overall_fold][0], best_model_path)

        print(f"\n全部訓練完成!")
        print(
            f"最佳模型來自 Fold {best_overall_fold}，Epoch {best_overall_epoch}，組合分數={best_overall_score:.4f}"
        )
        print(f"最佳模型已儲存: {best_model_path}")

        # 最終 wandb 記錄
        wandb.log(
            {
            "best_model_path": best_model_path,
            "best_fold": best_overall_fold,
            "best_overall_score": best_overall_score,
            # 基本指標
            "avg_test_dice(3_folds)": metrics_stats["avg_dice"],
            "std_test_dice(3_folds)": metrics_stats["std_dice"],
            "avg_test_mse(3_folds)": metrics_stats["avg_mse"],
            "std_test_mse(3_folds)": metrics_stats["std_mse"],
            "avg_test_psnr(3_folds)": metrics_stats["avg_psnr"],
            "std_test_psnr(3_folds)": metrics_stats["std_psnr"],
            "avg_test_ssim(3_folds)": metrics_stats["avg_ssim"],
            "std_test_ssim(3_folds)": metrics_stats["std_ssim"],
            "avg_test_contour_dice(3_folds)": metrics_stats["avg_contour_dice"],
            "std_test_contour_dice(3_folds)": metrics_stats["std_contour_dice"],
            # 血管密度變化相關指標
            "avg_vessel_density_correlation(3_folds)": metrics_stats["avg_vessel_density_correlation"],
            "std_vessel_density_correlation(3_folds)": metrics_stats["std_vessel_density_correlation"],
            "avg_combined_score(3_folds)": metrics_stats["avg_combined_score"],
            "std_combined_score(3_folds)": metrics_stats["std_combined_score"],
            # 三分類趨勢預測準確率指標
            "avg_vessel_trend_accuracy(3_folds)": metrics_stats["avg_vessel_density_trend_accuracy"],
            "std_vessel_trend_accuracy(3_folds)": metrics_stats["std_vessel_density_trend_accuracy"],
            "avg_increase_trend_accuracy(3_folds)": metrics_stats["avg_increase_trend_accuracy"],
            "std_increase_trend_accuracy(3_folds)": metrics_stats["std_increase_trend_accuracy"],
            "avg_decrease_trend_accuracy(3_folds)": metrics_stats["avg_decrease_trend_accuracy"],
            "std_decrease_trend_accuracy(3_folds)": metrics_stats["std_decrease_trend_accuracy"],
            "avg_stable_trend_accuracy(3_folds)": metrics_stats["avg_stable_trend_accuracy"],
            "std_stable_trend_accuracy(3_folds)": metrics_stats["std_stable_trend_accuracy"],
            # 新增：二分類趨勢預測準確率指標
            "avg_binary_trend_accuracy(3_folds)": metrics_stats["avg_binary_trend_accuracy"],
            "std_binary_trend_accuracy(3_folds)": metrics_stats["std_binary_trend_accuracy"],
            "avg_binary_increase_accuracy(3_folds)": metrics_stats["avg_binary_increase_accuracy"],
            "std_binary_increase_accuracy(3_folds)": metrics_stats["std_binary_increase_accuracy"],
            "avg_binary_decrease_accuracy(3_folds)": metrics_stats["avg_binary_decrease_accuracy"],
            "std_binary_decrease_accuracy(3_folds)": metrics_stats["std_binary_decrease_accuracy"],
            "avg_precision_increase(3_folds)": metrics_stats["avg_precision_increase"],
            "std_precision_increase(3_folds)": metrics_stats["std_precision_increase"],
            "avg_recall_increase(3_folds)": metrics_stats["avg_recall_increase"],
            "std_recall_increase(3_folds)": metrics_stats["std_recall_increase"],
            "avg_f1_score_increase(3_folds)": metrics_stats["avg_f1_score_increase"],
            "std_f1_score_increase(3_folds)": metrics_stats["std_f1_score_increase"],
            # 新增：形態學指標
            "avg_tortuosity_change_accuracy(3_folds)": metrics_stats["avg_avg_tortuosity_change_accuracy"],
            "std_tortuosity_change_accuracy(3_folds)": metrics_stats["std_avg_tortuosity_change_accuracy"],
            "avg_fractal_change_accuracy(3_folds)": metrics_stats["avg_avg_fractal_change_accuracy"],
            "std_fractal_change_accuracy(3_folds)": metrics_stats["std_avg_fractal_change_accuracy"],
            "avg_before_mean_tortuosity(3_folds)": metrics_stats["avg_avg_before_mean_tortuosity"],
            "std_before_mean_tortuosity(3_folds)": metrics_stats["std_avg_before_mean_tortuosity"],
            "avg_generated_mean_tortuosity(3_folds)": metrics_stats["avg_avg_generated_mean_tortuosity"],
            "std_generated_mean_tortuosity(3_folds)": metrics_stats["std_avg_generated_mean_tortuosity"],
            "avg_gt_mean_tortuosity(3_folds)": metrics_stats["avg_avg_gt_mean_tortuosity"],
            "std_gt_mean_tortuosity(3_folds)": metrics_stats["std_avg_gt_mean_tortuosity"],
            "avg_before_fractal_dimension(3_folds)": metrics_stats["avg_avg_before_fractal_dimension"],
            "std_before_fractal_dimension(3_folds)": metrics_stats["std_avg_before_fractal_dimension"],
            "avg_generated_fractal_dimension(3_folds)": metrics_stats["avg_avg_generated_fractal_dimension"],
            "std_generated_fractal_dimension(3_folds)": metrics_stats["std_avg_generated_fractal_dimension"],
            "avg_gt_fractal_dimension(3_folds)": metrics_stats["avg_avg_gt_fractal_dimension"],
            "std_gt_fractal_dimension(3_folds)": metrics_stats["std_avg_gt_fractal_dimension"],
            }
        )

        wandb.finish()
        return metrics_stats
    return None


# -------------------------------------------------
# 快速啟動函式
# -------------------------------------------------


def run_pix2pix_model():
    """運行Pix2Pix模型的快速啟動函式"""
    print("使用 Pix2Pix 架構 (UNet Generator + PatchGAN Discriminator)...")
    return main_pix2pix()


if __name__ == "__main__":
    # 使用Pix2Pix架構
    run_pix2pix_model()
    
    # 或直接調用主函式
    # main_pix2pix(data_date="20250622", random_state=123)