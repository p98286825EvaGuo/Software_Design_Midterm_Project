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
from collections import deque
import math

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
# 預訓練相關類別
# -------------------------------------------------


class EncoderDecoderWithPretrain(nn.Module):
    """基於預訓練編碼器的生成器"""

    def __init__(self, encoder_name="resnet34", input_nc=1, output_nc=1, ngf=64):
        super().__init__()

        # 選擇預訓練編碼器
        if encoder_name == "resnet50":
            backbone = models.resnet50(pretrained=True)
            self.encoder_channels = [64, 256, 512, 1024, 2048]
        elif encoder_name == "resnet34":
            backbone = models.resnet34(pretrained=True)
            self.encoder_channels = [64, 64, 128, 256, 512]
        else:
            raise ValueError(f"不支援的編碼器: {encoder_name}")

        # 修改第一層以接受單通道輸入
        original_conv1 = backbone.conv1
        backbone.conv1 = nn.Conv2d(
            input_nc,
            original_conv1.out_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        # 如果是單通道輸入，平均預訓練權重
        if input_nc == 1:
            backbone.conv1.weight.data = original_conv1.weight.data.mean(
                dim=1, keepdim=True
            )

        # 提取編碼器層
        self.encoder1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.encoder2 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.encoder3 = backbone.layer2
        self.encoder4 = backbone.layer3
        self.encoder5 = backbone.layer4

        # 解碼器 - U-Net風格的跳躍連接
        self.decoder_channels = [512, 256, 128, 64, 32]

        # 建立解碼器層
        self.decoder5 = self._make_decoder_layer(
            self.encoder_channels[4], self.decoder_channels[0]
        )
        self.decoder4 = self._make_decoder_layer(
            self.decoder_channels[0] + self.encoder_channels[3],
            self.decoder_channels[1],
        )
        self.decoder3 = self._make_decoder_layer(
            self.decoder_channels[1] + self.encoder_channels[2],
            self.decoder_channels[2],
        )
        self.decoder2 = self._make_decoder_layer(
            self.decoder_channels[2] + self.encoder_channels[1],
            self.decoder_channels[3],
        )
        self.decoder1 = self._make_decoder_layer(
            self.decoder_channels[3] + self.encoder_channels[0],
            self.decoder_channels[4],
        )

        # 最終輸出層
        self.final_conv = nn.Conv2d(
            self.decoder_channels[4], output_nc, kernel_size=3, padding=1
        )
        self.final_activation = nn.Tanh()

        # 初始化解碼器權重
        self._initialize_decoder_weights()

    def _make_decoder_layer(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(True),
        )

    def _initialize_decoder_weights(self):
        """初始化解碼器權重"""
        for m in [
            self.decoder5,
            self.decoder4,
            self.decoder3,
            self.decoder2,
            self.decoder1,
            self.final_conv,
        ]:
            if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 編碼器前向傳播，保存中間特徵
        e1 = self.encoder1(x)  # [B, 64, H/2, W/2]
        e2 = self.encoder2(e1)  # [B, 64/256, H/4, W/4]
        e3 = self.encoder3(e2)  # [B, 128/512, H/8, W/8]
        e4 = self.encoder4(e3)  # [B, 256/1024, H/16, W/16]
        e5 = self.encoder5(e4)  # [B, 512/2048, H/32, W/32]

        # 解碼器前向傳播，使用跳躍連接
        d5 = self.decoder5(e5)  # [B, 512, H/16, W/16]
        d4 = self.decoder4(torch.cat([d5, e4], dim=1))  # [B, 256, H/8, W/8]
        d3 = self.decoder3(torch.cat([d4, e3], dim=1))  # [B, 128, H/4, W/4]
        d2 = self.decoder2(torch.cat([d3, e2], dim=1))  # [B, 64, H/2, W/2]
        d1 = self.decoder1(torch.cat([d2, e1], dim=1))  # [B, 32, H, W]

        # 最終輸出
        output = self.final_activation(self.final_conv(d1))
        return output


class GlobalGeneratorWithPretrain(nn.Module):
    """改進的GlobalGenerator，支援載入預訓練權重"""

    def __init__(
        self,
        input_nc=1,
        output_nc=1,
        ngf=64,
        n_downsampling=2,
        n_blocks=9,
        norm_layer=nn.InstanceNorm2d,
        pretrain_path=None,
    ):
        super(GlobalGeneratorWithPretrain, self).__init__()
        activation = nn.ReLU(True)

        # 1) 7x7 Conv
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            norm_layer(ngf),
            activation,
        ]

        # 2) 下採樣
        for i in range(n_downsampling):
            mult = 2**i
            model += [
                nn.Conv2d(
                    ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1
                ),
                norm_layer(ngf * mult * 2),
                activation,
            ]

        # 3) ResNet Blocks - 需要先定義ResnetBlock
        mult = 2**n_downsampling
        for i in range(n_blocks):
            model += [ResnetBlock(ngf * mult, norm_layer=norm_layer)]

        # 4) 上採樣
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [
                nn.ConvTranspose2d(
                    ngf * mult,
                    int(ngf * mult / 2),
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                ),
                norm_layer(int(ngf * mult / 2)),
                activation,
            ]

        # 5) 輸出層
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

        # 載入預訓練權重
        if pretrain_path:
            self.load_pretrained_weights(pretrain_path)

    def load_pretrained_weights(self, pretrain_path):
        """載入預訓練權重並適配到當前模型"""
        print(f"正在載入預訓練權重: {pretrain_path}")

        try:
            pretrained_dict = torch.load(pretrain_path, map_location="cpu")
            model_dict = self.state_dict()

            # 過濾不匹配的鍵值
            pretrained_dict = {
                k: v
                for k, v in pretrained_dict.items()
                if k in model_dict and model_dict[k].shape == v.shape
            }

            # 更新模型權重
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)

            print(f"成功載入 {len(pretrained_dict)} 個預訓練參數")
            print("未載入的層:", set(model_dict.keys()) - set(pretrained_dict.keys()))

        except Exception as e:
            print(f"載入預訓練權重時發生錯誤: {e}")
            print("將使用隨機初始化的權重")

    def forward(self, input):
        return self.model(input)


class ProgressiveUnfreezingTrainer:
    """漸進式解凍訓練器"""

    def __init__(self, model, total_epochs):
        self.model = model
        self.total_epochs = total_epochs
        self.unfreeze_schedule = self._create_unfreeze_schedule()

    def _create_unfreeze_schedule(self):
        """創建漸進式解凍時間表"""
        schedule = {}
        # 前30%的epoch凍結編碼器
        schedule[0] = "freeze_encoder"
        # 接下來30%解凍後面幾層
        schedule[int(self.total_epochs * 0.3)] = "unfreeze_partial"
        # 最後40%解凍所有層
        schedule[int(self.total_epochs * 0.6)] = "unfreeze_all"
        return schedule

    def update_freezing_strategy(self, epoch):
        """根據當前epoch更新凍結策略"""
        strategy = None
        for epoch_threshold in sorted(self.unfreeze_schedule.keys(), reverse=True):
            if epoch >= epoch_threshold:
                strategy = self.unfreeze_schedule[epoch_threshold]
                break

        if strategy == "freeze_encoder":
            # 凍結編碼器層
            for name, param in self.model.named_parameters():
                if "encoder" in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        elif strategy == "unfreeze_partial":
            # 解凍部分編碼器層
            for name, param in self.model.named_parameters():
                if "encoder1" in name or "encoder2" in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        elif strategy == "unfreeze_all":
            # 解凍所有層
            for param in self.model.parameters():
                param.requires_grad = True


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
# Generator 類別
# -------------------------------------------------


class ResnetBlock(nn.Module):
    """pix2pixHD 使用的殘差塊"""

    def __init__(self, dim, norm_layer=nn.InstanceNorm2d):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, norm_layer)

    def build_conv_block(self, dim, norm_layer):
        conv_block = []
        conv_block += [
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            norm_layer(dim),
            nn.ReLU(True),
        ]
        conv_block += [
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            norm_layer(dim),
        ]
        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out


class GlobalGenerator(nn.Module):
    """
    原始的 pix2pixHD Global Generator:
    - 7x7 conv
    - 2 次下採樣 (strided conv)
    - 若干個 ResnetBlock (預設 9 個)
    - 2 次上採樣 (轉置卷積)
    - 輸出 7x7 conv + Tanh
    """

    def __init__(
        self,
        input_nc=1,
        output_nc=1,
        ngf=64,
        n_downsampling=2,
        n_blocks=9,
        norm_layer=nn.InstanceNorm2d,
    ):
        super(GlobalGenerator, self).__init__()
        activation = nn.ReLU(True)

        # 1) 7x7 Conv
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            norm_layer(ngf),
            activation,
        ]

        # 2) 下採樣
        for i in range(n_downsampling):
            mult = 2**i
            model += [
                nn.Conv2d(
                    ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1
                ),
                norm_layer(ngf * mult * 2),
                activation,
            ]

        # 3) ResNet Blocks
        mult = 2**n_downsampling
        for i in range(n_blocks):
            model += [ResnetBlock(ngf * mult, norm_layer=norm_layer)]

        # 4) 上採樣
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [
                nn.ConvTranspose2d(
                    ngf * mult,
                    int(ngf * mult / 2),
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                ),
                norm_layer(int(ngf * mult / 2)),
                activation,
            ]

        # 5) 輸出層
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        return self.model(input)


# -------------------------------------------------
# Discriminator 類別
# -------------------------------------------------


class NLayerDiscriminator(nn.Module):
    """
    單一尺度的 PatchGAN 判別器 (pix2pixHD)
    """

    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.InstanceNorm2d):
        super(NLayerDiscriminator, self).__init__()
        kw = 4
        padw = 1
        self.model = nn.ModuleList()  # 使用 ModuleList 方便擷取中間層

        # Layer 0
        self.model.append(
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw)
        )
        self.model.append(nn.LeakyReLU(0.2, True))

        nf_mult = 1
        nf_mult_prev = 1
        # Layer 1 ~ n_layers-1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            self.model.append(
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=kw,
                    stride=2,
                    padding=padw,
                )
            )
            self.model.append(norm_layer(ndf * nf_mult))
            self.model.append(nn.LeakyReLU(0.2, True))

        # 最後一層 stride=1
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        self.model.append(
            nn.Conv2d(
                ndf * nf_mult_prev,
                ndf * nf_mult,
                kernel_size=kw,
                stride=1,
                padding=padw,
            )
        )
        self.model.append(norm_layer(ndf * nf_mult))
        self.model.append(nn.LeakyReLU(0.2, True))

        # output 1 channel
        self.model.append(
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)
        )

    def forward(self, x):
        """標準 forward，回傳最終輸出"""
        for layer in self.model:
            x = layer(x)
        return x

    def forward_with_features(self, x):
        """
        回傳整個 forward 過程中的每層特徵 (for Feature Matching Loss)
        包含最後輸出的 logit (最末一層)
        """
        feats = []
        for layer in self.model:
            x = layer(x)
            feats.append(x)
        return feats


class MultiScaleDiscriminator(nn.Module):
    """
    多尺度判別器 (多個 NLayerDiscriminator)
    forward: 回傳各尺度的最終輸出
    forward_features: 回傳各尺度的「多層特徵」以供 Feature Matching Loss
    """

    def __init__(
        self,
        input_nc,
        ndf=64,
        n_layers=3,
        n_discriminators=2,
        norm_layer=nn.InstanceNorm2d,
    ):
        super(MultiScaleDiscriminator, self).__init__()
        self.n_discriminators = n_discriminators
        self.discriminators = nn.ModuleList()

        for i in range(n_discriminators):
            netD = NLayerDiscriminator(
                input_nc=input_nc, ndf=ndf, n_layers=n_layers, norm_layer=norm_layer
            )
            self.discriminators.append(netD)

        self.downsample = nn.AvgPool2d(
            kernel_size=3, stride=2, padding=[1, 1], count_include_pad=False
        )

    def forward(self, before, after):
        """
        多尺度 forward, 回傳各個尺度的最終輸出 (list of patch logits)
        """
        x = torch.cat((before, after), dim=1)
        result = []
        for i in range(self.n_discriminators):
            out = self.discriminators[i](x)
            result.append(out)
            if i != self.n_discriminators - 1:
                x = self.downsample(x)
        return result

    def forward_features(self, before, after):
        """
        回傳各尺度的多層特徵 (list of list),
        其中 list[i] 表示第 i 個判別器的多層特徵
        """
        x = torch.cat((before, after), dim=1)
        feats_all = []
        for i in range(self.n_discriminators):
            feats_i = self.discriminators[i].forward_with_features(x)
            feats_all.append(feats_i)
            if i != self.n_discriminators - 1:
                x = self.downsample(x)
        return feats_all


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
    計算血管密度變化趨勢的三分類準確率（增加/減少/不變）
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

    # 計算趨勢預測準確率（三分類：趨勢一致 vs 趨勢不一致）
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


def calculate_vessel_density_binary_trend_accuracy(
    before_images, generated_images, ground_truth_images, threshold=0.5
):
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


def create_split_dataset_folders(data_date="20250622", random_state=123, k_folds=3):
    """
    切分資料集並儲存到指定的資料夾結構中 (3-fold版本)

    Args:
        data_date (str): 資料日期
        random_state (int): 隨機種子
        k_folds (int): K-fold交叉驗證的折數 (建議為3)

    Returns:
        tuple: (split_summary_df, detailed_split_df)
    """
    # 原始資料路徑
    before_dir = f"../../Data/PCV_{data_date}/have_label_dataset_preCC/and_images"
    after_dir = f"../../Data/PCV_{data_date}/ground_truth/SIFT_filled"

    # 輸出根目錄
    output_root = f"../../Data/PCV_{data_date}/random_seed_{random_state}"

    print(f"開始處理資料集切分 (3-fold版本)...")
    print(f"治療前影像路徑: {before_dir}")
    print(f"治療後影像路徑: {after_dir}")
    print(f"輸出根目錄: {output_root}")
    print(f"K-fold數量: {k_folds}")
    print(f"隨機種子: {random_state}")

    # 檢查原始資料路徑是否存在
    if not os.path.exists(before_dir):
        raise FileNotFoundError(f"治療前影像路徑不存在: {before_dir}")
    if not os.path.exists(after_dir):
        raise FileNotFoundError(f"治療後影像路徑不存在: {after_dir}")

    # 建立基礎資料集
    base_dataset = TreatmentDataset(
        before_dir=before_dir,
        after_dir=after_dir,
        transform=None,
    )

    dataset_size = len(base_dataset)
    print(f"總共找到 {dataset_size} 對影像")
    
    # 預估每個fold的資料分布
    test_size_per_fold = dataset_size // k_folds
    remaining_after_test = dataset_size - test_size_per_fold
    val_size_per_fold = int(remaining_after_test * 0.2)  # 20% of train_val as validation
    train_size_per_fold = remaining_after_test - val_size_per_fold
    
    print(f"預估每個fold的資料分布:")
    print(f"  訓練集: 約 {train_size_per_fold} 筆")
    print(f"  驗證集: 約 {val_size_per_fold} 筆")
    print(f"  測試集: 約 {test_size_per_fold} 筆")

    # 建立K-Fold分割器
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_state)
    indices = list(range(dataset_size))

    # 記錄每個fold的分割結果
    split_summary = {
        "fold": [],
        "train_size": [],
        "val_size": [],
        "test_size": [],
        "train_indices": [],
        "val_indices": [],
        "test_indices": [],
    }

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(indices), 1):
        print(f"\n{'='*50}")
        print(f"處理 Fold {fold}")
        print(f"{'='*50}")

        # 分割訓練集和驗證集 (從train_val中分出20%作為驗證集)
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.2, random_state=random_state
        )

        print(f"實際資料集大小:")
        print(f"  訓練集: {len(train_idx)} 筆 ({len(train_idx)/dataset_size*100:.1f}%)")
        print(f"  驗證集: {len(val_idx)} 筆 ({len(val_idx)/dataset_size*100:.1f}%)")
        print(f"  測試集: {len(test_idx)} 筆 ({len(test_idx)/dataset_size*100:.1f}%)")

        # 記錄分割資訊
        split_summary["fold"].append(fold)
        split_summary["train_size"].append(len(train_idx))
        split_summary["val_size"].append(len(val_idx))
        split_summary["test_size"].append(len(test_idx))
        split_summary["train_indices"].append(train_idx.tolist())
        split_summary["val_indices"].append(val_idx.tolist())
        split_summary["test_indices"].append(test_idx.tolist())

        # 建立fold資料夾結構
        fold_root = os.path.join(output_root, f"fold_{fold}")

        # 建立子資料夾
        subsets = ["training", "validation", "test"]
        image_types = ["preCC", "ground_truth"]

        for subset in subsets:
            for img_type in image_types:
                folder_path = os.path.join(fold_root, subset, img_type)
                os.makedirs(folder_path, exist_ok=True)

        # 定義各個資料集的索引
        subset_indices = {
            "training": train_idx,
            "validation": val_idx,
            "test": test_idx,
        }

        # 複製影像到對應資料夾
        for subset_name, indices in subset_indices.items():
            print(f"  複製 {subset_name} 資料 ({len(indices)} 張影像)...")

            precc_dest = os.path.join(fold_root, subset_name, "preCC")
            gt_dest = os.path.join(fold_root, subset_name, "ground_truth")

            for idx in tqdm(indices, desc=f"    {subset_name}"):
                image_pair = base_dataset[idx]

                # 複製治療前影像 (preCC)
                src_before = image_pair["before"]
                dst_before = os.path.join(precc_dest, image_pair["filename"])
                shutil.copy2(src_before, dst_before)

                # 複製治療後影像 (ground_truth)
                src_after = image_pair["after"]
                dst_after = os.path.join(gt_dest, image_pair["filename"])
                shutil.copy2(src_after, dst_after)

        print(f"  Fold {fold} 完成!")

        # 驗證複製結果
        for subset in subsets:
            precc_count = len(os.listdir(os.path.join(fold_root, subset, "preCC")))
            gt_count = len(os.listdir(os.path.join(fold_root, subset, "ground_truth")))
            expected_count = len(subset_indices[subset])

            if precc_count != expected_count or gt_count != expected_count:
                print(
                    f"    警告: {subset} 資料夾影像數量不符! 預期={expected_count}, preCC={precc_count}, GT={gt_count}"
                )
            else:
                print(f"    ✓ {subset}: {expected_count} 張影像複製成功")

    # 儲存分割資訊
    split_info_df = pd.DataFrame(split_summary)
    split_info_path = os.path.join(output_root, "split_summary.csv")
    split_info_df.to_csv(split_info_path, index=False)

    # 儲存詳細的索引資訊（展開版本）
    detailed_split_info = []
    for fold in range(1, k_folds + 1):
        fold_data = split_info_df[split_info_df["fold"] == fold].iloc[0]

        # 訓練集
        for idx in fold_data["train_indices"]:
            image_pair = base_dataset[idx]
            detailed_split_info.append(
                {
                    "fold": fold,
                    "subset": "training",
                    "index": idx,
                    "filename": image_pair["filename"],
                    "before_path": image_pair["before"],
                    "after_path": image_pair["after"],
                }
            )

        # 驗證集
        for idx in fold_data["val_indices"]:
            image_pair = base_dataset[idx]
            detailed_split_info.append(
                {
                    "fold": fold,
                    "subset": "validation",
                    "index": idx,
                    "filename": image_pair["filename"],
                    "before_path": image_pair["before"],
                    "after_path": image_pair["after"],
                }
            )

        # 測試集
        for idx in fold_data["test_indices"]:
            image_pair = base_dataset[idx]
            detailed_split_info.append(
                {
                    "fold": fold,
                    "subset": "test",
                    "index": idx,
                    "filename": image_pair["filename"],
                    "before_path": image_pair["before"],
                    "after_path": image_pair["after"],
                }
            )

    detailed_df = pd.DataFrame(detailed_split_info)
    detailed_split_path = os.path.join(output_root, "detailed_split_info.csv")
    detailed_df.to_csv(detailed_split_path, index=False)

    print(f"\n{'='*60}")
    print(f"3-fold資料集切分完成!")
    print(f"{'='*60}")
    print(f"輸出根目錄: {output_root}")
    print(f"分割摘要已儲存至: {split_info_path}")
    print(f"詳細分割資訊已儲存至: {detailed_split_path}")

    # 打印摘要統計
    print(f"\n摘要統計:")
    print(f"  總影像數: {dataset_size}")
    print(f"  Fold數量: {k_folds}")
    print(f"  隨機種子: {random_state}")

    total_train = total_val = total_test = 0
    for fold in range(1, k_folds + 1):
        fold_data = split_info_df[split_info_df["fold"] == fold].iloc[0]
        train_size = fold_data['train_size']
        val_size = fold_data['val_size']
        test_size = fold_data['test_size']
        
        total_train += train_size
        total_val += val_size
        total_test += test_size
        
        print(f"  Fold {fold}: 訓練={train_size}, 驗證={val_size}, 測試={test_size}")
    
    # 計算平均值
    avg_train = total_train / k_folds
    avg_val = total_val / k_folds
    avg_test = total_test / k_folds
    
    print(f"\n平均每個fold:")
    print(f"  訓練集: {avg_train:.1f} 筆")
    print(f"  驗證集: {avg_val:.1f} 筆")
    print(f"  測試集: {avg_test:.1f} 筆")

    # 驗證資料夾結構
    print(f"\n資料夾結構驗證:")
    for fold in range(1, k_folds + 1):
        fold_root = os.path.join(output_root, f"fold_{fold}")
        print(f"  Fold {fold}:")
        for subset in ["training", "validation", "test"]:
            for img_type in ["preCC", "ground_truth"]:
                folder_path = os.path.join(fold_root, subset, img_type)
                if os.path.exists(folder_path):
                    count = len(os.listdir(folder_path))
                    print(f"    {subset}/{img_type}: {count} 張影像")
                else:
                    print(f"    {subset}/{img_type}: ❌ 資料夾不存在!")

    return split_info_df, detailed_df


def verify_split_integrity(data_date="20250622", random_state=123, k_folds=3):
    """
    驗證切分後的資料集完整性

    Args:
        data_date (str): 資料日期
        random_state (int): 隨機種子
        k_folds (int): K-fold交叉驗證的折數

    Returns:
        bool: 完整性驗證結果
    """
    output_root = f"../../Data/PCV_{data_date}/random_seed_{random_state}"

    print(f"驗證資料集切分完整性...")
    print(f"檢查路徑: {output_root}")

    # 讀取分割摘要
    split_info_path = os.path.join(output_root, "split_summary.csv")
    if not os.path.exists(split_info_path):
        print(f"錯誤: 找不到分割摘要檔案 {split_info_path}")
        return False

    split_df = pd.read_csv(split_info_path)

    all_indices = set()
    integrity_check = True

    for fold in range(1, k_folds + 1):
        fold_data = split_df[split_df["fold"] == fold].iloc[0]

        # 檢查索引重疊
        train_indices = eval(fold_data["train_indices"])
        val_indices = eval(fold_data["val_indices"])
        test_indices = eval(fold_data["test_indices"])

        fold_all_indices = set(train_indices + val_indices + test_indices)

        # 檢查fold內是否有重疊
        if len(fold_all_indices) != (
            len(train_indices) + len(val_indices) + len(test_indices)
        ):
            print(f"錯誤: Fold {fold} 內部有重疊的索引!")
            integrity_check = False

        # 收集所有索引
        all_indices.update(fold_all_indices)

        # 檢查資料夾和檔案
        fold_root = os.path.join(output_root, f"fold_{fold}")
        for subset, indices in [
            ("training", train_indices),
            ("validation", val_indices),
            ("test", test_indices),
        ]:
            for img_type in ["preCC", "ground_truth"]:
                folder_path = os.path.join(fold_root, subset, img_type)
                if os.path.exists(folder_path):
                    actual_count = len(os.listdir(folder_path))
                    expected_count = len(indices)
                    if actual_count != expected_count:
                        print(
                            f"錯誤: Fold {fold} {subset}/{img_type} 檔案數量不符! 預期={expected_count}, 實際={actual_count}"
                        )
                        integrity_check = False
                else:
                    print(f"錯誤: Fold {fold} {subset}/{img_type} 資料夾不存在!")
                    integrity_check = False

    # 檢查是否所有索引都被包含且沒有遺漏
    original_dataset_size = len(all_indices)
    print(f"索引範圍檢查: 0-{max(all_indices)} (總共 {original_dataset_size} 個)")

    if integrity_check:
        print("✅ 資料集切分完整性驗證通過!")
    else:
        print("❌ 資料集切分完整性驗證失敗!")

    return integrity_check


# 輸入參數
def parse_args(
    weight_l1=100.0,
    weight_dice=15.0,
    weight_perceptual=10.0,
    weight_contour=10.0,
    weight_vessel=15.0,  # 新增：血管結構損失權重
    weight_vessel_density=200.0,  # 新增：血管密度損失權重
    epochs=400,
    project_name="pix2pixHD_FM_SIFT",
):
    """解析命令列參數"""
    parser = argparse.ArgumentParser(description="pix2pixHD 訓練程式")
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
# 損失函數 (GANLoss, DiceLoss) + Feature Matching Loss
# -------------------------------------------------


class GANLoss(nn.Module):
    """GAN 損失函數，支援多尺度判別器"""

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
        # prediction 可能是多尺度輸出 (list) 或單一輸出
        if isinstance(prediction, list):
            loss = 0
            for pred_i in prediction:
                target_tensor = self.get_target_tensor(pred_i, target_is_real)
                loss += self.loss(pred_i, target_tensor)
            return loss / len(prediction)
        else:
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


def feature_matching_loss(real_features, fake_features, criterion=nn.L1Loss()):
    """
    特徵匹配損失

    Args:
        real_features: 真實圖像的多層特徵 (list of list)
        fake_features: 生成圖像的多層特徵 (list of list)
        criterion: 損失函數，預設為 L1Loss

    Returns:
        單一標量損失值 (平均 L1)
    """
    loss = 0.0
    n_layers_total = 0
    for i in range(len(real_features)):  # 對每個判別器
        for j in range(len(real_features[i])):  # 該判別器的所有層
            loss += criterion(fake_features[i][j], real_features[i][j])
            n_layers_total += 1
    # 取平均
    loss = loss / n_layers_total
    return loss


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

# 新增: 定義 Uncertainty-based Loss 加權類別
class ImprovedUncertaintyLoss(nn.Module):
    """
    改進版的不確定性加權損失
    基於 Kendall et al. 的多任務學習中的不確定性權重理論
    
    特點:
    1. 動態初始化 - 根據初始損失值自動設定合理的初始權重
    2. 權重正則化 - 防止單一損失項主導訓練過程
    3. 漸進式訓練 - 從固定權重逐漸過渡到自適應權重
    4. 詳細的日誌追蹤 - 追蹤權重變化過程
    """
    def __init__(
        self, 
        loss_types=None,
        initial_values=None,
        fixed_epochs=0,
        regularize=False,
        reg_strength=0.1,
        clamp_min=-10.0,
        clamp_max=10.0
    ):
        """
        初始化不確定性損失模組
        
        Args:
            loss_types (list): 損失類型列表，例如 ['l1', 'dice', 'perceptual']
            initial_values (dict): 各損失類型的初始權重值, e.g. {'l1': 10.0, 'dice': 5.0}
            fixed_epochs (int): 在開始自適應權重前固定權重的訓練週期數
            regularize (bool): 是否使用權重正則化
            reg_strength (float): 正則化強度
            clamp_min (float): log_sigma的最小值
            clamp_max (float): log_sigma的最大值
        """
        super(ImprovedUncertaintyLoss, self).__init__()
        
        if loss_types is None:
            loss_types = ['l1', 'dice', 'perceptual', 'contour', 'vessel', 'vessel_density']
        
        self.loss_types = loss_types
        self.fixed_epochs = fixed_epochs
        self.current_epoch = 0
        self.regularize = regularize
        self.reg_strength = reg_strength
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        
        # 將初始權重值轉換為log_sigma值
        # 關係: weight = exp(-2 * log_sigma)
        # 因此 log_sigma = -0.5 * log(weight)
        self.log_sigmas = nn.ParameterDict()
        self.initial_weights = {}
        
        for loss_type in loss_types:
            if initial_values and loss_type in initial_values and initial_values[loss_type] > 0:
                init_weight = initial_values[loss_type]
                init_log_sigma = -0.5 * math.log(init_weight)
                self.initial_weights[loss_type] = init_weight
            else:
                init_log_sigma = 0.0  # 預設為權重1.0
                self.initial_weights[loss_type] = 1.0
                
            self.log_sigmas[loss_type] = nn.Parameter(torch.tensor(init_log_sigma, dtype=torch.float32))
        
        self.last_weights = {k: self.initial_weights[k] for k in loss_types}
        self.initialized = False
        self.tracking_stats = {
            'weights': {k: [] for k in loss_types},
            'log_sigmas': {k: [] for k in loss_types},
            'losses': {k: [] for k in loss_types}
        }
    
    def initialize_from_losses(self, loss_dict, scale_factor=1.0):
        """
        從實際損失值初始化權重
        這可以幫助不同量級的損失初始時獲得相似的重要性
        
        Args:
            loss_dict (dict): 包含各種損失值的字典
            scale_factor (float): 用於調整初始權重的比例因子
        """
        if self.initialized:
            return
            
        with torch.no_grad():
            # 計算所有損失的平均值
            loss_values = [v.item() if isinstance(v, torch.Tensor) else v for v in loss_dict.values()]
            mean_loss = np.mean(loss_values) if loss_values else 1.0
            
            for loss_type in self.loss_types:
                if loss_type in loss_dict:
                    loss_val = loss_dict[loss_type].item() if isinstance(loss_dict[loss_type], torch.Tensor) else loss_dict[loss_type]
                    if loss_val > 0:
                        # 設置權重使所有損失項初始貢獻相似
                        # 較小的損失項得到較大的權重
                        weight = mean_loss / loss_val * scale_factor
                        log_sigma = -0.5 * math.log(weight)
                        self.log_sigmas[loss_type].data.fill_(log_sigma)
                        self.initial_weights[loss_type] = weight
                        self.last_weights[loss_type] = weight

        self.initialized = True
    
    def update_epoch(self):
        """增加當前 epoch 計數"""
        self.current_epoch += 1
    
    def get_weight_stats(self):
        """取得當前權重的統計資訊"""
        stats = {}
        for loss_type in self.loss_types:
            if loss_type in self.log_sigmas:
                log_sigma = self.log_sigmas[loss_type].item()
                weight = math.exp(-2 * log_sigma)
                stats[f'weight_{loss_type}'] = weight
                stats[f'log_sigma_{loss_type}'] = log_sigma
        return stats
        
    def forward(self, losses, current_epoch=None, loss_reduction='sum'):
        """
        計算加權綜合損失
        
        Args:
            losses (dict): 損失值字典 {loss_type: loss_value}
            current_epoch (int): 當前訓練週期 (可選)
            loss_reduction (str): 損失匯總方式，'sum' 或 'mean'
            
        Returns:
            total_loss (Tensor): 加權總損失
        """
        if current_epoch is not None:
            self.current_epoch = current_epoch
        
        # 如果尚未初始化並且使用自動初始化，則初始化權重
        if not self.initialized:
            self.initialize_from_losses(losses)
            
        # 計算是否處於固定權重階段
        use_fixed_weights = self.current_epoch < self.fixed_epochs
        
        # 收集此批次的損失統計
        for loss_type, loss_val in losses.items():
            if loss_type in self.tracking_stats['losses']:
                if isinstance(loss_val, torch.Tensor):
                    self.tracking_stats['losses'][loss_type].append(loss_val.item())
                else:
                    self.tracking_stats['losses'][loss_type].append(loss_val)
        
        total_loss = 0.0
        weights_used = {}
        
        for loss_type in self.loss_types:
            if loss_type in losses and losses[loss_type] is not None:
                if use_fixed_weights:
                    # 固定權重階段使用初始權重
                    weight = self.initial_weights[loss_type]
                    log_sigma = -0.5 * math.log(weight)
                else:
                    # 自適應權重階段
                    log_sigma = torch.clamp(
                        self.log_sigmas[loss_type], 
                        min=self.clamp_min, 
                        max=self.clamp_max
                    )
                    weight = torch.exp(-2.0 * log_sigma)
                
                # 記錄使用的權重 (用於追蹤)
                weights_used[loss_type] = weight.item() if isinstance(weight, torch.Tensor) else weight
                
                # 加權損失
                weighted_loss = weight * losses[loss_type]
                
                # 歐式為優化目標添加log_sigma項
                if not use_fixed_weights:
                    weighted_loss = weighted_loss + log_sigma
                
                total_loss = total_loss + weighted_loss
                
                # 記錄權重變化
                if loss_type in self.tracking_stats['weights']:
                    w_val = weight.item() if isinstance(weight, torch.Tensor) else weight
                    self.tracking_stats['weights'][loss_type].append(w_val)
                    
                if loss_type in self.tracking_stats['log_sigmas'] and not use_fixed_weights:
                    ls_val = log_sigma.item() if isinstance(log_sigma, torch.Tensor) else log_sigma
                    self.tracking_stats['log_sigmas'][loss_type].append(ls_val)
                    
        # 加入權重正則化項
        if self.regularize and not use_fixed_weights:
            reg_loss = 0.0
            for loss_type in self.loss_types:
                if loss_type in self.log_sigmas:
                    # 對大幅度權重變化進行懲罰
                    reg_loss = reg_loss + torch.square(
                        torch.exp(-2.0 * self.log_sigmas[loss_type]) - 
                        self.initial_weights[loss_type]
                    )
            total_loss = total_loss + self.reg_strength * reg_loss

        # 更新 last_weights
        self.last_weights = weights_used
        
        return total_loss if loss_reduction == 'sum' else total_loss / len(losses)
    
    def plot_weight_history(self, figsize=(10, 6)):
        """繪製權重歷史變化圖表"""
        try:
            import matplotlib.pyplot as plt
            
            weights_history = self.tracking_stats['weights']
            loss_types = list(weights_history.keys())
            
            plt.figure(figsize=figsize)
            for loss_type in loss_types:
                if weights_history[loss_type]:
                    plt.plot(weights_history[loss_type], label=f'{loss_type}')
            
            plt.xlabel('Iteration')
            plt.ylabel('Weight')
            plt.title('Loss Weights Evolution')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.yscale('log')  # 使用對數尺度更容易觀察權重變化
            
            return plt
        except ImportError:
            print("需要安裝 matplotlib 以繪製圖表")
            return None
        except Exception as e:
            print(f"繪製圖表時發生錯誤: {e}")
            return None
        
# -------------------------------------------------
# 動態權重調整器
# -------------------------------------------------

class DynamicLossWeightAdjuster:
    """
    動態損失權重調整器
    
    根據各損失項的實際貢獻比例，自動調整權重以達到目標貢獻比例
    """
    
    def __init__(self, target_contributions, update_frequency=50, learning_rate=0.1):
        """
        初始化動態權重調整器
        
        Args:
            target_contributions (dict): 目標貢獻比例，例如 {'dice': 20.0, 'vessel': 30.0}
            update_frequency (int): 權重更新頻率（每N個batch更新一次）
            learning_rate (float): 權重更新的學習率
        """
        self.target_contributions = target_contributions
        self.update_frequency = update_frequency
        self.learning_rate = learning_rate
        
        # 初始化權重（從1.0開始）
        self.current_weights = {key: 1.0 for key in target_contributions.keys()}
        
        # 損失歷史記錄
        self.loss_history = {key: [] for key in target_contributions.keys()}
        
        # 統計資訊
        self.batch_count = 0
        self.update_count = 0
        
    def record_losses(self, loss_components):
        """
        記錄當前batch的損失值
        
        Args:
            loss_components (dict): 各項損失值
        """
        self.batch_count += 1
        
        for key, loss_value in loss_components.items():
            if key in self.loss_history:
                # 將tensor轉換為float
                if hasattr(loss_value, 'item'):
                    self.loss_history[key].append(loss_value.item())
                else:
                    self.loss_history[key].append(float(loss_value))
    
    def update_weights(self):
        """
        根據累積的損失歷史更新權重
        
        Returns:
            bool: 是否進行了權重更新
        """
        if self.batch_count % self.update_frequency != 0:
            return False
        
        # 檢查是否有足夠的歷史資料
        min_history_length = min(len(history) for history in self.loss_history.values())
        if min_history_length < self.update_frequency:
            return False
        
        # 計算最近N個batch的平均損失
        recent_losses = {}
        for key in self.target_contributions.keys():
            recent_values = self.loss_history[key][-self.update_frequency:]
            recent_losses[key] = np.mean(recent_values)
        
        # 計算當前貢獻比例
        total_weighted_loss = sum(
            self.current_weights[key] * recent_losses[key] 
            for key in recent_losses.keys()
        )
        
        if total_weighted_loss <= 1e-8:
            return False
        
        current_contributions = {}
        for key in recent_losses.keys():
            weighted_loss = self.current_weights[key] * recent_losses[key]
            current_contributions[key] = (weighted_loss / total_weighted_loss) * 100.0
        
        # 計算權重調整
        for key in self.current_weights.keys():
            target_percent = self.target_contributions[key]
            current_percent = current_contributions.get(key, 0.0)
            
            # 計算調整因子
            if current_percent > 1e-6:
                adjustment_factor = target_percent / current_percent
                # 使用學習率平滑調整
                new_weight = self.current_weights[key] * (
                    1.0 + self.learning_rate * (adjustment_factor - 1.0)
                )
                # 限制權重範圍
                self.current_weights[key] = max(0.01, min(10.0, new_weight))
        
        self.update_count += 1
        return True
    
    def get_current_weights(self):
        """
        獲取當前權重
        
        Returns:
            dict: 當前權重字典
        """
        return self.current_weights.copy()
    
    def get_contribution_analysis(self):
        """
        獲取貢獻比例分析
        
        Returns:
            dict or None: 分析結果，如果歷史資料不足則返回None
        """
        if not self.loss_history or self.batch_count < self.update_frequency:
            return None
        
        # 計算最近的平均損失
        recent_losses = {}
        for key in self.target_contributions.keys():
            if len(self.loss_history[key]) >= self.update_frequency:
                recent_values = self.loss_history[key][-self.update_frequency:]
                recent_losses[key] = np.mean(recent_values)
            else:
                recent_losses[key] = 0.0
        
        # 計算當前貢獻比例
        total_weighted_loss = sum(
            self.current_weights[key] * recent_losses[key] 
            for key in recent_losses.keys()
        )
        
        if total_weighted_loss <= 1e-8:
            return None
        
        current_contributions = {}
        for key in recent_losses.keys():
            weighted_loss = self.current_weights[key] * recent_losses[key]
            current_contributions[key] = (weighted_loss / total_weighted_loss) * 100.0
        
        return {
            'target_contributions': self.target_contributions.copy(),
            'current_contributions': current_contributions,
            'current_weights': self.current_weights.copy(),
            'recent_losses': recent_losses,
            'total_weighted_loss': total_weighted_loss
        }
    
    def log_to_wandb(self, prefix="dynamic_weights"):
        """
        將權重資訊記錄到wandb
        
        Args:
            prefix (str): wandb記錄的前綴
        """
        try:
            import wandb
            
            # 記錄當前權重
            for key, weight in self.current_weights.items():
                wandb.log({f"{prefix}/weight_{key}": weight})
            
            # 記錄貢獻比例分析
            analysis = self.get_contribution_analysis()
            if analysis:
                for key in self.target_contributions.keys():
                    target_contrib = analysis['target_contributions'][key]
                    current_contrib = analysis['current_contributions'].get(key, 0.0)
                    
                    wandb.log({
                        f"{prefix}/target_contrib_{key}": target_contrib,
                        f"{prefix}/current_contrib_{key}": current_contrib,
                        f"{prefix}/contrib_diff_{key}": abs(target_contrib - current_contrib)
                    })
        except ImportError:
            pass  # wandb not available
    
    def format_percentages(self, percentages_dict):
        """
        格式化百分比字典為可讀字串
        
        Args:
            percentages_dict (dict): 百分比字典
            
        Returns:
            str: 格式化後的字串
        """
        return {k: f"{v:.1f}%" for k, v in percentages_dict.items()}
    
    def reset_history(self):
        """重置損失歷史記錄"""
        self.loss_history = {key: [] for key in self.target_contributions.keys()}
        self.batch_count = 0
    
    def get_statistics(self):
        """
        獲取統計資訊
        
        Returns:
            dict: 統計資訊
        """
        return {
            'batch_count': self.batch_count,
            'update_count': self.update_count,
            'update_frequency': self.update_frequency,
            'learning_rate': self.learning_rate,
            'history_lengths': {key: len(history) for key, history in self.loss_history.items()}
        }
# -------------------------------------------------
# 訓練函式：支援預訓練和漸進式解凍
# -------------------------------------------------

def train_model_with_pretrain(
    generator,
    discriminator,
    train_loader,
    val_loader,
    num_epochs,
    device,
    fold,
    checkpoint_dir,
    samples_dir,
    weight_l1=100.0,
    weight_dice=75.0,
    weight_perceptual=2.0,
    weight_contour_dice=75.0,
    weight_vessel=25.0,
    weight_vessel_density=600.0,
    use_progressive_unfreezing=False,
    pretrain_config=None,
    # 修改：使用 Uncertainty weighting 參數
    use_uncertainty_weighting=True,  # 使用不確定性權重調整
    fixed_epochs=10,  # 前幾個 epoch 使用固定權重
    regularize=True,  # 是否使用權重正則化
    reg_strength=0.05,  # 正則化強度
    save_plot=True,  # 是否保存權重變化圖表
):
    """
    支援不確定性權重調整的模型訓練函式
    
    Args:
        use_uncertainty_weighting (bool): 是否使用不確定性權重調整（預設True）
        fixed_epochs (int): 前幾個 epoch 使用固定權重
        regularize (bool): 是否使用權重正則化
        reg_strength (float): 正則化強度
        save_plot (bool): 是否保存權重變化圖表
        其他參數保持原有含義...
    """
    
    # 如果使用不確定性權重調整
    if use_uncertainty_weighting:
        print(f"使用不確定性權重調整 (Uncertainty Weighting)")
        
        # 初始化不確定性損失模組
        uncertainty_loss = ImprovedUncertaintyLoss(
            loss_types=['l1', 'dice', 'perceptual', 'contour', 'vessel', 'vessel_density'],
            initial_values={
                'l1': weight_l1,
                'dice': weight_dice,
                'perceptual': weight_perceptual,
                'contour': weight_contour_dice,
                'vessel': weight_vessel,
                'vessel_density': weight_vessel_density
            },
            fixed_epochs=fixed_epochs,
            regularize=regularize,
            reg_strength=reg_strength
        ).to(device)
    else:
        print("使用固定權重")
        uncertainty_loss = None

    best_val_score = -float("inf")
    best_val_epoch = 0
    best_val_model_state = None
    best_val_optimizer_state = None
    best_val_metrics = None
    dice_compare_threshold = int(num_epochs * 0.75)

    # 初始化損失函數
    criterion_gan = GANLoss().to(device)
    criterion_l1 = nn.L1Loss()
    criterion_dice = DiceLoss().to(device)
    criterion_fm = nn.L1Loss()
    criterion_perceptual = PerceptualLoss(device=device).to(device)
    criterion_contour_dice = ContourDiceLoss().to(device)

    # 損失權重
    lambda_fm = 10.0
    lambda_gan = 1.0
    lambda_l1 = 100.0

    # 定義優化器，包含不確定性損失的參數
    if use_uncertainty_weighting:
        generator_params = list(generator.parameters())
        uncertainty_params = list(uncertainty_loss.parameters())
        
        if pretrain_config and "encoder_decoder" in str(type(generator)):
            encoder_params = []
            decoder_params = []

            for name, param in generator.named_parameters():
                if "encoder" in name:
                    encoder_params.append(param)
                else:
                    decoder_params.append(param)

            optimizer_g = optim.Adam(
                [
                    {
                        "params": encoder_params,
                        "lr": pretrain_config.get("encoder_lr", 0.00005),
                    },
                    {
                        "params": decoder_params,
                        "lr": pretrain_config.get("decoder_lr", 0.0002),
                    },
                    {
                        "params": uncertainty_params,
                        "lr": 0.0001,
                    }
                ],
                betas=(0.5, 0.999),
            )
        else:
            optimizer_g = optim.Adam(
                generator_params + uncertainty_params,
                lr=0.0001, 
                betas=(0.5, 0.999)
            )
    else:
        if pretrain_config and "encoder_decoder" in str(type(generator)):
            encoder_params = []
            decoder_params = []

            for name, param in generator.named_parameters():
                if "encoder" in name:
                    encoder_params.append(param)
                else:
                    decoder_params.append(param)

            optimizer_g = optim.Adam(
                [
                    {
                        "params": encoder_params,
                        "lr": pretrain_config.get("encoder_lr", 0.00005),
                    },
                    {
                        "params": decoder_params,
                        "lr": pretrain_config.get("decoder_lr", 0.0002),
                    },
                ],
                betas=(0.5, 0.999),
            )
        else:
            optimizer_g = optim.Adam(generator.parameters(), lr=0.0001, betas=(0.5, 0.999))

    optimizer_d = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    # 學習率調度器
    scheduler_g = optim.lr_scheduler.MultiStepLR(
        optimizer_g, milestones=[100, 200], gamma=0.5
    )
    scheduler_d = optim.lr_scheduler.MultiStepLR(
        optimizer_d, milestones=[100, 200], gamma=0.5
    )

    # 初始化漸進式解凍訓練器
    progressive_trainer = None
    if use_progressive_unfreezing and hasattr(generator, "encoder1"):
        progressive_trainer = ProgressiveUnfreezingTrainer(generator, num_epochs)

    os.makedirs(f"{samples_dir}/fold_{fold}", exist_ok=True)

    print(f"\n開始訓練 Fold {fold}")
    final_dice = 0

    # 早停計數器
    no_improve_count = 0
    early_stop_patience = 50

    for epoch in range(num_epochs):
        # 更新凍結策略
        if use_uncertainty_weighting and uncertainty_loss:
            uncertainty_loss.update_epoch()
        if progressive_trainer:
            progressive_trainer.update_freezing_strategy(epoch)

            # 每10個epoch打印凍結狀態
            if epoch % 10 == 0:
                frozen_params = sum(
                    1 for p in generator.parameters() if not p.requires_grad
                )
                total_params = sum(1 for p in generator.parameters())
                print(f"Epoch {epoch}: {frozen_params}/{total_params} 參數被凍結")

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

            # (2.1) 計算各項損失組件
            g_loss_gan = criterion_gan(fake_preds, True)
            g_loss_l1 = criterion_l1(fake_after, after)

            # Feature Matching Loss
            real_feats = discriminator.forward_features(before, after)
            fake_feats = discriminator.forward_features(before, fake_after)
            fm_loss = feature_matching_loss(
                real_feats, fake_feats, criterion=criterion_fm
            )

            # 各項損失計算
            g_loss_dice = criterion_dice(fake_after, after)
            g_loss_perceptual = criterion_perceptual(fake_after, after)
            g_loss_contour_dice = criterion_contour_dice(fake_after, after)

            # 血管相關損失
            g_vessel_loss, vessel_struct_loss, vessel_dens_loss = combined_vessel_loss(
                fake_after, after, vessel_weight=1.0, density_weight=0.5
            )

            epoch_perceptual_losses.append(g_loss_perceptual.item())

            # (2.2) 根據是否使用不確定性權重調整來計算總損失
            if use_uncertainty_weighting:
                # 使用不確定性權重調整
                loss_dict = {
                    'l1': g_loss_l1,
                    'dice': g_loss_dice,
                    'perceptual': g_loss_perceptual,
                    'contour': g_loss_contour_dice,
                    'vessel': vessel_struct_loss,
                    'vessel_density': vessel_dens_loss,
                }
                
                # 從損失字典計算不確定性加權總損失
                uncertainty_weighted_loss = uncertainty_loss(
                    loss_dict, 
                    current_epoch=epoch
                )
                
                # 組合最終損失 (GAN 損失 + 特徵匹配損失 + 不確定性加權損失)
                g_loss = g_loss_gan + lambda_fm * fm_loss + uncertainty_weighted_loss
                
                # 獲取當前權重統計
                weight_stats = uncertainty_loss.get_weight_stats()
                
                # 設置進度條顯示資訊
                train_bar.set_postfix(
                    {
                        "G_Loss": f"{g_loss.item():.4f}",
                        "D_Loss": f"{d_loss.item():.4f}",
                        "W_dice": f"{weight_stats.get('weight_dice', 0):.2f}",
                        "W_vessel": f"{weight_stats.get('weight_vessel', 0):.2f}",
                    }
                )
            else:
                # 使用固定權重（原始方法）
                g_loss = (
                    lambda_gan * g_loss_gan
                    + lambda_l1 * g_loss_l1
                    + weight_dice * g_loss_dice
                    + lambda_fm * fm_loss
                    + weight_perceptual * g_loss_perceptual
                    + weight_contour_dice * g_loss_contour_dice
                    + weight_vessel * vessel_struct_loss
                    + weight_vessel_density * vessel_dens_loss
                )
                
                train_bar.set_postfix(
                    {
                        "G_Loss": f"{g_loss.item():.4f}",
                        "D_Loss": f"{d_loss.item():.4f}",
                        "Percept": f"{g_loss_perceptual.item():.4f}",
                    }
                )
            print("=" * 50)

            g_loss.backward()
            optimizer_g.step()

            epoch_g_losses.append(g_loss.item())
            epoch_d_losses.append(d_loss.item())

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

        if use_uncertainty_weighting and uncertainty_loss:
            weight_stats = uncertainty_loss.get_weight_stats()
            for key, value in weight_stats.items():
                wandb_log_dict[f"fold_{fold}/uncertainty_{key}"] = value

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

    # 訓練結束後，保存權重變化圖（僅在使用不確定性權重時）
    if use_uncertainty_weighting and uncertainty_loss and save_plot:
        try:
            plt = uncertainty_loss.plot_weight_history(figsize=(10, 6))
            if plt:
                weights_plot_path = f"{samples_dir}/fold_{fold}/weights_evolution.png"
                plt.savefig(weights_plot_path)
                print(f"已保存權重演化圖: {weights_plot_path}")
                wandb.log({f"fold_{fold}/weights_evolution": wandb.Image(weights_plot_path)})
                plt.close()
        except Exception as e:
            print(f"繪製權重變化圖失敗: {e}")
        
        # 輸出最終權重統計
        print(f"\n=== Fold {fold} 訓練完成 - 不確定性權重統計 ===")
        final_weight_stats = uncertainty_loss.get_weight_stats()
        print("最終權重:")
        for loss_type in uncertainty_loss.loss_types:
            weight = final_weight_stats.get(f'weight_{loss_type}', 0.0)
            log_sigma = final_weight_stats.get(f'log_sigma_{loss_type}', 0.0)
            print(f"  {loss_type}: weight={weight:.4f}, log_sigma={log_sigma:.4f}")

    return best_val_model_state, best_val_score, best_val_epoch


def main_with_pretrain(
    args=None,
    aug_params=None,
    pretrain_config=None,
    only_save_test=False,
    only_split_data=False,
    data_date="20250622",
    random_state=123,
    use_uncertainty_weighting=True,  # 預設啟用不確定性權重調整
    fixed_epochs=10,
    regularize=True,
    reg_strength=0.05,
):
    # 如果只是切分資料集
    if only_split_data:
        print("=" * 60)
        print("只進行資料集切分，不進行模型訓練")
        print("=" * 60)

        try:
            split_summary, detailed_info = create_split_dataset_folders(
                data_date=data_date, random_state=random_state, k_folds=3
            )

            # 驗證完整性
            verify_split_integrity(
                data_date=data_date, random_state=random_state, k_folds=3
            )

            print("\n✅ 資料集切分和驗證完成!")
            return split_summary, detailed_info

        except Exception as e:
            print(f"❌ 資料集切分過程中發生錯誤: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    # 解析命令列參數
    if args is None:
        args = parse_args()

    # 設定默認的資料擴增參數
    if aug_params is None:
        aug_params = {"use_horizontal_flip": True, "use_affine": True}

    # 設定默認的預訓練配置
    if pretrain_config is None:
        pretrain_config = {
            "type": "encoder_decoder",
            "encoder_name": "resnet34",
            "use_progressive_unfreezing": True,
            "encoder_lr": 0.00005,
            "decoder_lr": 0.0002,
        }

    exp_date = "20250627"
    epochs = args.epochs

    # 根據是否使用動態權重決定前綴
    # 根據是否使用不確定性權重決定前綴
    if use_uncertainty_weighting:
        prefix = "uncertainty_weighting"
        param_str = f"fixed{fixed_epochs}_reg{1 if regularize else 0}_str{reg_strength}"
        print(f"使用不確定性權重調整 - 固定權重期數: {fixed_epochs}, 正則化: {regularize}")
    else:
        prefix = "fixed_weights"
        param_str = f"l1_{args.weight_l1}_dice_{args.weight_dice}_percept_{args.weight_perceptual}_contour_{args.weight_contour}_vessel_{args.weight_vessel}_vesseldens_{args.weight_vessel_density}"
        print("使用固定權重")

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
    exp_name = f"{exp_date}_seed_{random_state}_{prefix}_{param_str}_{epochs}_{aug_name}"

    if not only_save_test:
        # 檢查並建立不重複的資料夾路徑
        test_results_path = f"test_results/{exp_name}"
        samples_path = f"samples/{exp_name}"
        checkpoint_path = f"pix2pixHD_checkpoint/{exp_name}"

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
            "architecture": f"pix2pixHD + FeatureMatching + Perceptual + DataAug_5 + ContourDice + Pretrain_{pretrain_config['type']} + VesselDensityCorrelation",
            "dataset": f"{data_date}_treatment_dataset",
            "before_dir": before_dir,
            "after_dir": after_dir,
            "epochs": epochs,
            "batch_size": 4,
            "learning_rate": 0.0001,
            "beta1": 0.5,
            "beta2": 0.999,
            "n_folds": 3,
            "random_state": random_state,
            "pretrain_type": pretrain_config["type"],
            "use_progressive_unfreezing": pretrain_config.get("use_progressive_unfreezing", False),
            "model_selection": "dice(40%) + vessel_density_correlation(30%) + binary_trend_accuracy(30%)",
            "vessel_density_trend_prediction": True,
            "use_uncertainty_weighting": use_uncertainty_weighting,
        }

        # 添加權重相關配置
        # 添加權重相關配置
        if use_uncertainty_weighting:
            wandb_config.update({
                "uncertainty_weighting": True,
                "fixed_epochs": fixed_epochs,
                "regularize": regularize,
                "reg_strength": reg_strength,
                "weight_clamp_min": -10.0,
                "weight_clamp_max": 10.0,
            })
        else:
            wandb_config.update({
                "uncertainty_weighting": False,
                "weight_l1": args.weight_l1,
                "weight_dice": args.weight_dice,
                "weight_perceptual": args.weight_perceptual,
                "weight_contour_dice": args.weight_contour,
                "weight_vessel": args.weight_vessel,
                "weight_vessel_density": args.weight_vessel_density,
            })
        # 添加預訓練特定配置
        if pretrain_config["type"] == "encoder_decoder":
            wandb_config.update({
                "pretrain_encoder": pretrain_config["encoder_name"],
                "encoder_lr": pretrain_config.get("encoder_lr", 0.00005),
                "decoder_lr": pretrain_config.get("decoder_lr", 0.0002),
            })
        elif pretrain_config["type"] == "pretrained_weights":
            wandb_config.update({
                "pretrain_path": pretrain_config.get("pretrain_path", "N/A"),
            })

        project_name = "pix2pixHD_uncertainty_weighting" if use_uncertainty_weighting else args.project_name
        wandb.init(
            project=project_name,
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

    best_overall_score = -float("inf")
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
        if use_uncertainty_weighting:
            print(f"開始 Fold {fold} - 使用不確定性權重調整")
            print(f"固定權重期數: {fixed_epochs}, 正則化: {regularize}, 正則化強度: {reg_strength}")
        else:
            print(f"開始 Fold {fold} - 使用固定權重")
            print(f"權重設定: L1={args.weight_l1}, Dice={args.weight_dice}, Perceptual={args.weight_perceptual}, Contour={args.weight_contour}, Vessel={args.weight_vessel}, VesselDensity={args.weight_vessel_density}")
        print(f"模型選擇標準: 組合分數 (Dice 40% + 血管密度相關係數 30% + 二分類趨勢準確率 30%)")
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

        # 根據預訓練配置初始化生成器
        if pretrain_config["type"] == "encoder_decoder":
            print(f"使用 {pretrain_config['encoder_name']} 編碼器-解碼器架構...")
            generator = EncoderDecoderWithPretrain(
                encoder_name=pretrain_config["encoder_name"],
                input_nc=1,
                output_nc=1,
                ngf=64,
            ).to(device)
        elif pretrain_config["type"] == "pretrained_weights":
            print(f"載入預訓練權重: {pretrain_config.get('pretrain_path', 'N/A')}...")
            generator = GlobalGeneratorWithPretrain(
                input_nc=1,
                output_nc=1,
                ngf=64,
                n_downsampling=2,
                n_blocks=9,
                norm_layer=nn.InstanceNorm2d,
                pretrain_path=pretrain_config.get("pretrain_path"),
            ).to(device)
        else:
            print("使用原始 pix2pixHD 架構...")
            generator = GlobalGenerator(
                input_nc=1,
                output_nc=1,
                ngf=64,
                n_downsampling=2,
                n_blocks=9,
                norm_layer=nn.InstanceNorm2d,
            ).to(device)

        # 初始化判別器（保持不變）
        discriminator = MultiScaleDiscriminator(
            input_nc=2,
            ndf=64,
            n_layers=3,
            n_discriminators=2,
            norm_layer=nn.InstanceNorm2d,
        ).to(device)

        # 訓練
        final_state, final_score, best_epoch = train_model_with_pretrain(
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
                    use_progressive_unfreezing=pretrain_config.get("use_progressive_unfreezing", False),
                    pretrain_config=pretrain_config,
                    use_uncertainty_weighting=use_uncertainty_weighting,
                    fixed_epochs=fixed_epochs,
                    regularize=regularize,
                    reg_strength=reg_strength,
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
                f"fold_{fold}/test_binary_trend_accuracy": test_result.get("binary_trend_accuracy", 0.0),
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
        print(f"  二分類趨勢準確率: {test_result.get('binary_trend_accuracy', 0.0):.4f}")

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
                "test_vessel_density_correlation": fold_test_result["vessel_density_correlation"],
                "test_combined_score": fold_test_result["combined_score"],
                "test_vessel_density_trend_accuracy": fold_test_result["vessel_density_trend_accuracy"],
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
                **{f"test_{k}": [metrics_stats[f"avg_{k}"]] for k in all_metrics}
            }
        )

        # 添加標準差行
        std_row = pd.DataFrame(
            {
                "fold": ["std"],
                **{f"test_{k}": [metrics_stats[f"std_{k}"]] for k in all_metrics}
            }
        )

        # 合併所有資料
        df = pd.concat([df, avg_row, std_row], ignore_index=True)

        date_str = datetime.now().strftime("%m%d_%H%M")
        if use_uncertainty_weighting:
            csv_path = f"{test_results_path}/fold_test_results_uncertainty_weighting_{date_str}.csv"
        else:
            csv_path = f"{test_results_path}/fold_test_results_fixed_weights_{date_str}.csv"
        df.to_csv(csv_path, index=False)
        print(f"已將所有 fold 的測試結果寫入: {csv_path}")

        # 儲存最佳 fold 模型
        best_model_path = f"{checkpoint_path}/best_fold_{best_overall_fold}_epoch_{best_overall_epoch}_score_{best_overall_score:.4f}.pth"
        torch.save(final_generator_states[best_overall_fold][0], best_model_path)

        print(f"\n全部訓練完成!")
        if use_uncertainty_weighting:
            print(f"使用 uncertainty_weighting")
        else:
            print("使用固定權重")
        print(
            f"最佳模型來自 Fold {best_overall_fold}，Epoch {best_overall_epoch}，組合分數={best_overall_score:.4f}"
        )
        print(f"最佳模型已儲存: {best_model_path}")

        # 最終 wandb 記錄
        wandb_final_log = {
            "best_model_path": best_model_path,
            "best_fold": best_overall_fold,
            "best_overall_score": best_overall_score,
        }
        
        # 添加所有指標的平均值和標準差
        for metric in all_metrics:
            wandb_final_log[f"avg_test_{metric}(3_folds)"] = metrics_stats[f"avg_{metric}"]
            wandb_final_log[f"std_test_{metric}(3_folds)"] = metrics_stats[f"std_{metric}"]

        wandb.log(wandb_final_log)

        wandb.finish()
        return metrics_stats
    return None


def run_with_fixed_weights():
    """使用固定權重進行訓練（覆蓋版本）"""
    args = parse_args(
        weight_l1=100.0,
        weight_dice=0.0,
        weight_perceptual=10.0,
        weight_contour=10.0,
        weight_vessel=50.0,
        weight_vessel_density=25.0,
        epochs=400,
        project_name="pix2pixHD_fixed_weights",
    )
    
    pretrain_config = {
        "type": "encoder_decoder",
        "encoder_name": "resnet34",
        "use_progressive_unfreezing": True,
        "encoder_lr": 0.00005,
        "decoder_lr": 0.0002,
    }
    
    print("=" * 60)
    print("開始使用固定權重訓練")
    print(f"權重設定:")
    print(f"- L1: {args.weight_l1}")
    print(f"- Dice: {args.weight_dice}")
    print(f"- Perceptual: {args.weight_perceptual}")
    print(f"- Contour: {args.weight_contour}")
    print(f"- Vessel: {args.weight_vessel}")
    print(f"- Vessel Density: {args.weight_vessel_density}")
    print("=" * 60)
    
    return main_with_pretrain(
        args=args,
        use_dynamic_weights=False,
        pretrain_config=pretrain_config,
        data_date="20250622",
        random_state=123
    )


# -------------------------------------------------
# 快速啟動函式
# -------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("開始使用不確定性權重調整訓練 (Uncertainty Weighting)")
    print("配置:")
    print("- 編碼器: resnet34")
    print("- 漸進式解凍: 啟用")
    print("- 不確定性權重調整: 啟用")
    print("- 前10個epoch使用固定權重，之後自動學習權重")
    print("- 權重正則化: 啟用")
    print("=" * 60)
    
    # 直接調用主訓練函式
    main_with_pretrain(
        use_uncertainty_weighting=True,
        fixed_epochs=10,
        regularize=True,
        reg_strength=0.05,
        data_date="20250622",
        random_state=123,
    )
