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
import sys
import numpy as np
from skimage.metrics import structural_similarity as ssim
from datetime import datetime
import pandas as pd
from tqdm import tqdm
import argparse
import random
import gc
import json
import psutil
import traceback
import time
import signal


# -------------------------------------------------
# 工具函數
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


def print_system_status():
    """打印系統狀態，包括內存和 GPU 使用情況"""
    mem = psutil.virtual_memory()
    print(f"\n系統狀態監控：")
    print(f"系統 RAM 使用率: {mem.percent:.1f}%, 可用: {mem.available / 1e9:.2f} GB")
    print(f"CPU 使用率: {psutil.cpu_percent(interval=0.1):.1f}%")

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"GPU 記憶體: 已分配 {allocated:.2f} GB / 已保留 {reserved:.2f} GB")

        # 如果 GPU 內存使用超過閾值，發出警告
        if allocated > 10.0:  # 假設閾值為 10GB，根據您的 GPU 調整
            print("警告: GPU 內存使用過高，可能導致 OOM 錯誤")


def clean_memory():
    """清理內存並釋放 GPU 緩存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_progress(fold, epoch, completed_folds, progress_file="training_progress.json"):
    """保存訓練進度"""
    progress = {
        "current_fold": fold,
        "current_epoch": epoch,
        "completed_folds": completed_folds,
    }
    with open(progress_file, "w") as f:
        json.dump(progress, f)


def load_progress(progress_file="training_progress.json"):
    """加載訓練進度"""
    if os.path.exists(progress_file):
        with open(progress_file, "r") as f:
            return json.load(f)
    return {"current_fold": 1, "current_epoch": 0, "completed_folds": []}


# 設置超時處理器，防止程序無響應
def timeout_handler(signum, frame):
    print("警告: 檢測到操作超時，強制跳過")
    raise TimeoutError("操作超時")


# -------------------------------------------------
# 1. Dataset 與前後處理
# -------------------------------------------------
class TreatmentDataset(Dataset):
    def __init__(self, before_dir, after_dir, transform=None):
        self.before_dir = before_dir
        self.after_dir = after_dir
        self.transform = transform
        self.image_pairs = self._load_image_pairs()

    def _load_image_pairs(self):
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
        return len(self.image_pairs)

    def __getitem__(self, idx):
        pair = self.image_pairs[idx]
        try:
            before_image = Image.open(pair["before"]).convert("L")
            after_image = Image.open(pair["after"]).convert("L")
        except Exception as e:
            print(f"無法載入圖像: {pair['before']} 或 {pair['after']}, 錯誤: {e}")
            # 返回一個預設的空白圖像
            before_image = Image.new("L", (256, 256), 0)
            after_image = Image.new("L", (256, 256), 0)

        if self.transform:
            try:
                before_image = self.transform(before_image)
                after_image = self.transform(after_image)
            except Exception as e:
                print(f"變換圖像時出錯: {e}")
                # 如果變換失敗，返回未變換的圖像張量
                before_image = transforms.ToTensor()(before_image)
                after_image = transforms.ToTensor()(after_image)

        return before_image, after_image, pair["before"]


# 針對小資料集的增強版資料集類，添加更強的資料增強和一致性配對
class TreatmentDatasetWithAug(Dataset):
    def __init__(
        self, before_dir, after_dir, transform=None, aug_factor=5, indices=None
    ):
        self.before_dir = before_dir
        self.after_dir = after_dir
        self.transform = transform
        self.aug_factor = aug_factor  # 每個圖像增強的次數
        self.image_pairs = self._load_image_pairs()

        # 新增: 僅保留指定索引的圖像對
        if indices is not None:
            self.image_pairs = [self.image_pairs[i] for i in indices]

        # 自定義額外的空間增強
        self.spatial_transforms = transforms.Compose(
            [
                transforms.RandomAffine(
                    degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15), fill=0
                ),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.5, fill=0),
            ]
        )

        # 自定義額外的強度增強
        self.intensity_transforms = transforms.Compose(
            [
                transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
                transforms.RandomAutocontrast(p=0.3),
            ]
        )

    def _load_image_pairs(self):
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
            seed = torch.randint(0, 2**32, (1,)).item()

            # 應用額外的資料增強
            if aug_idx > 0:  # 第一個副本保持原樣，其餘的增強
                # 設定相同的亂數種子以確保一致性
                torch.manual_seed(seed)
                random.seed(seed)
                before_image = self.spatial_transforms(before_image)

                torch.manual_seed(seed)
                random.seed(seed)
                after_image = self.spatial_transforms(after_image)

                # 對病前圖像應用額外的強度變換（不對病後圖像應用，保持目標一致）
                before_image = self.intensity_transforms(before_image)

            # 應用標準變換
            if self.transform:
                # 再次設定種子以確保一致性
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
# 2. CUT 模型架構
# -------------------------------------------------


# ResNet 基本區塊
class ResnetBlock(nn.Module):
    def __init__(
        self, dim, padding_type="reflect", norm_layer=nn.InstanceNorm2d, use_bias=True
    ):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_bias):
        conv_block = []
        p = 0
        if padding_type == "reflect":
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == "replicate":
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == "zero":
            p = 1
        else:
            raise NotImplementedError(f"padding type {padding_type} is not implemented")

        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
            norm_layer(dim),
            nn.ReLU(True),
        ]

        p = 0
        if padding_type == "reflect":
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == "replicate":
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == "zero":
            p = 1
        else:
            raise NotImplementedError(f"padding type {padding_type} is not implemented")

        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
            norm_layer(dim),
        ]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)


# 生成器 - 經過優化以減少內存使用
class CUTGenerator(nn.Module):
    def __init__(
        self,
        input_nc=1,
        output_nc=1,
        ngf=32,  # 從64降到32，減少一半內存使用
        n_blocks=6,  # 從9個區塊減少到6個
        norm_layer=nn.InstanceNorm2d,
        padding_type="reflect",
        use_dropout=False,
    ):
        super(CUTGenerator, self).__init__()
        self.input_nc = input_nc
        self.output_nc = output_nc
        self.ngf = ngf
        use_bias = norm_layer == nn.InstanceNorm2d

        # 分段建立模型以便於擷取特徵
        # 初始下採樣層
        self.init_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
            norm_layer(ngf),
            nn.ReLU(True),
        )

        # 下採樣層
        self.down_layers = nn.ModuleList()
        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2**i
            self.down_layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        ngf * mult,
                        ngf * mult * 2,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=use_bias,
                    ),
                    norm_layer(ngf * mult * 2),
                    nn.ReLU(True),
                )
            )

        # ResNet 區塊
        mult = 2**n_downsampling
        self.res_blocks = nn.ModuleList()
        for i in range(n_blocks):
            self.res_blocks.append(
                ResnetBlock(
                    ngf * mult,
                    padding_type=padding_type,
                    norm_layer=norm_layer,
                    use_bias=use_bias,
                )
            )

        # 上採樣層
        self.up_layers = nn.ModuleList()
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            self.up_layers.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        ngf * mult,
                        int(ngf * mult / 2),
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                        bias=use_bias,
                    ),
                    norm_layer(int(ngf * mult / 2)),
                    nn.ReLU(True),
                )
            )

        # 輸出層
        self.output_layer = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh(),
        )

        # 初始化權重，避免生成全黑影像
        self._initialize_weights()

    def _initialize_weights(self):
        """自定義權重初始化，避免全黑問題"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.normal_(m.weight.data, 1.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

        # 特別初始化輸出層的偏置，防止輸出趨近於-1
        for m in self.output_layer:
            if isinstance(m, nn.Conv2d):
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.1)

    def forward(self, x, encode_only=False):
        # 儲存中間特徵用於對比學習
        feat = x
        feats = [feat]

        # 初始下採樣層
        feat = self.init_conv(feat)
        feats.append(feat)

        # 下採樣層
        for down_layer in self.down_layers:
            feat = down_layer(feat)
            feats.append(feat)

        # ResNet 區塊
        for res_block in self.res_blocks:
            feat = res_block(feat)
            # 僅儲存部分ResBlock的特徵以減少內存使用
            if len(feats) % 2 == 0:
                feats.append(feat)

        if encode_only:
            # 如果只需要特徵，不需要生成影像
            # 返回兩個值以符合調用方式
            return None, feats

        # 上採樣層
        for up_layer in self.up_layers:
            feat = up_layer(feat)
            # 監控異常值
            if torch.isnan(feat).any() or torch.isinf(feat).any():
                print("檢測到NaN或Inf值在上採樣層")
                # 替換異常值
                feat = torch.where(torch.isnan(feat), torch.zeros_like(feat), feat)
                feat = torch.where(torch.isinf(feat), torch.ones_like(feat), feat)
            feats.append(feat)

        # 輸出層
        out = self.output_layer(feat)

        # 確保輸出不全黑
        if torch.mean(out) < -0.9:
            # 如果平均值接近-1（全黑），則調整
            out = out * 0.8  # 減少Tanh的極端效應

        feats.append(out)
        return out, feats


# 多層特徵投影頭 - 用於對比學習 - 更精簡版本
class PatchNCEHead(nn.Module):
    def __init__(
        self, input_nc, output_nc=256, hidden_nc=64, norm_layer=nn.BatchNorm1d
    ):  # 減少參數量
        super().__init__()
        self.ml_head = nn.Sequential(
            nn.Linear(input_nc, hidden_nc),
            norm_layer(hidden_nc),
            nn.ReLU(True),
            nn.Linear(hidden_nc, output_nc),
        )

    def forward(self, x):
        return self.ml_head(x)


# 多層次特徵提取器 - 用於對比學習 - 優化版本
class PatchSampleF(nn.Module):
    def __init__(
        self, use_mlp=True, init_type="normal", init_gain=0.02, nc=256  # 128
    ):  # 降低特徵維度
        super(PatchSampleF, self).__init__()
        self.l2norm = lambda x: x / torch.norm(x, p=2, dim=1, keepdim=True)
        self.use_mlp = use_mlp
        self.nc = nc  # 特徵向量維度
        self.mlps = nn.ModuleList()
        self.init_type = init_type
        self.init_gain = init_gain

    def create_mlp(self, feats):
        """為每層特徵創建對應的MLP頭"""
        for feat_id, feat in enumerate(feats):
            input_nc = feat.shape[1]
            # 獲取特徵的設備，並確保MLP在相同設備上
            device = feat.device
            mlp = PatchNCEHead(input_nc, self.nc).to(device)
            self.mlps.append(mlp)
        self.init_weights()

    def init_weights(self):
        """初始化MLP權重"""
        for mlp in self.mlps:
            for layer in mlp.ml_head:
                if isinstance(layer, nn.Linear):
                    if self.init_type == "normal":
                        nn.init.normal_(layer.weight.data, 0.0, self.init_gain)
                    elif self.init_type == "xavier":
                        nn.init.xavier_normal_(layer.weight.data, gain=self.init_gain)
                    elif self.init_type == "kaiming":
                        nn.init.kaiming_normal_(layer.weight.data, a=0, mode="fan_in")
                    elif self.init_type == "orthogonal":
                        nn.init.orthogonal_(layer.weight.data, gain=self.init_gain)
                    else:
                        raise NotImplementedError(
                            f"initialization method {self.init_type} is not implemented"
                        )
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias.data, 0.0)

    def random_sample(self, feats, num_patches=64, patch_ids=None):  # 減少採樣點數
        """從特徵圖上隨機採樣特徵向量"""
        return_ids = []
        return_feats = []

        if self.use_mlp and len(self.mlps) == 0:
            self.create_mlp(feats)

        for feat_id, feat in enumerate(feats):
            B, C, H, W = feat.shape

            # 將特徵維度調整為便於採樣的形式
            feat_reshape = feat.permute(0, 2, 3, 1).flatten(1, 2)  # B x (HxW) x C

            if patch_ids is not None:
                # 使用提供的索引
                patch_id = patch_ids[feat_id]
            else:
                # 隨機採樣索引
                patch_id = torch.randperm(feat_reshape.shape[1], device=feat.device)
                patch_id = patch_id[: min(num_patches, patch_id.shape[0])]

            x_sample = feat_reshape[:, patch_id, :].flatten(0, 1)  # BxP x C

            # 使用MLP投影頭 - 確保與mlp在相同設備上
            if self.use_mlp:
                if feat_id < len(self.mlps):  # 安全檢查
                    mlp = self.mlps[feat_id].to(feat.device)  # 確保mlp在正確的設備上
                    x_sample = mlp(x_sample)

            # 應用L2正則化
            x_sample = self.l2norm(x_sample)

            # 記錄採樣的特徵和索引
            return_ids.append(patch_id)
            return_feats.append(x_sample)

        return return_feats, return_ids


# PatchNCE 損失 - 對比學習核心
class PatchNCELoss(nn.Module):
    def __init__(self, batch_size, nce_T=0.07):
        super().__init__()
        self.batch_size = batch_size
        self.nce_T = nce_T
        self.cross_entropy_loss = nn.CrossEntropyLoss(reduction="none")
        self.mask_dtype = torch.bool

    def forward(self, feat_q, feat_k):
        """
        計算對比損失 (InfoNCE)
        :param feat_q: 查詢特徵 (BxP x D)
        :param feat_k: 鍵特徵 (BxP x D)
        """
        num_patches = feat_q.shape[0]
        dim = feat_q.shape[1]

        # 計算點積相似度
        l_pos = torch.bmm(
            feat_q.view(num_patches, 1, dim), feat_k.view(num_patches, dim, 1)
        ).view(
            num_patches, 1
        )  # 正樣本的相似度

        # 負樣本相似度矩陣
        l_neg = torch.mm(feat_q, feat_k.transpose(0, 1))

        # 移除自身相似度 (對角線)
        diagonal = torch.eye(num_patches, device=feat_q.device, dtype=self.mask_dtype)[
            None, :, :
        ]
        l_neg = l_neg.masked_select(~diagonal).view(num_patches, -1)

        # 將正負樣本相似度拼接
        logits = torch.cat((l_pos, l_neg), dim=1)

        # 除以溫度因子
        logits = logits / self.nce_T

        # 目標標籤：正樣本(索引0)
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=feat_q.device)

        # 計算交叉熵損失
        loss = self.cross_entropy_loss(logits, labels)
        return loss


# 判別器 - 更輕量級版本
class NLayerDiscriminator(nn.Module):
    """增強版PatchGAN判別器，添加spectral normalization以提高穩定性"""

    def __init__(
        self, input_nc=1, ndf=64, n_layers=3, norm_layer=nn.InstanceNorm2d
    ):  # 減少參數量
        super(NLayerDiscriminator, self).__init__()
        use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = 1
        sequence = [
            nn.utils.spectral_norm(
                nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw)
            ),
            nn.LeakyReLU(0.2, True),
        ]

        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                nn.utils.spectral_norm(
                    nn.Conv2d(
                        ndf * nf_mult_prev,
                        ndf * nf_mult,
                        kernel_size=kw,
                        stride=2,
                        padding=padw,
                        bias=use_bias,
                    )
                ),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            nn.utils.spectral_norm(
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=kw,
                    stride=1,
                    padding=padw,
                    bias=use_bias,
                )
            ),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
        ]

        # 輸出層增加更多特徵通道，提高判別能力
        sequence += [
            nn.utils.spectral_norm(
                nn.Conv2d(
                    ndf * nf_mult,
                    ndf * nf_mult,
                    kernel_size=kw,
                    stride=1,
                    padding=padw,
                    bias=use_bias,
                )
            ),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
            nn.utils.spectral_norm(
                nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)
            ),
        ]

        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        return self.model(input)


# 多尺度判別器 - 更輕量級版本
class MultiscaleDiscriminator(nn.Module):
    """多尺度判別器：從多個尺度同時判別，增強對局部和全局的感知能力"""

    def __init__(self, input_nc=1, ndf=32, n_layers=2, num_D=1):  # 減少參數量
        super(MultiscaleDiscriminator, self).__init__()
        self.num_D = num_D
        self.n_layers = n_layers

        # 創建多個不同尺度的判別器
        self.discriminators = nn.ModuleList()
        for i in range(num_D):
            self.discriminators.append(NLayerDiscriminator(input_nc, ndf, n_layers))

        # 下採樣模塊，用於創建多尺度輸入
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(self, input):
        results = []
        for i, D in enumerate(self.discriminators):
            if i > 0:
                input = self.downsample(input)
            results.append(D(input))
        return results


# -------------------------------------------------
# 4. 工具函式 (SSIM, Dice, evaluate_model)
# -------------------------------------------------
def preprocess_images(generated, ground_truth):
    """將生成的圖像和目標圖像預處理到相同的範圍"""
    generated = generated.cpu().numpy()
    ground_truth = ground_truth.cpu().numpy()
    generated = (generated + 1) / 2
    ground_truth = (ground_truth + 1) / 2
    generated = np.clip(generated, 0, 1)
    ground_truth = np.clip(ground_truth, 0, 1)
    return generated, ground_truth


def calculate_ssim(generated, ground_truth):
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


def evaluate_model(
    model, data_loader, device, fold, test_results_path, max_test_samples=20
):
    """評估模型 - 優化版本，限制測試樣本數以節省内存"""
    model.eval()
    results = []
    save_dir = f"{test_results_path}/fold_{fold}"
    images_dir = os.path.join(save_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # 限制測試樣本數量
    test_samples_count = 0

    with torch.no_grad():
        for batch_idx, (before, after, image_paths) in enumerate(
            tqdm(data_loader, desc=f"評估測試集 Fold {fold}")
        ):
            before = before.to(device)
            after = after.to(device)

            # 使用A->B翻译模式
            generated, _ = model(before)

            for i in range(before.size(0)):
                # 限制處理的測試樣本數量
                if test_samples_count >= max_test_samples:
                    break

                test_samples_count += 1
                image_name = os.path.splitext(os.path.basename(image_paths[i]))[0]
                single_before = before[i : i + 1]
                single_after = after[i : i + 1]
                single_generated = generated[i : i + 1]

                # 為每張圖像創建標籤和圖像的組合
                from PIL import Image, ImageDraw, ImageFont
                import numpy as np

                # 準備要處理的圖像和對應標籤
                images_to_label = [
                    (single_before.cpu(), "Pre-treatment"),
                    (single_generated.cpu(), "Generated"),
                    (single_after.cpu(), "Post-treatment"),
                ]

                processed_images = []
                for img_tensor, label in images_to_label:
                    # 調整到 [0, 1] 範圍
                    img_np = (
                        img_tensor[0].permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5
                    ) * 255
                    img_np = img_np.astype(np.uint8)

                    # 如果是單通道圖，擴展為三通道
                    if img_np.shape[2] == 1:
                        img_np = np.repeat(img_np, 3, axis=2)

                    # 創建 PIL 圖像
                    img_pil = Image.fromarray(img_np)
                    img_width, img_height = img_pil.size

                    # 創建一個新畫布，上方留出空間放標籤
                    label_height = 30  # 標籤區域高度
                    canvas = Image.new(
                        "RGB", (img_width, img_height + label_height), (255, 255, 255)
                    )
                    canvas.paste(img_pil, (0, label_height))

                    # 添加標籤文字
                    draw = ImageDraw.Draw(canvas)
                    try:
                        # 嘗試使用標準字體
                        font = ImageFont.truetype("arial.ttf", 18)
                    except:
                        # 無法找到字體時使用默認字體
                        font = ImageFont.load_default()

                    # 文字置中
                    text_bbox = draw.textbbox((0, 0), label, font=font)
                    text_width = text_bbox[2] - text_bbox[0]
                    text_x = (img_width - text_width) // 2
                    text_y = (label_height - (text_bbox[3] - text_bbox[1])) // 2
                    draw.text((text_x, text_y), label, (0, 0, 0), font=font)

                    processed_images.append(np.array(canvas))

                # 水平拼接三張圖像，中間添加間隙
                spacing = (
                    np.ones((processed_images[0].shape[0], 15, 3), dtype=np.uint8) * 255
                )
                comparison = np.concatenate(
                    [
                        processed_images[0],
                        spacing,
                        processed_images[1],
                        spacing,
                        processed_images[2],
                    ],
                    axis=1,
                )

                # 保存比較圖片
                comparison_path = os.path.join(
                    images_dir, f"{image_name}_comparison.png"
                )
                Image.fromarray(comparison).save(comparison_path)

                # 上傳到 W&B (使用 50% 機率以降低上傳數量)
                if random.random() < 0.5:
                    try:
                        wandb.log(
                            {
                                f"fold_{fold}/test_comparisons/{image_name}": wandb.Image(
                                    comparison_path,
                                    caption=f"治療前-生成影像-治療後 (影像: {image_name})",
                                )
                            }
                        )
                    except Exception as e:
                        print(f"無法上傳 wandb 圖像: {e}")

                # 儲存生成的圖片（單獨）
                save_image(
                    single_generated * 0.5 + 0.5,
                    os.path.join(images_dir, f"{image_name}_generated.png"),
                )

                # 計算評估指標
                mse = nn.MSELoss()(single_generated, single_after).item()
                mse_255 = nn.MSELoss()(
                    single_generated * 255, single_after * 255
                ).item()
                psnr = 10 * torch.log10(1 / (torch.tensor(mse) + 1e-8)).item()
                ssim_value = calculate_ssim(single_generated, single_after)
                dice = calculate_dice(single_generated, single_after)
                results.append(
                    {
                        "image_name": image_name,
                        "mse": mse_255,
                        "psnr": psnr,
                        "ssim": ssim_value,
                        "dice": dice,
                    }
                )

            # 如果已達到最大樣本數，退出循環
            if test_samples_count >= max_test_samples:
                break

            # 清理記憶體
            clean_memory()

    # 計算平均指標
    avg_mse = np.mean([r["mse"] for r in results])
    avg_psnr = np.mean([r["psnr"] for r in results])
    avg_ssim = np.mean([r["ssim"] for r in results])
    avg_dice = np.mean([r["dice"] for r in results])
    avg_results = {"mse": avg_mse, "psnr": avg_psnr, "ssim": avg_ssim, "dice": avg_dice}

    # 記錄到 wandb
    try:
        wandb.log(
            {
                f"fold_{fold}/test_metrics/avg_mse": avg_mse,
                f"fold_{fold}/test_metrics/avg_psnr": avg_psnr,
                f"fold_{fold}/test_metrics/avg_ssim": avg_ssim,
                f"fold_{fold}/test_metrics/avg_dice": avg_dice,
            }
        )
    except Exception as e:
        print(f"wandb 記錄失敗: {e}")

    # 儲存詳細結果到 CSV
    results_df = pd.DataFrame(results)
    results_df = pd.concat(
        [
            results_df,
            pd.DataFrame(
                [
                    {
                        "image_name": "Average",
                        "mse": avg_mse,
                        "psnr": avg_psnr,
                        "ssim": avg_ssim,
                        "dice": avg_dice,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    csv_path = f"{save_dir}/evaluation_results.csv"
    results_df.to_csv(csv_path, index=False, float_format="%.4f")

    return avg_results


# -------------------------------------------------
# 5. 損失函數
# -------------------------------------------------
class GANLoss(nn.Module):
    def __init__(self, target_real_label=1.0, target_fake_label=0.0, reduction="mean"):
        super(GANLoss, self).__init__()
        self.register_buffer("real_label", torch.tensor(target_real_label))
        self.register_buffer("fake_label", torch.tensor(target_fake_label))
        self.zero_tensor = None
        self.reduction = reduction
        self.loss = nn.MSELoss(reduction=reduction)

    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            return self.real_label.expand_as(input)
        else:
            return self.fake_label.expand_as(input)

    def __call__(self, input, target_is_real):
        # 檢查是否為列表(多尺度判別器的輸出)
        if isinstance(input, list):
            loss = 0
            for pred in input:
                target_tensor = self.get_target_tensor(pred, target_is_real)
                loss += self.loss(pred, target_tensor)
            return loss / len(input)  # 取平均
        else:
            # 原來的單一判別器處理方式
            target_tensor = self.get_target_tensor(input, target_is_real)
            return self.loss(input, target_tensor)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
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


class VariationEncouragementLoss(nn.Module):
    """變化激勵損失：鼓勵生成的圖像與輸入有所不同"""

    def __init__(self, threshold=0.1):
        super(VariationEncouragementLoss, self).__init__()
        self.threshold = threshold
        self.l1_loss = nn.L1Loss()

    def forward(self, fake, real_A):
        # 計算差異的絕對值
        diff = torch.abs(fake - real_A)

        # 對於小於閾值的差異，給予懲罰
        # 我們希望差異大於閾值
        mask = (diff < self.threshold).float()

        # 計算與期望差異閾值的距離
        target_diff = torch.ones_like(diff) * self.threshold

        # 只對差異過小的區域計算損失
        loss = self.l1_loss(diff * mask, target_diff * mask)
        return loss


class StyleLoss(nn.Module):
    """風格損失：鼓勵生成圖像與目標領域的風格相似"""

    def __init__(self):
        super(StyleLoss, self).__init__()

    def gram_matrix(self, x):
        b, c, h, w = x.size()
        features = x.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram.div(c * h * w)

    def forward(self, fake_features, target_features):
        loss = 0.0
        for fake_feat, target_feat in zip(fake_features, target_features):
            # 跳過最後幾層特徵，只關注中間層風格
            if fake_feat.shape[2] < 8:  # 特徵圖太小的話跳過
                continue

            fake_gram = self.gram_matrix(fake_feat)
            target_gram = self.gram_matrix(target_feat)

            loss += torch.mean((fake_gram - target_gram) ** 2)

        return loss


# -------------------------------------------------
# 6. 訓練函式
# -------------------------------------------------
def train_model(
    generator,
    discriminator,
    patch_sampler,
    train_loader,
    val_loader,
    num_epochs,
    device,
    fold,
    checkpoint_dir,
    samples_dir,
    start_epoch=0,
    lambda_L1=50.0,
    lambda_NCE=5.0,
    lambda_dice=30.0,
    lambda_var=25.0,
    lambda_gan=2.0,
    num_patches=256,
    nce_T=0.07,
    progress_file="training_progress.json",
    completed_folds=None,
):
    import numpy as np
    import random
    import signal

    # 設置超時處理器
    def timeout_handler(signum, frame):
        print("警告: 檢測到操作超時，強制跳過")
        raise TimeoutError("操作超時")

    # 訓練函數開始
    best_val_dice = -float("inf")
    best_val_epoch = 0
    best_val_model_state = None
    dice_compare_threshold = int(num_epochs * 0.75)  # 計算 75% 的 epoch 數
    batch_size = next(iter(train_loader))[0].size(0)

    # 初始化損失函數
    criterion_gan = GANLoss().to(device)
    criterion_L1 = nn.L1Loss()
    criterion_dice = DiceLoss().to(device)
    criterion_var = VariationEncouragementLoss(threshold=0.2).to(device)  # 變化激勵損失
    criterion_style = StyleLoss().to(device)  # 風格損失

    # 我們只對較低層特徵應用NCE損失，不對高層特徵應用，以允許更多外觀變化
    criterion_NCE = []
    for feat_id in range(3):  # 只對前3層特徵應用NCE損失，而不是全部5層
        criterion_NCE.append(PatchNCELoss(batch_size, nce_T).to(device))

    # 確保 patch_sampler 也在正確的設備上
    patch_sampler = patch_sampler.to(device)

    # 優化器 - 小資料集優化：較低的初始學習率和warmup策略
    lr_g = 0.00005  # 進一步降低初始學習率
    lr_d = 0.00005

    optimizer_g = optim.Adam(
        generator.parameters(), lr=lr_g, betas=(0.5, 0.999), weight_decay=2e-5
    )  # 增加權重衰減防止過擬合
    optimizer_d = optim.Adam(
        discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999), weight_decay=2e-5
    )

    # 注意：patch_sampler 的 optimizer 會在 MLP 創建後再初始化
    optimizer_f = None
    scheduler_f = None

    # Warmup + Cosine 學習率策略
    warmup_epochs = int(num_epochs * 0.1)  # 前10%的epochs為warmup階段

    # 自定義學習率調度器
    def lr_lambda(epoch):
        epoch = epoch + start_epoch  # 調整為考慮起始 epoch
        if epoch < warmup_epochs:
            # 線性增加到2倍的基礎學習率
            return 0.5 + 1.5 * epoch / warmup_epochs
        else:
            # 餘弦退火到基礎學習率的10%
            cosine_decay = 0.5 * (
                1
                + np.cos(np.pi * (epoch - warmup_epochs) / (num_epochs - warmup_epochs))
            )
            return 0.1 + 0.9 * cosine_decay

    scheduler_g = optim.lr_scheduler.LambdaLR(optimizer_g, lr_lambda)
    scheduler_d = optim.lr_scheduler.LambdaLR(optimizer_d, lr_lambda)

    os.makedirs(f"{samples_dir}/fold_{fold}", exist_ok=True)

    print(f"\n開始訓練 Fold {fold}，從 Epoch {start_epoch+1} 開始")
    final_dice = 0

    # 使用漸進式訓練權重調整
    gan_weight_schedule = [0.01] * 50 + [0.1] * 50 + [1.0] * (num_epochs - 100)

    for epoch in range(start_epoch, num_epochs):
        try:
            # 每5個epoch檢查系統狀態
            if epoch % 5 == 0:
                print_system_status()

            generator.train()
            discriminator.train()

            epoch_g_losses = []
            epoch_d_losses = []
            epoch_nce_losses = []
            epoch_l1_losses = []
            epoch_dice_losses = []

            train_bar = tqdm(
                train_loader, desc=f"[Fold {fold}] Epoch {epoch+1}/{num_epochs}"
            )

            # 獲取當前的GAN權重
            current_gan_weight = gan_weight_schedule[
                min(epoch, len(gan_weight_schedule) - 1)
            ]

            for i, (before, after, _) in enumerate(train_bar):
                before = before.to(device)  # 域 A 圖像 (治療前)
                after = after.to(device)  # 域 B 圖像 (治療後)
                batch_size = before.size(0)

                # 檢查輸入是否有異常值
                if torch.isnan(before).any() or torch.isnan(after).any():
                    print("警告: 輸入圖像含有NaN值，已跳過此批次")
                    continue

                if (
                    before.max() > 1.5
                    or before.min() < -1.5
                    or after.max() > 1.5
                    or after.min() < -1.5
                ):
                    print("警告: 輸入圖像值範圍異常，已跳過此批次")
                    continue

                # -----------------
                # 1. 訓練判別器
                # -----------------
                optimizer_d.zero_grad()

                # 真實樣本
                pred_real = discriminator(after)
                loss_d_real = criterion_gan(pred_real, True)

                # 生成假樣本
                with torch.no_grad():
                    fake, _ = generator(before)

                    # 檢查生成的圖像是否正常
                    if torch.isnan(fake).any() or fake.max() > 1.5 or fake.min() < -1.5:
                        print("警告: 生成器產生的假圖像有異常值")
                        # 跳過判別器更新
                        continue

                # 判別假樣本
                pred_fake = discriminator(fake.detach())
                loss_d_fake = criterion_gan(pred_fake, False)

                # 判別器總損失
                loss_d = (loss_d_real + loss_d_fake) * 0.5
                loss_d.backward()

                # 梯度裁剪避免梯度爆炸
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
                optimizer_d.step()

                # -----------------
                # 2. 訓練生成器
                # -----------------
                optimizer_g.zero_grad()
                if optimizer_f is not None:
                    optimizer_f.zero_grad()

                # 生成假樣本和特徵
                fake, src_feats = generator(before)

                # GAN損失 - 使用增強版權重
                pred_fake = discriminator(fake)
                # 修正後不需要手動處理列表，GANLoss會自動處理
                loss_g_gan = (
                    criterion_gan(pred_fake, True) * current_gan_weight * lambda_gan
                )

                # L1損失 (重建損失) - 降低權重
                loss_g_L1 = criterion_L1(fake, after) * lambda_L1

                # Dice損失 - 增加權重
                loss_g_dice = criterion_dice(fake, after) * lambda_dice

                # 變化激勵損失 - 新增，鼓勵與輸入的差異
                loss_g_var = criterion_var(fake, before) * lambda_var

                # 對比學習損失 (NCE) - 只用於較低層特徵
                # 先獲取源域和目標域的特徵
                _, tgt_feats = generator(after, encode_only=True)

                # 只使用前3層特徵進行對比學習，允許高層特徵有更多變化
                feat_k_pool, sample_ids = patch_sampler.random_sample(
                    tgt_feats[:3], num_patches
                )
                feat_q_pool, _ = patch_sampler.random_sample(
                    src_feats[:3], num_patches, sample_ids
                )

                # 添加風格損失 - 高層特徵的風格匹配
                loss_g_style = (
                    criterion_style(src_feats[3:], tgt_feats[3:]) * 10.0
                )  # 風格損失權重

                # 在第一次執行 NCE 損失計算後，如果還沒有創建 optimizer_f，就創建它
                if optimizer_f is None and len(patch_sampler.mlps) > 0:
                    print("正在創建 PatchSampleF 的優化器...")
                    optimizer_f = optim.Adam(
                        patch_sampler.parameters(), lr=lr_g, betas=(0.5, 0.999)
                    )
                    scheduler_f = optim.lr_scheduler.CosineAnnealingLR(
                        optimizer_f, T_max=num_epochs, eta_min=lr_g * 0.1
                    )

                # 計算NCE損失
                nce_loss = 0.0
                for f_q, f_k, crit in zip(feat_q_pool, feat_k_pool, criterion_NCE):
                    nce_loss += crit(f_q, f_k).mean()
                loss_g_nce = nce_loss * lambda_NCE

                # 生成器總損失 - 加入變化激勵損失和風格損失
                loss_g = (
                    loss_g_gan
                    + loss_g_L1
                    + loss_g_nce
                    + loss_g_dice
                    + loss_g_var
                    + loss_g_style
                )

                # 檢查生成的影像是否全黑
                is_all_black = torch.mean(fake) < -0.9
                if is_all_black:
                    print("檢測到全黑生成影像，增加額外懲罰項")
                    # 增加額外懲罰項，鼓勵生成非全黑影像
                    brightness_penalty = torch.mean((fake + 1.0) * 0.5) * 0.1
                    loss_g = loss_g - 10.0 * brightness_penalty

                # 添加L1相似度懲罰：如果生成結果與輸入太相似，增加懲罰
                input_similarity = (
                    1.0 - torch.mean(torch.abs(fake - before)) / 2.0
                )  # 相似度範圍在[0,1]
                if input_similarity > 0.85:  # 如果相似度太高
                    print(
                        f"檢測到生成影像與輸入過於相似: {input_similarity:.3f}，增加懲罰"
                    )
                    similarity_penalty = (input_similarity - 0.85) * 50.0
                    loss_g = loss_g + similarity_penalty

                # 檢查損失是否是NaN
                if torch.isnan(loss_g):
                    print("警告: 生成器損失為NaN，跳過此批次更新")
                    continue

                loss_g.backward()

                # 梯度裁剪避免梯度爆炸
                torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=5.0)
                optimizer_g.step()
                if optimizer_f is not None:
                    optimizer_f.step()

                # 記錄損失
                epoch_g_losses.append(loss_g.item())
                epoch_d_losses.append(loss_d.item())
                epoch_nce_losses.append(loss_g_nce.item())
                epoch_l1_losses.append(loss_g_L1.item())
                epoch_dice_losses.append(loss_g_dice.item())

                # 更詳細的進度條顯示
                train_bar.set_postfix(
                    {
                        "G": f"{loss_g.item():.3f}",
                        "D": f"{loss_d.item():.3f}",
                        "NCE": f"{loss_g_nce.item():.3f}",
                        "L1": f"{loss_g_L1.item():.3f}",
                        "Dice": f"{loss_g_dice.item():.3f}",
                        "Var": f"{loss_g_var.item():.3f}",  # 顯示變化激勵損失
                        "Style": f"{loss_g_style.item():.3f}",  # 顯示風格損失
                    }
                )

            # 更新學習率
            scheduler_g.step()
            scheduler_d.step()
            if scheduler_f is not None:
                scheduler_f.step()

            # 計算平均損失
            avg_g_loss = np.mean(epoch_g_losses) if epoch_g_losses else 0
            avg_d_loss = np.mean(epoch_d_losses) if epoch_d_losses else 0
            avg_nce_loss = np.mean(epoch_nce_losses) if epoch_nce_losses else 0
            avg_l1_loss = np.mean(epoch_l1_losses) if epoch_l1_losses else 0
            avg_dice_loss = np.mean(epoch_dice_losses) if epoch_dice_losses else 0

            # 每10個epoch儲存進度
            if (epoch + 1) % 10 == 0:
                if completed_folds is not None:
                    save_progress(fold, epoch + 1, completed_folds, progress_file)

            # 每5個epoch輸出生成器的權重範圍和標準差，監控是否崩潰
            if (epoch + 1) % 5 == 0:
                with torch.no_grad():
                    for name, param in generator.named_parameters():
                        if "weight" in name:
                            weight_mean = param.mean().item()
                            weight_std = param.std().item()
                            print(
                                f"{name}: mean={weight_mean:.5f}, std={weight_std:.5f}"
                            )

                    # 測試模型在固定輸入上的行為一致性
                    print("\n檢查模型在固定輸入上的變化程度：")
                    static_sample = next(iter(val_loader))[0][0:1].to(device)
                    for i in range(3):  # 生成三次，檢查隨機性
                        with torch.no_grad():
                            gen, _ = generator(static_sample)
                            gen_sum = torch.sum(gen).item()
                            gen_mean = torch.mean(gen).item()
                            gen_std = torch.std(gen).item()
                            print(
                                f"生成 #{i+1}: sum={gen_sum:.2f}, mean={gen_mean:.3f}, std={gen_std:.3f}"
                            )

            # 驗證
            generator.eval()
            val_metrics = []
            with torch.no_grad():
                # 設置超時
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(300)  # 5分鐘超時

                try:
                    val_bar = tqdm(val_loader, desc="Validating")
                    for before, after, _ in val_bar:
                        before = before.to(device)
                        after = after.to(device)

                        # 監控輸入數值
                        before_batch_sum = torch.sum(before).item()
                        after_batch_sum = torch.sum(after).item()
                        print(
                            f"驗證集輸入數值監控 - Before sum: {before_batch_sum:.2f}, After sum: {after_batch_sum:.2f}"
                        )

                        # 生成影像
                        for i in range(5):  # 嘗試最多5次，如果出現全黑
                            generated, _ = generator(before)
                            gen_sum = torch.sum(generated).item()
                            print(f"生成圖像值總和: {gen_sum:.2f}")

                            # 檢查是否全黑
                            if gen_sum > -before.numel() * 0.9:  # 如果不是幾乎全黑
                                break

                            print(f"檢測到全黑輸出，重試第{i+1}次...")

                        # 計算評估指標
                        mse = nn.MSELoss()(generated, after).item()
                        mse_255 = nn.MSELoss()(generated * 255, after * 255).item()
                        psnr = 10 * torch.log10(1 / (torch.tensor(mse) + 1e-8)).item()
                        ssim_value = calculate_ssim(generated, after)
                        dice_value = calculate_dice(generated, after)
                        val_metrics.append([mse_255, psnr, ssim_value, dice_value])

                    # 關閉超時
                    signal.alarm(0)
                except TimeoutError:
                    print("警告: 驗證過程超時，跳過剩餘驗證步驟")
                    signal.alarm(0)  # 確保取消超時
                except Exception as e:
                    signal.alarm(0)  # 確保取消超時
                    print(f"驗證時出現錯誤: {e}")

            avg_metrics = (
                np.mean(val_metrics, axis=0) if val_metrics else np.array([0, 0, 0, 0])
            )
            final_dice = avg_metrics[3]
            current_val_metrics = {
                "mse": avg_metrics[0],
                "psnr": avg_metrics[1],
                "ssim": avg_metrics[2],
                "dice": avg_metrics[3],
            }

            print(
                f"\n[Fold {fold}] Epoch {epoch+1} 驗證結果: Dice={final_dice:.4f}, MSE={avg_metrics[0]:.1f}, PSNR={avg_metrics[1]:.2f}, SSIM={avg_metrics[2]:.4f}"
            )

            # 更新最佳模型 (只在後 25% 的 epoch 中檢查)
            if epoch >= dice_compare_threshold:
                if avg_metrics[3] > best_val_dice:
                    best_val_dice = avg_metrics[3]
                    best_val_epoch = epoch + 1
                    best_val_model_state = copy.deepcopy(generator.state_dict())
                    print(
                        f"\n[Fold {fold}] 在 Epoch {epoch+1} 找到新的最佳模型! Dice={best_val_dice:.4f}, MSE={avg_metrics[0]:.1f}, PSNR={avg_metrics[1]:.2f}, SSIM={avg_metrics[2]:.4f}"
                    )

            # wandb 紀錄
            try:
                wandb.log(
                    {
                        f"fold_{fold}/epoch": epoch + 1,
                        f"fold_{fold}/g_loss": avg_g_loss,
                        f"fold_{fold}/d_loss": avg_d_loss,
                        f"fold_{fold}/nce_loss": avg_nce_loss,
                        f"fold_{fold}/l1_loss": avg_l1_loss,
                        f"fold_{fold}/dice_loss": avg_dice_loss,
                        f"fold_{fold}/gan_weight": current_gan_weight,
                        f"fold_{fold}/val_mse": avg_metrics[0],
                        f"fold_{fold}/val_psnr": avg_metrics[1],
                        f"fold_{fold}/val_ssim": avg_metrics[2],
                        f"fold_{fold}/val_dice": avg_metrics[3],
                        f"fold_{fold}/learning_rate": optimizer_g.param_groups[0]["lr"],
                    }
                )
            except Exception as e:
                print(f"wandb 記錄失敗: {e}")

            # 每 50 個 epoch 儲存一次權重
            if (epoch + 1) % 50 == 0 or epoch == 0:
                date_str = datetime.now().strftime("%m%d_%H%M")
                checkpoint_path = os.path.join(
                    checkpoint_dir,
                    f"fold{fold}_checkpoint_epoch_{epoch+1}_dice_{final_dice:.4f}_{date_str}.pth",
                )
                try:
                    torch.save(generator.state_dict(), checkpoint_path)
                    print(
                        f"\n[Fold {fold}] 已儲存 Epoch {epoch+1} 的權重檔至: {checkpoint_path}"
                    )
                except Exception as e:
                    print(f"儲存權重失敗: {e}")

            # 每 100 個 epoch 儲存一次樣本圖
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"\n[Fold {fold}] 儲存 Epoch {epoch+1} 的樣本...")
                with torch.no_grad():
                    try:
                        sample_batch = next(iter(val_loader))
                        sample_before = sample_batch[0][:4].to(device)  # 輸入影像
                        sample_after = sample_batch[1][:4].to(device)  # 目標影像

                        # 生成影像
                        sample_generated, _ = generator(sample_before)

                        # 將所有圖像都轉換為 3 通道以便觀察
                        to_3c = lambda x: x.repeat(1, 3, 1, 1)
                        sample_before = to_3c(sample_before)
                        sample_after = to_3c(sample_after)
                        sample_generated = to_3c(sample_generated)

                        # 使用PIL進行更好的排版和標示
                        from PIL import Image, ImageDraw, ImageFont
                        import numpy as np

                        # 為每個樣本創建一個比較圖
                        for idx in range(sample_before.size(0)):
                            # 準備三張圖片
                            img_before = sample_before[idx].cpu()
                            img_generated = sample_generated[idx].cpu()
                            img_target = sample_after[idx].cpu()

                            images_to_label = [
                                (img_before, "Pre-treatment"),
                                (img_generated, "Generated"),
                                (img_target, "Post-treatment"),
                            ]

                            processed_images = []
                            for img_tensor, label in images_to_label:
                                # 調整到 [0, 1] 範圍
                                img_np = (
                                    img_tensor.permute(1, 2, 0).cpu().numpy() * 0.5
                                    + 0.5
                                ) * 255
                                img_np = img_np.astype(np.uint8)

                                # 創建 PIL 圖像
                                img_pil = Image.fromarray(img_np)
                                img_width, img_height = img_pil.size

                                # 創建一個新畫布，上方留出空間放標籤
                                label_height = 30  # 標籤區域高度
                                canvas = Image.new(
                                    "RGB",
                                    (img_width, img_height + label_height),
                                    (255, 255, 255),
                                )
                                canvas.paste(img_pil, (0, label_height))

                                # 添加標籤文字
                                draw = ImageDraw.Draw(canvas)
                                try:
                                    font = ImageFont.truetype("arial.ttf", 18)
                                except:
                                    font = ImageFont.load_default()

                                # 文字置中
                                text_bbox = draw.textbbox((0, 0), label, font=font)
                                text_width = text_bbox[2] - text_bbox[0]
                                text_x = (img_width - text_width) // 2
                                text_y = (
                                    label_height - (text_bbox[3] - text_bbox[1])
                                ) // 2
                                draw.text((text_x, text_y), label, (0, 0, 0), font=font)

                                processed_images.append(np.array(canvas))

                            # 水平拼接三張圖像，中間添加間隙
                            spacing = (
                                np.ones(
                                    (processed_images[0].shape[0], 15, 3),
                                    dtype=np.uint8,
                                )
                                * 255
                            )
                            comparison = np.concatenate(
                                [
                                    processed_images[0],
                                    spacing,
                                    processed_images[1],
                                    spacing,
                                    processed_images[2],
                                ],
                                axis=1,
                            )

                            # 保存比較圖片
                            sample_path = f"{samples_dir}/fold_{fold}/epoch_{epoch+1}_sample_{idx+1}.png"
                            Image.fromarray(comparison).save(sample_path)

                            # 只有50%的機率上傳到 W&B，減少 wandb 負載
                            if random.random() < 0.5:
                                try:
                                    wandb.log(
                                        {
                                            f"fold_{fold}/samples/sample_{idx+1}": wandb.Image(
                                                sample_path,
                                                caption=f"Fold {fold}, Epoch {epoch+1}, Sample {idx+1}",
                                            )
                                        }
                                    )
                                except Exception as e:
                                    print(f"wandb 圖像上傳失敗: {e}")

                        # 檢查並記錄影像統計信息
                        for name, img in [
                            ("before", sample_before),
                            ("after", sample_after),
                            ("generated", sample_generated),
                        ]:
                            min_val = img.min().item()
                            max_val = img.max().item()
                            mean_val = img.mean().item()
                            print(
                                f"{name} - min: {min_val:.3f}, max: {max_val:.3f}, mean: {mean_val:.3f}"
                            )

                    except Exception as e:
                        print(f"儲存樣本時發生錯誤: {e}")

            # 每個epoch後清理內存
            clean_memory()

        except Exception as e:
            print(f"訓練 Epoch {epoch+1} 時出現錯誤: {e}")
            # 儲存當前進度
            if completed_folds is not None:
                save_progress(fold, epoch, completed_folds, progress_file)
            # 嘗試儲存當前模型，即使有錯誤
            try:
                checkpoint_path = os.path.join(
                    checkpoint_dir, f"fold{fold}_recovery_epoch_{epoch+1}.pth"
                )
                torch.save(generator.state_dict(), checkpoint_path)
                print(f"已儲存恢復點: {checkpoint_path}")
            except:
                pass

            # 強制釋放內存並繼續下一個epoch
            clean_memory()
            continue

    # 如果沒有找到最佳模型，使用最後一個epoch的模型
    if best_val_model_state is None:
        best_val_model_state = copy.deepcopy(generator.state_dict())
        best_val_epoch = num_epochs

    return best_val_model_state, final_dice, best_val_epoch


# -------------------------------------------------
# 7. 解析參數
# -------------------------------------------------
def parse_args(
    lambda_L1=50.0,
    lambda_NCE=5.0,
    lambda_dice=30.0,
    lambda_var=25.0,
    lambda_gan=2.0,
    epochs=1000,
    project_name="CUT_translation",
    specific_fold=None,
):
    """
    解析參數函數 - 特別調整以解決恒等映射問題：
    - L1損失權重 (lambda_L1: 50.0)：降低L1重建權重，減少向平均值的偏向
    - NCE損失權重 (lambda_NCE: 5.0)：降低對比學習權重，允許更多變化
    - Dice損失權重 (lambda_dice: 30.0)：增加Dice權重，更強調結構變化
    - 變化激勵損失權重 (lambda_var: 25.0)：新增變化激勵損失，鼓勵與輸入的差異
    - GAN損失權重 (lambda_gan: 2.0)：增加GAN損失權重，強化判別器的作用
    - 訓練回合數 (epochs: 500)
    """
    # 使用命令列參數解析（若有提供）
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="CUT 訓練程式")
        parser.add_argument("--lambda_L1", type=float, default=50.0, help="L1損失權重")
        parser.add_argument("--lambda_NCE", type=float, default=5.0, help="NCE損失權重")
        parser.add_argument(
            "--lambda_dice", type=float, default=30.0, help="Dice損失權重"
        )
        parser.add_argument(
            "--lambda_var", type=float, default=25.0, help="變化激勵損失權重"
        )
        parser.add_argument("--lambda_gan", type=float, default=2.0, help="GAN損失權重")
        parser.add_argument("--epochs", type=int, default=1000, help="訓練回合數")
        parser.add_argument(
            "--project_name", type=str, default="CUT_translation", help="wandb項目名稱"
        )
        args = parser.parse_args()
    else:
        # 使用傳入的參數或預設值
        class Args:
            pass

        args = Args()
        args.lambda_L1 = lambda_L1
        args.lambda_NCE = lambda_NCE
        args.lambda_dice = lambda_dice
        args.lambda_var = lambda_var
        args.lambda_gan = lambda_gan
        args.epochs = epochs
        args.project_name = project_name
        args.specific_fold = specific_fold

    return args


# -------------------------------------------------
# 8. main函數
# -------------------------------------------------
def main(args=None):
    import numpy as np
    import json
    import os
    import gc

    # 解析命令列參數
    if args is None:
        args = parse_args()
    date = "20250314"
    epochs = args.epochs
    batch_size = 2

    # 查看是否有之前的進度文件
    progress_file = "training_progress.json"
    progress = None
    completed_folds = []

    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r") as f:
                progress = json.load(f)
                if "completed_folds" in progress:
                    completed_folds = progress["completed_folds"]
                print(f"找到訓練進度檔案: {progress}")
        except Exception as e:
            print(f"讀取進度檔案失敗: {e}")

    # 小資料集優化設置
    print("檢測到小資料集，啟用資料增強和防過擬合策略...")

    exp_name = (
        date
        + f"_CUT_improved_L1_{args.lambda_L1}_NCE_{args.lambda_NCE}_Dice_{args.lambda_dice}_{epochs}epochs_b{batch_size}"
    )

    # 檢查並建立不重複的資料夾路徑
    test_results_path = f"test_results/{exp_name}"
    samples_path = f"samples/{exp_name}"
    checkpoint_path = f"CUT_checkpoint/{exp_name}"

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

    # 批次大小減少
    batch_size = 2

    # 啟動wandb - 添加錯誤處理
    try:
        wandb.init(
            project=args.project_name,
            name=f"0315_CUT_improved_({args.lambda_L1},{args.lambda_NCE},{args.lambda_dice},{epochs}_b{batch_size})",
            config={
                "architecture": "CUT_improved",
                "dataset": "treatment_dataset",
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": 0.00005,
                "beta1": 0.5,
                "beta2": 0.999,
                "n_folds": 5,
                "lambda_L1": args.lambda_L1,
                "lambda_NCE": args.lambda_NCE,
                "lambda_dice": args.lambda_dice,
                "lambda_var": args.lambda_var,
                "lambda_gan": args.lambda_gan,
            },
        )
    except Exception as e:
        print(f"警告: wandb 初始化失敗: {e}, 將繼續訓練但不記錄到wandb")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")
    print_system_status()  # 顯示初始系統狀態

    # 訓練集數據增強 - 不變
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), fill=0
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # 驗證集 & 測試集只做基本處理 (無數據增強) - 不變
    val_test_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # 載入資料集 (請自行修改路徑)，使用資料增強版本 - 不變
    # 建立完整的數據集，但不使用 transform，讓 dataloader 來決定
    full_dataset = TreatmentDatasetWithAug(
        before_dir=r"../../Data/PCV_20250309/have_label_dataset_preCC/and_images",
        after_dir="../../Data/PCV_20250309/ground_truth/filled",
        transform=None,  # 先不設定 transform，讓 dataloader 決定
        aug_factor=1,  # 只對訓練集擴增
    )

    # K-Fold - 不變
    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    dataset_size = len(full_dataset)
    indices = list(range(dataset_size))

    best_overall_dice = 0
    best_overall_fold = 0
    final_generator_states = {}

    # 用來收集每個 fold 的「整體測試集」 各指標
    fold_test_result = {"dice": [], "mse": [], "psnr": [], "ssim": []}

    # 新增：檢查是否只訓練特定fold
    if args.specific_fold is not None:
        # 只訓練指定的fold
        fold = args.specific_fold
        print(f"\n{'='*50}")
        print(f"只訓練 Fold {fold}")
        print(f"{'='*50}")

        try:
            # 記錄到wandb
            wandb.log({"current_fold": fold})
        except:
            pass

        # 尋找對應的fold數據
        for fold_idx, (train_val_idx, test_idx) in enumerate(kf.split(indices), 1):
            if fold_idx == fold:
                # 分割訓練集和驗證集
                train_idx, val_idx = train_test_split(
                    train_val_idx, test_size=0.2, random_state=42
                )

                # 創建資料集
                train_dataset = TreatmentDatasetWithAug(
                    before_dir=r"../../Data/PCV_20250309/have_label_dataset_preCC/and_images",
                    after_dir="../../Data/PCV_20250309/ground_truth/filled",
                    transform=train_transform,
                    aug_factor=5,
                    indices=train_idx,
                )

                val_dataset = TreatmentDataset(
                    before_dir=r"../../Data/PCV_20250309/have_label_dataset_preCC/and_images",
                    after_dir="../../Data/PCV_20250309/ground_truth/filled",
                    transform=val_test_transform,
                )

                test_dataset = TreatmentDataset(
                    before_dir=r"../../Data/PCV_20250309/have_label_dataset_preCC/and_images",
                    after_dir="../../Data/PCV_20250309/ground_truth/filled",
                    transform=val_test_transform,
                )

                val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)
                test_sampler = torch.utils.data.SubsetRandomSampler(test_idx)

                # 建立 DataLoader
                train_loader = DataLoader(
                    train_dataset, batch_size=batch_size, shuffle=True
                )
                val_loader = DataLoader(
                    val_dataset, batch_size=batch_size, sampler=val_sampler
                )
                test_loader = DataLoader(
                    test_dataset, batch_size=batch_size, sampler=test_sampler
                )

                # 輸出實際大小以進行確認
                print(
                    f"資料集大小: 訓練集={len(train_dataset)} 驗證集={len(val_idx)} 測試集={len(test_idx)}"
                )

                # 初始化模型 - 使用減少的參數量
                generator = CUTGenerator(
                    # input_nc=1, output_nc=1, ngf=32, n_blocks=6
                    input_nc=1,
                    output_nc=1,
                    ngf=64,
                    n_blocks=9,
                ).to(device)
                discriminator = MultiscaleDiscriminator(
                    input_nc=1, ndf=32, n_layers=2, num_D=1
                ).to(device)
                patch_sampler = PatchSampleF(use_mlp=True, nc=256).to(device)

                # 檢查是否有已儲存的模型需要載入
                start_epoch = 0
                if os.path.exists(progress_file):
                    try:
                        with open(progress_file, "r") as f:
                            prog = json.load(f)
                            if (
                                prog.get("current_fold") == fold
                                and prog.get("current_epoch") > 0
                            ):
                                start_epoch = prog.get("current_epoch")
                                checkpoint_file = f"{checkpoint_path}/fold{fold}_checkpoint_epoch_{start_epoch}.pth"
                                # 檢查檔案是否存在
                                if os.path.exists(checkpoint_file):
                                    generator.load_state_dict(
                                        torch.load(checkpoint_file)
                                    )
                                    print(
                                        f"已載入 Epoch {start_epoch} 權重檔: {checkpoint_file}"
                                    )
                    except Exception as e:
                        print(f"載入先前權重失敗: {e}")

                # 開始訓練
                try:
                    final_state, final_dice, best_epoch = train_model(
                        generator,
                        discriminator,
                        patch_sampler,
                        train_loader,
                        val_loader,
                        num_epochs=args.epochs,
                        start_epoch=start_epoch,
                        device=device,
                        fold=fold,
                        checkpoint_dir=checkpoint_path,
                        samples_dir=samples_path,
                        lambda_L1=args.lambda_L1,
                        lambda_NCE=args.lambda_NCE,
                        lambda_dice=args.lambda_dice,
                        lambda_var=args.lambda_var,
                        lambda_gan=args.lambda_gan,
                        progress_file=progress_file,
                        completed_folds=[fold] if fold in completed_folds else [],
                    )

                    # 評估
                    print(f"\n開始評估 Fold {fold} 的測試集效能...")
                    generator.load_state_dict(final_state)
                    test_result = evaluate_model(
                        generator,
                        test_loader,
                        device,
                        fold,
                        test_results_path=test_results_path,
                        max_test_samples=20,  # 限制測試樣本數
                    )

                    # 記錄結果
                    for metric in ["dice", "mse", "psnr", "ssim"]:
                        fold_test_result[metric].append(test_result[metric])

                    # 更新最佳結果
                    best_overall_dice = final_dice
                    best_overall_fold = fold
                    best_overall_epoch = best_epoch

                    # 儲存最佳模型
                    best_model_path = f"{checkpoint_path}/best_fold_{fold}_epoch_{best_epoch}_dice_{final_dice:.4f}.pth"
                    torch.save(final_state, best_model_path)
                    print(f"已儲存最佳模型至: {best_model_path}")

                    # 將此fold標記為已完成
                    if fold not in completed_folds:
                        completed_folds.append(fold)
                        save_progress(0, 0, completed_folds, progress_file)

                except Exception as e:
                    print(f"訓練 Fold {fold} 時發生嚴重錯誤: {e}")

                break

        # 清理內存
        clean_memory()

        # 安全結束wandb
        try:
            wandb.finish()
        except:
            pass

        # 返回當前fold的結果
        # 如果有結果就計算值，否則返回None
        if fold_test_result["dice"]:
            metrics_stats = {
                f"avg_dice": np.mean(fold_test_result["dice"]),
                f"avg_mse": np.mean(fold_test_result["mse"]),
                f"avg_psnr": np.mean(fold_test_result["psnr"]),
                f"avg_ssim": np.mean(fold_test_result["ssim"]),
            }
            return metrics_stats
        return None

    # 如果訓練所有fold，則按順序逐個訓練
    for fold, (train_val_idx, test_idx) in enumerate(kf.split(indices), 1):
        # 如果此fold已完成，則跳過
        if fold in completed_folds:
            print(f"跳過已完成的 Fold {fold}")
            continue

        print(f"\n{'='*50}")
        print(f"開始 Fold {fold}")
        print(f"{'='*50}")

        try:
            wandb.log({"current_fold": fold})
        except:
            pass

        # 檢查進度
        start_epoch = 0
        if (
            progress
            and progress.get("current_fold") == fold
            and progress.get("current_epoch") > 0
        ):
            start_epoch = progress.get("current_epoch")
            print(f"從 Epoch {start_epoch} 恢復 Fold {fold} 的訓練")

        # 分割訓練集和驗證集
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.2, random_state=42
        )

        # 重新包裝 Dataset - 不變
        train_dataset = TreatmentDatasetWithAug(
            before_dir=r"../../Data/PCV_20250309/have_label_dataset_preCC/and_images",
            after_dir="../../Data/PCV_20250309/ground_truth/filled",
            transform=train_transform,
            aug_factor=5,
            indices=train_idx,  # 直接傳入索引
        )

        val_dataset = TreatmentDataset(  # 使用原始資料集類別
            before_dir=r"../../Data/PCV_20250309/have_label_dataset_preCC/and_images",
            after_dir="../../Data/PCV_20250309/ground_truth/filled",
            transform=val_test_transform,
        )

        test_dataset = TreatmentDataset(  # 使用原始資料集類別
            before_dir=r"../../Data/PCV_20250309/have_label_dataset_preCC/and_images",
            after_dir="../../Data/PCV_20250309/ground_truth/filled",
            transform=val_test_transform,
        )

        val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)
        test_sampler = torch.utils.data.SubsetRandomSampler(test_idx)

        # 建立 DataLoader
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, sampler=val_sampler)
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, sampler=test_sampler
        )

        # 輸出實際大小以進行確認
        print(
            f"資料集大小: 訓練集={len(train_dataset)} 驗證集={len(val_idx)} 測試集={len(test_idx)}"
        )

        # 初始化 CUT 模型 - 使用減少的參數量
        generator = CUTGenerator(input_nc=1, output_nc=1, ngf=64, n_blocks=9).to(
            device
        )  # 若跑不動改32,6
        discriminator = MultiscaleDiscriminator(
            input_nc=1, ndf=32, n_layers=2, num_D=1
        ).to(device)
        patch_sampler = PatchSampleF(use_mlp=True, nc=256).to(device)

        # 如果有已保存的checkpoint，載入它
        if start_epoch > 0:
            checkpoint_file = (
                f"{checkpoint_path}/fold{fold}_checkpoint_epoch_{start_epoch}.pth"
            )
            if os.path.exists(checkpoint_file):
                try:
                    generator.load_state_dict(torch.load(checkpoint_file))
                    print(f"已載入 Epoch {start_epoch} 權重檔: {checkpoint_file}")
                except Exception as e:
                    print(f"載入權重失敗: {e}")
                    start_epoch = 0

        # 訓練
        try:
            final_state, final_dice, best_epoch = train_model(
                generator,
                discriminator,
                patch_sampler,
                train_loader,
                val_loader,
                num_epochs=args.epochs,
                device=device,
                fold=fold,
                checkpoint_dir=checkpoint_path,
                samples_dir=samples_path,
                start_epoch=start_epoch,
                lambda_L1=args.lambda_L1,
                lambda_NCE=args.lambda_NCE,
                lambda_dice=args.lambda_dice,
                lambda_var=args.lambda_var,
                lambda_gan=args.lambda_gan,
                progress_file=progress_file,
                completed_folds=completed_folds,
            )
            final_generator_states[fold] = (final_state, final_dice, best_epoch)
        except Exception as e:
            print(f"訓練 Fold {fold} 時發生嚴重錯誤: {e}")
            # 移至下一個fold
            clean_memory()
            continue

        # 測試
        print(f"\n開始評估 Fold {fold} 的測試集效能...")
        try:
            generator.load_state_dict(final_state)
            test_result = evaluate_model(
                generator,
                test_loader,
                device,
                fold,
                test_results_path=test_results_path,
                max_test_samples=20,  # 限制測試樣本數
            )

            # 將每個指標的結果加入對應的列表
            for metric in ["dice", "mse", "psnr", "ssim"]:
                fold_test_result[metric].append(test_result[metric])

            try:
                wandb.log({f"fold_{fold}/test_dice": test_result["dice"]})
            except:
                pass

            print(f"Fold {fold} 測試集 Dice: {test_result['dice']:.4f}")

            # 更新最佳
            if final_dice > best_overall_dice:
                best_overall_dice = final_dice
                best_overall_fold = fold
                best_overall_epoch = best_epoch
                print(
                    f"\n[Info] 更新最佳模型! Fold {fold}, Epoch {best_epoch}, Dice={best_overall_dice:.4f}"
                )
        except Exception as e:
            print(f"評估 Fold {fold} 時發生錯誤: {e}")

        # 在fold完成後更新進度
        completed_folds.append(fold)
        save_progress(0, 0, completed_folds, progress_file)

        # 在fold之間清理内存
        clean_memory()
        print_system_status()

    # 計算每個指標的平均值和標準差
    metrics_stats = {}
    if fold_test_result["dice"]:  # 確保有結果
        for metric in ["dice", "mse", "psnr", "ssim"]:
            avg_value = np.mean(fold_test_result[metric])
            std_value = np.std(fold_test_result[metric])
            metrics_stats[f"avg_{metric}"] = avg_value
            metrics_stats[f"std_{metric}"] = std_value
            print(
                f"\n{metric.upper()} - 平均值: {avg_value:.4f}, 標準差: {std_value:.4f}"
            )

        # 建立完整的 DataFrame
        df = pd.DataFrame(
            {
                "fold": list(range(1, len(fold_test_result["dice"]) + 1)),
                "test_dice": fold_test_result["dice"],
                "test_mse": fold_test_result["mse"],
                "test_psnr": fold_test_result["psnr"],
                "test_ssim": fold_test_result["ssim"],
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
            }
        )

        # 合併所有資料
        df = pd.concat([df, avg_row, std_row], ignore_index=True)

        date_str = datetime.now().strftime("%m%d_%H%M")
        csv_path = f"{test_results_path}/fold_test_dices_{date_str}.csv"
        df.to_csv(csv_path, index=False, float_format="%.4f")
        print(f"已將所有 fold 的 Test Dice 寫入: {csv_path}")

        # 儲存最佳 fold 模型
        if best_overall_fold in final_generator_states:
            best_model_path = f"{checkpoint_path}/best_fold_{best_overall_fold}_epoch_{best_overall_epoch}_dice_{best_overall_dice:.4f}.pth"
            torch.save(final_generator_states[best_overall_fold][0], best_model_path)
            print(f"\n全部訓練完成!")
            print(
                f"最佳模型來自 Fold {best_overall_fold}，Epoch {best_overall_epoch}，Dice={best_overall_dice:.4f}"
            )
            print(f"最佳模型已儲存: {best_model_path}")

            try:
                wandb.log(
                    {
                        "best_model_path": best_model_path,
                        "best_fold": best_overall_fold,
                        "final_best_dice": best_overall_dice,
                        "avg_test_dice(all_folds)": metrics_stats["avg_dice"],
                        "std_test_dice(all_folds)": metrics_stats["std_dice"],
                        "avg_test_mse(all_folds)": metrics_stats["avg_mse"],
                        "std_test_mse(all_folds)": metrics_stats["std_mse"],
                        "avg_test_psnr(all_folds)": metrics_stats["avg_psnr"],
                        "std_test_psnr(all_folds)": metrics_stats["std_psnr"],
                        "avg_test_ssim(all_folds)": metrics_stats["avg_ssim"],
                        "std_test_ssim(all_folds)": metrics_stats["std_ssim"],
                    }
                )
            except:
                pass
    else:
        print("警告: 沒有完成任何fold的訓練或評估!")

    # 安全結束wandb
    try:
        wandb.finish()
    except:
        pass

    return metrics_stats


if __name__ == "__main__":
    try:
        # 手動設定參數
        args = parse_args(
            lambda_L1=50.0,  # 降低L1重建權重，減少向平均值的偏向
            lambda_NCE=5.0,  # 降低對比學習權重，允許更多變化
            lambda_dice=30.0,  # 增加Dice權重，更強調結構變化
            lambda_var=25.0,  # 新增變化激勵損失，鼓勵與輸入的差異
            lambda_gan=2.0,  # 增加GAN損失權重，強化判別器的作用
            epochs=1000,  # 設定訓練回合數
            project_name="CUT_PCV_translation",
        )
        main(args)
    except Exception as e:
        print(f"主程序執行失敗: {e}")
        # 嘗試安全結束wandb
        try:
            import wandb

            wandb.finish()
        except:
            pass
