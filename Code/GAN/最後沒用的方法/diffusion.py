import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import numpy as np
from tqdm import tqdm
import wandb
import random
from datetime import datetime
from sklearn.model_selection import KFold, train_test_split
from skimage.metrics import structural_similarity as ssim
import pandas as pd
import copy
import argparse
from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler, DDIMScheduler
import kornia.losses as kl  # 使用 kornia 提供的高級損失函數
from kornia.losses import ssim_loss


# 確保可重現性
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


set_seed(42)


# 獲取唯一的資料夾名稱
def get_unique_folder_name(base_path):
    if not os.path.exists(base_path):
        return base_path
    counter = 1
    while True:
        new_path = f"{base_path}_{counter}"
        if not os.path.exists(new_path):
            return new_path
        counter += 1


# -------------------------------------------------
# 1. 資料集定義
# -------------------------------------------------
class OCTADataset(Dataset):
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
        before_image = Image.open(pair["before"]).convert("L")
        after_image = Image.open(pair["after"]).convert("L")

        if self.transform:
            before_image = self.transform(before_image)
            after_image = self.transform(after_image)

        return before_image, after_image, pair["before"]


# 針對小資料集的增強版資料集，更強的資料增強
class OCTADatasetWithAug(Dataset):
    def __init__(
        self, before_dir, after_dir, transform=None, aug_factor=5, indices=None
    ):
        self.before_dir = before_dir
        self.after_dir = after_dir
        self.transform = transform
        self.aug_factor = aug_factor
        self.image_pairs = self._load_image_pairs()

        # 如果提供索引，只保留指定的圖像對
        if indices is not None:
            self.image_pairs = [self.image_pairs[i] for i in indices]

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
            seed = torch.randint(0, 2**32, (1,)).item() + aug_idx

            # 應用額外的資料增強
            # if aug_idx > 0:  # 第一個副本保持原樣，其餘的增強
            # 設定相同的亂數種子以確保一致性
            # torch.manual_seed(seed)
            # random.seed(seed)
            # before_image = self.spatial_transforms(before_image)

            # torch.manual_seed(seed)
            # random.seed(seed)
            # after_image = self.spatial_transforms(after_image)

            # 對病前圖像應用 OCTA 特定增強
            # before_image = self.octa_transforms(before_image)

            # 應用標準變換
            if self.transform:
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
# 2. 改進的 StableDiffusion 模型 - 支持漸進式解凍和醫學影像特性
# -------------------------------------------------
class OCTADiffusionModel(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        pretrained_model_name="CompVis/stable-diffusion-v1-4",
        device="cuda",
    ):
        super(OCTADiffusionModel, self).__init__()
        self.device = device
        self.in_channels = in_channels
        self.out_channels = out_channels

        print(f"載入預訓練模型: {pretrained_model_name}")

        # 1. VAE 編碼器/解碼器 - 完全凍結
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_model_name,
            subfolder="vae",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            revision="fp16" if device == "cuda" else "main",
        )
        self.vae.to(device)
        self.vae.eval()  # 設置為評估模式

        # 凍結 VAE 所有參數
        for param in self.vae.parameters():
            param.requires_grad = False

        # 2. UNet 去噪器
        self.unet = UNet2DConditionModel.from_pretrained(
            pretrained_model_name,
            subfolder="unet",
            torch_dtype=torch.float32,  # 使用 float32 訓練更穩定
        )
        self.unet.to(device)

        # 調整 UNet 輸入層以處理單通道灰階影像 + 條件
        self._modify_unet_input_layer()

        # 3. 添加 OCTA 專用適應層
        self.octa_adapter = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.InstanceNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 3, kernel_size=1),  # 輸出3通道，用於VAE
        ).to(device)

        # 4. 噪聲調度器
        self.noise_scheduler = DDPMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            num_train_timesteps=1000,
            clip_sample=False,
        )

        # 5. 推理採樣器
        self.ddim_scheduler = DDIMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            num_train_timesteps=1000,
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )

        # 6. 初始凍結大部分 UNet 層，只訓練最後幾層
        self._freeze_unet_layers(unfreeze_pattern=["up_blocks.3", "down_blocks.0"])

        # 7. 創建一個虛擬的編碼器隱藏狀態，用於交叉注意力
        self.empty_text_embed = torch.zeros(1, 77, 768).to(
            device
        )  # 標準大小：[1, 77, 768]

    def _modify_unet_input_layer(self):
        """修改 UNet 輸入層以適應灰階影像+條件"""
        old_conv = self.unet.conv_in
        self.unet.conv_in = nn.Conv2d(
            in_channels=8,  # 潛空間噪聲 + 條件
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
        ).to(self.device)

        # 使用預訓練權重進行初始化
        with torch.no_grad():
            # 複製舊權重到新通道
            for i in range(2):
                start_idx = i * 4
                self.unet.conv_in.weight[:, start_idx : start_idx + 4, :, :] = (
                    old_conv.weight.clone()
                )
            self.unet.conv_in.bias = old_conv.bias

    def _freeze_unet_layers(self, unfreeze_pattern=None):
        """凍結 UNet 的層，只保留指定模式的層進行訓練"""
        for name, param in self.unet.named_parameters():
            if unfreeze_pattern and any(
                pattern in name for pattern in unfreeze_pattern
            ):
                param.requires_grad = True
                print(f"解凍層: {name}")
            else:
                param.requires_grad = False

    def progressive_unfreeze(self, current_epoch, total_epochs):
        """根據訓練進度逐步解凍更多層"""
        if current_epoch == int(total_epochs * 0.3):  # 30% 的訓練完成
            # 解凍更多層
            self._freeze_unet_layers(
                unfreeze_pattern=[
                    "up_blocks.3",
                    "up_blocks.2",
                    "down_blocks.0",
                    "down_blocks.1",
                    "mid_block",
                ]
            )
            return True
        elif current_epoch == int(total_epochs * 0.6):  # 60% 的訓練完成
            # 進一步解凍
            self._freeze_unet_layers(
                unfreeze_pattern=[
                    "up_blocks.3",
                    "up_blocks.2",
                    "up_blocks.1",
                    "down_blocks.0",
                    "down_blocks.1",
                    "down_blocks.2",
                    "mid_block",
                ]
            )
            return True
        return False

    @torch.no_grad()
    def encode(self, x):
        """編碼圖像到潛在空間"""
        # 將單通道轉換為 3 通道或使用 adapter
        if x.shape[1] == 1:
            # 使用 OCTA 專用適應層
            x = self.octa_adapter(x)

        # 確保值範圍在 [-1, 1]
        x = 2 * x - 1

        # 進行編碼
        latent = self.vae.encode(x).latent_dist.sample()
        latent = latent * 0.18215  # SD 1.4 使用的縮放因子
        return latent

    @torch.no_grad()
    def decode(self, z):
        """從潛在空間解碼回圖像空間"""
        z = z / 0.18215
        image = self.vae.decode(z).sample

        # 對於灰階輸出，取 RGB 的平均值
        if self.out_channels == 1:
            image = image.mean(dim=1, keepdim=True)

        # 轉換回 [0, 1] 範圍
        image = (image + 1) / 2
        return image.clamp(0, 1)

    # 在 forward 方法中修改
    def forward(self, before_images, timesteps, noise=None):
        """
        訓練前向傳播
        - before_images: 治療前的圖像 [B, 1, H, W]
        - timesteps: 噪聲時間步 [B]
        - noise: 可選的預定義噪聲
        """
        # 1. 將輸入圖像編碼到潛在空間
        latents = self.encode(before_images)
        batch_size = before_images.shape[0]

        # 2. 為目標潛變量添加噪聲
        if noise is None:
            noise = torch.randn_like(latents)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # 3. 準備條件輸入 (處理前的影像)
        # 使用 OCTA 適應層處理條件影像
        condition_latents = self.encode(before_images)

        # 4. 將噪聲潛變量和條件拼接
        model_input = torch.cat([noisy_latents, condition_latents], dim=1)

        # 5. 創建動態大小的編碼器隱藏狀態
        encoder_hidden_states = self.empty_text_embed.repeat(batch_size, 1, 1)

        # 6. 預測噪聲
        noise_pred = self.unet(
            model_input,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )[0]

        return noise_pred, latents

    @torch.no_grad()
    def generate(self, before_images, num_inference_steps=50, guidance_scale=3.0):
        """生成治療後的圖像"""
        self.vae.eval()
        self.unet.eval()

        # 準備推理器
        self.ddim_scheduler.set_timesteps(num_inference_steps)

        # 編碼輸入圖像
        condition_latents = self.encode(before_images)
        batch_size = before_images.shape[0]

        # 從噪聲開始
        latents = torch.randn_like(condition_latents)

        # 創建動態大小的編碼器隱藏狀態
        encoder_hidden_states = self.empty_text_embed.repeat(batch_size, 1, 1)

        # 逐步去噪
        for t in self.ddim_scheduler.timesteps:
            # 拼接噪聲和條件
            model_input = torch.cat([latents, condition_latents], dim=1)

            # 預測噪聲
            noise_pred = self.unet(
                model_input,
                t,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False,
            )[0]

            # DDIM 採樣步驟
            latents = self.ddim_scheduler.step(noise_pred, t, latents).prev_sample

        # 解碼到圖像空間
        images = self.decode(latents)
        return images


# -------------------------------------------------
# 3. 評估函數
# -------------------------------------------------
def calculate_ssim(generated, ground_truth):
    """計算結構相似性"""
    # 確保輸入在 [0,1] 範圍內
    generated = generated.clamp(0, 1).cpu().numpy()
    ground_truth = ground_truth.clamp(0, 1).cpu().numpy()

    ssim_sum = 0.0
    for gen, gt in zip(generated, ground_truth):
        gen = np.squeeze(gen)
        gt = np.squeeze(gt)
        ssim_value = ssim(gen, gt, data_range=1.0)
        ssim_sum += ssim_value

    return ssim_sum / generated.shape[0]


def calculate_dice(generated, ground_truth, threshold=0.5):
    """計算 Dice 係數 (血管分割評估)"""
    # 將圖像二值化用於分割評估
    generated = (generated > threshold).float().cpu().numpy()
    ground_truth = (ground_truth > threshold).float().cpu().numpy()

    dice_sum = 0.0
    for gen, gt in zip(generated, ground_truth):
        gen = np.squeeze(gen)
        gt = np.squeeze(gt)

        intersection = np.sum(gen * gt)
        total = np.sum(gen) + np.sum(gt)

        if total == 0:  # 避免除零
            dice = 1.0
        else:
            dice = (2.0 * intersection) / total

        dice_sum += dice

    return dice_sum / generated.shape[0]


def evaluate_model(model, data_loader, device, fold, results_path):
    """完整模型評估"""
    model.eval()
    results = []
    save_dir = os.path.join(results_path, f"fold_{fold}")
    images_dir = os.path.join(save_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    with torch.no_grad():
        for batch_idx, (before, after, image_paths) in enumerate(
            tqdm(data_loader, desc=f"評估 Fold {fold}")
        ):
            before = before.to(device)
            after = after.to(device)

            # 生成圖像
            generated = model.generate(before, num_inference_steps=30)

            # 逐一處理每張圖像
            for i in range(before.size(0)):
                image_name = os.path.splitext(os.path.basename(image_paths[i]))[0]
                single_before = before[i : i + 1]
                single_after = after[i : i + 1]
                single_generated = generated[i : i + 1]

                # 儲存比較圖
                comparison = torch.cat(
                    [single_before, single_generated, single_after], dim=3
                )
                save_image(
                    comparison, os.path.join(images_dir, f"{image_name}_comparison.png")
                )

                # 儲存生成的圖像
                save_image(
                    single_generated,
                    os.path.join(images_dir, f"{image_name}_generated.png"),
                )

                # 計算評估指標
                mse = F.mse_loss(single_generated, single_after).item()
                psnr = 10 * torch.log10(1 / torch.tensor(mse, device=device)).item()
                ssim_value = calculate_ssim(single_generated, single_after)
                dice = calculate_dice(single_generated, single_after)

                # 記錄結果
                results.append(
                    {
                        "image_name": image_name,
                        "mse": mse * 255 * 255,  # 轉換為標準 0-255 範圍的 MSE
                        "psnr": psnr,
                        "ssim": ssim_value,
                        "dice": dice,
                    }
                )

    # 計算平均指標
    avg_mse = np.mean([r["mse"] for r in results])
    avg_psnr = np.mean([r["psnr"] for r in results])
    avg_ssim = np.mean([r["ssim"] for r in results])
    avg_dice = np.mean([r["dice"] for r in results])

    # 記錄到 wandb
    wandb.log(
        {
            f"fold_{fold}/test_metrics/avg_mse": avg_mse,
            f"fold_{fold}/test_metrics/avg_psnr": avg_psnr,
            f"fold_{fold}/test_metrics/avg_ssim": avg_ssim,
            f"fold_{fold}/test_metrics/avg_dice": avg_dice,
        }
    )

    # 保存到 CSV
    results_df = pd.DataFrame(results)
    avg_row = pd.DataFrame(
        [
            {
                "image_name": "Average",
                "mse": avg_mse,
                "psnr": avg_psnr,
                "ssim": avg_ssim,
                "dice": avg_dice,
            }
        ]
    )
    results_df = pd.concat([results_df, avg_row], ignore_index=True)

    csv_path = os.path.join(save_dir, "evaluation_results.csv")
    results_df.to_csv(csv_path, index=False, float_format="%.4f")

    return {"mse": avg_mse, "psnr": avg_psnr, "ssim": avg_ssim, "dice": avg_dice}


# -------------------------------------------------
# 4. 訓練函數 - 分層微調策略
# -------------------------------------------------
def train_model(
    model,
    train_loader,
    val_loader,
    device,
    fold,
    num_epochs,
    checkpoint_dir,
    samples_dir,
    patience=15,
    accumulation_steps=1,  # 梯度累積步數
):
    """訓練模型 - 遷移學習策略"""
    best_val_dice = -float("inf")
    best_val_epoch = 0
    best_val_model_state = None
    best_val_metrics = None
    patience_counter = 0

    # 為不同層設置不同學習率
    param_groups = [
        # OCTA 適應層使用較高學習率
        {"params": model.octa_adapter.parameters(), "lr": 5e-5},
        # UNet 解凍層使用中等學習率
        {
            "params": [p for n, p in model.unet.named_parameters() if p.requires_grad],
            "lr": 2e-5,
        },
    ]

    # 優化器設置
    optimizer = optim.AdamW(param_groups, weight_decay=1e-6)

    # 學習率調度器 - 余弦退火
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    # 建立樣本目錄
    os.makedirs(os.path.join(samples_dir, f"fold_{fold}"), exist_ok=True)

    print(f"\n開始訓練 Fold {fold}")

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = []
        optimizer.zero_grad()  # 初始化梯度

        # 檢查是否解凍更多層
        if model.progressive_unfreeze(epoch, num_epochs):
            print(f"\n[Epoch {epoch+1}] 已解凍更多層")
            # 重新構建優化器以包含新解凍的參數
            param_groups = [
                {"params": model.octa_adapter.parameters(), "lr": 5e-5},
                {
                    "params": [
                        p for n, p in model.unet.named_parameters() if p.requires_grad
                    ],
                    "lr": 1e-5,
                },
            ]
            optimizer = optim.AdamW(param_groups, weight_decay=1e-6)
            lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=num_epochs - epoch, eta_min=1e-6
            )

        train_bar = tqdm(
            train_loader, desc=f"[Fold {fold}] Epoch {epoch+1}/{num_epochs}"
        )

        # 訓練循環
        for batch_idx, (before, after, _) in enumerate(train_bar):
            before = before.to(device)
            after = after.to(device)

            # 將後治療圖像編碼到潛在空間
            with torch.no_grad():
                target_latents = model.encode(after)

            # 隨機採樣噪聲時間步
            batch_size = before.shape[0]
            timesteps = torch.randint(
                0,
                model.noise_scheduler.num_train_timesteps,
                (batch_size,),
                device=device,
            ).long()

            # 生成隨機噪聲
            noise = torch.randn_like(target_latents)

            # 噪聲影像
            noisy_latents = model.noise_scheduler.add_noise(
                target_latents, noise, timesteps
            )

            # 獲取模型的噪聲預測和生成潛變量
            noise_pred, pred_latents = model(before, timesteps, noise)

            # 計算損失 - 噪聲預測損失
            mse_loss = F.mse_loss(noise_pred, noise)

            # 解碼生成的圖像以計算圖像空間損失
            with torch.no_grad():
                generated_images = model.decode(pred_latents)

            # SSIM 損失 - 促進結構相似性
            # 改為直接使用函數而非類別實例
            gen_after_ssim_loss = 1.0 - ssim_loss(
                generated_images, after, window_size=11, reduction="mean"
            )

            # 複合損失
            loss = mse_loss + 0.5 * gen_after_ssim_loss

            # 梯度累積
            loss = loss / accumulation_steps
            loss.backward()

            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(
                train_loader
            ):
                # 梯度裁剪防止爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            # 記錄損失
            epoch_losses.append(loss.item() * accumulation_steps)

            # 更新進度條
            train_bar.set_postfix(
                {
                    "Loss": f"{loss.item() * accumulation_steps:.4f}",
                    "MSE": f"{mse_loss.item():.4f}",
                    "SSIM": f"{gen_after_ssim_loss.item():.4f}",
                }
            )

        # 調整學習率
        lr_scheduler.step()

        # 計算平均損失
        avg_loss = np.mean(epoch_losses)

        # 記錄到 wandb
        wandb.log(
            {
                f"fold_{fold}/epoch": epoch + 1,
                f"fold_{fold}/train_loss": avg_loss,
                f"fold_{fold}/learning_rate": optimizer.param_groups[0]["lr"],
            }
        )

        # 驗證階段 - 每 5 個 epoch 或最後一個 epoch
        if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
            model.eval()
            val_metrics = []

            with torch.no_grad():
                val_bar = tqdm(val_loader, desc="驗證中")
                for before, after, _ in val_bar:
                    before = before.to(device)
                    after = after.to(device)

                    # 生成治療後影像
                    generated = model.generate(before, num_inference_steps=30)

                    # 計算各種指標
                    mse = F.mse_loss(generated, after).item()
                    psnr = 10 * torch.log10(1 / torch.tensor(mse, device=device)).item()
                    ssim_value = calculate_ssim(generated, after)
                    dice_value = calculate_dice(generated, after)

                    val_metrics.append([mse * 255 * 255, psnr, ssim_value, dice_value])

            # 計算平均指標
            avg_metrics = np.mean(val_metrics, axis=0)  # [mse, psnr, ssim, dice]
            current_val_metrics = {
                "mse": avg_metrics[0],
                "psnr": avg_metrics[1],
                "ssim": avg_metrics[2],
                "dice": avg_metrics[3],
            }

            # 記錄驗證指標
            wandb.log(
                {
                    f"fold_{fold}/val_mse": avg_metrics[0],
                    f"fold_{fold}/val_psnr": avg_metrics[1],
                    f"fold_{fold}/val_ssim": avg_metrics[2],
                    f"fold_{fold}/val_dice": avg_metrics[3],
                }
            )

            # 檢查是否是最佳模型（基於 Dice 係數）
            if avg_metrics[3] > best_val_dice:
                best_val_dice = avg_metrics[3]
                best_val_epoch = epoch + 1
                best_val_model_state = copy.deepcopy(model.state_dict())
                best_val_metrics = current_val_metrics
                patience_counter = 0

                print(f"\n[Fold {fold}] 在 Epoch {epoch+1} 找到新的最佳模型!")
                print(
                    f"Dice={best_val_dice:.4f}, MSE={avg_metrics[0]:.4f}, "
                    f"PSNR={avg_metrics[1]:.4f}, SSIM={avg_metrics[2]:.4f}"
                )
            else:
                patience_counter += 1

            # 檢查早停
            if patience_counter >= patience:
                print(f"\n[Fold {fold}] 已達到早停條件 ({patience} epochs 無改善)。")
                break

        # 每 10 個 epoch 儲存一次權重
        if (epoch + 1) % 10 == 0:
            date_str = datetime.now().strftime("%m%d_%H%M")
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f"fold{fold}_checkpoint_epoch_{epoch+1}_dice_{best_val_dice:.4f}_{date_str}.pth",
            )
            torch.save(model.state_dict(), checkpoint_path)
            print(
                f"\n[Fold {fold}] 已儲存 Epoch {epoch+1} 的權重檔至: {checkpoint_path}"
            )

        # 每 50 個 epoch 儲存一次樣本
        if (epoch + 1) % 50 == 0:
            print(f"\n[Fold {fold}] 儲存 Epoch {epoch+1} 的樣本...")
            with torch.no_grad():
                sample_batch = next(iter(val_loader))
                sample_before = sample_batch[0][:4].to(device)  # 輸入影像
                sample_after = sample_batch[1][:4].to(device)  # 目標影像
                sample_generated = model.generate(
                    sample_before, num_inference_steps=30
                )  # 生成的影像

                # 拼接比較
                sample_images = torch.cat(
                    [sample_before, sample_generated, sample_after], dim=0
                )

                save_path = os.path.join(
                    samples_dir, f"fold_{fold}", f"epoch_{epoch+1}.png"
                )
                save_image(sample_images, save_path, nrow=4)

                # 記錄到 wandb
                wandb.log(
                    {
                        f"fold_{fold}/samples": wandb.Image(
                            save_path, caption=f"Fold {fold}, Epoch {epoch+1}"
                        )
                    }
                )

    return best_val_model_state, best_val_dice, best_val_epoch, best_val_metrics


# -------------------------------------------------
# 5. 主函數 - K折交叉驗證
# -------------------------------------------------
# def main(args=None):
#     # 解析參數
#     if args is None:
#         # 解析參數
#         parser = argparse.ArgumentParser(description="OCTA 影像遷移學習擴散模型訓練")
#         parser.add_argument("--epochs", type=int, default=100, help="訓練回合數")
#         parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
#         parser.add_argument(
#             "--pretrained",
#             type=str,
#             default="CompVis/stable-diffusion-v1-4",
#             help="預訓練模型路徑",
#         )
#         parser.add_argument("--folds", type=int, default=5, help="交叉驗證折數")
#         parser.add_argument(
#             "--project_name",
#             type=str,
#             default="OCTA_Transfer_Diffusion",
#             help="W&B 專案名稱",
#         )
#         parser.add_argument("--patience", type=int, default=15, help="早停耐心值")
#         parser.add_argument(
#             "--accumulation_steps", type=int, default=2, help="梯度累積步數"
#         )
#         parser.add_argument("--seed", type=int, default=42, help="隨機種子")
#         args = parser.parse_args()

#     # 設置隨機種子
#     set_seed(args.seed)

#     # 設定路徑
#     date = datetime.now().strftime("%Y%m%d")
#     exp_name = f"{date}_OCTADiffusion_{args.epochs}epochs_transfer"

#     # 建立唯一資料夾
#     results_path = get_unique_folder_name(f"./Diffusion_exp_results/results/{exp_name}")
#     samples_path = get_unique_folder_name(f"./Diffusion_exp_results/samples/{exp_name}")
#     checkpoint_path = get_unique_folder_name(f"./Diffusion_exp_results/checkpoints/{exp_name}")

#     for path in [results_path, samples_path, checkpoint_path]:
#         os.makedirs(path, exist_ok=True)

#     print(f"將使用以下資料夾:")
#     print(f"結果: {results_path}")
#     print(f"樣本: {samples_path}")
#     print(f"權重: {checkpoint_path}")

#     # 初始化 W&B
#     wandb.init(
#         project=args.project_name,
#         name=exp_name,
#         config={
#             "architecture": "OCTADiffusion (Transfer Learning)",
#             "dataset": "OCTA_medical_dataset",
#             "epochs": args.epochs,
#             "batch_size": args.batch_size,
#             "pretrained_model": args.pretrained,
#             "n_folds": args.folds,
#             "patience": args.patience,
#             "accumulation_steps": args.accumulation_steps,
#             "seed": args.seed,
#         },
#     )

#     # 選擇設備
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"使用設備: {device}")

#     # 設定轉換
#     train_transform = transforms.Compose(
#         [
#             transforms.Resize((256, 256)),  # SD 期望 8 的倍數
#             transforms.RandomHorizontalFlip(p=0.5),
#             transforms.RandomVerticalFlip(p=0.5),
#             transforms.ToTensor(),
#             transforms.Normalize((0.5,), (0.5,)),  # SD 期望 [-1, 1] 的輸入範圍
#         ]
#     )

#     val_test_transform = transforms.Compose(
#         [
#             transforms.Resize((256, 256)),
#             transforms.ToTensor(),
#             transforms.Normalize((0.5,), (0.5,)),
#         ]
#     )

#     # 建立基礎資料集
#     base_dataset = OCTADataset(
#         before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
#         after_dir="../../Data/PCV_20250320/ground_truth/filled",
#         transform=None,
#     )

#     # K折交叉驗證
#     k_folds = args.folds
#     kf = KFold(n_splits=k_folds, shuffle=True, random_state=args.seed)
#     dataset_size = len(base_dataset)
#     indices = list(range(dataset_size))

#     # 記錄全局最佳
#     best_overall_dice = 0
#     best_overall_fold = 0
#     final_model_states = {}
#     fold_test_results = {"dice": [], "mse": [], "psnr": [], "ssim": []}

#     # 開始 K 折交叉驗證
#     for fold, (train_val_idx, test_idx) in enumerate(kf.split(indices), 1):
#         print(f"\n{'='*50}")
#         print(f"開始 Fold {fold}/{args.folds}")
#         print(f"{'='*50}")
#         wandb.log({"current_fold": fold})

#         # 分割訓練集和驗證集
#         train_idx, val_idx = train_test_split(
#             train_val_idx, test_size=0.2, random_state=args.seed
#         )

#         # 建立資料集
#         train_dataset = OCTADatasetWithAug(
#             before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
#             after_dir="../../Data/PCV_20250320/ground_truth/filled",
#             transform=train_transform,
#             aug_factor=5,  # 每個原始圖像生成 5 個增強版本
#             indices=train_idx,
#         )

#         val_dataset = OCTADataset(
#             before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
#             after_dir="../../Data/PCV_20250320/ground_truth/filled",
#             transform=val_test_transform,
#         )

#         test_dataset = OCTADataset(
#             before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
#             after_dir="../../Data/PCV_20250320/ground_truth/filled",
#             transform=val_test_transform,
#         )

#         # 準備採樣器
#         val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)
#         test_sampler = torch.utils.data.SubsetRandomSampler(test_idx)

#         # 建立資料載入器
#         train_loader = DataLoader(
#             train_dataset,
#             batch_size=args.batch_size,
#             shuffle=True,
#             num_workers=4,
#             pin_memory=True,
#         )

#         val_loader = DataLoader(
#             val_dataset,
#             batch_size=args.batch_size,
#             sampler=val_sampler,
#             num_workers=4,
#             pin_memory=True,
#         )

#         test_loader = DataLoader(
#             test_dataset,
#             batch_size=args.batch_size,
#             sampler=test_sampler,
#             num_workers=4,
#             pin_memory=True,
#         )

#         print(
#             f"資料集大小: 訓練集={len(train_dataset)}, 驗證集={len(val_idx)}, 測試集={len(test_idx)}"
#         )

#         # 初始化模型
#         model = OCTADiffusionModel(
#             in_channels=1,
#             out_channels=1,
#             pretrained_model_name=args.pretrained,
#             device=device,
#         ).to(device)

#         # 訓練模型
#         best_state, best_dice, best_epoch, best_metrics = train_model(
#             model=model,
#             train_loader=train_loader,
#             val_loader=val_loader,
#             device=device,
#             fold=fold,
#             num_epochs=args.epochs,
#             checkpoint_dir=checkpoint_path,
#             samples_dir=samples_path,
#             patience=args.patience,
#             accumulation_steps=args.accumulation_steps,
#         )

#         # 保存最佳模型狀態
#         final_model_states[fold] = (best_state, best_dice, best_epoch, best_metrics)

#         # 測試最佳模型
#         print(f"\n開始評估 Fold {fold} 的測試集效能...")
#         model.load_state_dict(best_state)
#         test_result = evaluate_model(
#             model=model,
#             data_loader=test_loader,
#             device=device,
#             fold=fold,
#             results_path=results_path,
#         )

#         # 記錄測試結果
#         for metric in ["dice", "mse", "psnr", "ssim"]:
#             fold_test_results[metric].append(test_result[metric])

#         wandb.log({f"fold_{fold}/test_dice": test_result["dice"]})
#         print(f"Fold {fold} 測試集 Dice: {test_result['dice']:.4f}")

#         # 更新全局最佳
#         if best_dice > best_overall_dice:
#             best_overall_dice = best_dice
#             best_overall_fold = fold
#             print(
#                 f"\n[Info] 更新最佳模型! Fold {fold}, Epoch {best_epoch}, Dice={best_overall_dice:.4f}"
#             )

#     # 計算和記錄最終統計
#     metrics_stats = {}
#     for metric in ["dice", "mse", "psnr", "ssim"]:
#         avg_value = np.mean(fold_test_results[metric])
#         std_value = np.std(fold_test_results[metric])
#         metrics_stats[f"avg_{metric}"] = avg_value
#         metrics_stats[f"std_{metric}"] = std_value
#         print(f"\n{metric.upper()} - 平均值: {avg_value:.4f}, 標準差: {std_value:.4f}")

#     # 建立和儲存統計報告
#     df = pd.DataFrame(
#         {
#             "fold": list(range(1, k_folds + 1)),
#             "test_dice": fold_test_results["dice"],
#             "test_mse": fold_test_results["mse"],
#             "test_psnr": fold_test_results["psnr"],
#             "test_ssim": fold_test_results["ssim"],
#         }
#     )

#     # 添加統計行
#     avg_row = pd.DataFrame(
#         {
#             "fold": ["average"],
#             "test_dice": [metrics_stats["avg_dice"]],
#             "test_mse": [metrics_stats["avg_mse"]],
#             "test_psnr": [metrics_stats["avg_psnr"]],
#             "test_ssim": [metrics_stats["avg_ssim"]],
#         }
#     )

#     std_row = pd.DataFrame(
#         {
#             "fold": ["std"],
#             "test_dice": [metrics_stats["std_dice"]],
#             "test_mse": [metrics_stats["std_mse"]],
#             "test_psnr": [metrics_stats["std_psnr"]],
#             "test_ssim": [metrics_stats["std_ssim"]],
#         }
#     )

#     # 合併並儲存
#     df = pd.concat([df, avg_row, std_row], ignore_index=True)
#     date_str = datetime.now().strftime("%m%d_%H%M")
#     csv_path = os.path.join(results_path, f"all_fold_results_{date_str}.csv")
#     df.to_csv(csv_path, index=False)
#     print(f"已將所有 fold 的測試結果寫入: {csv_path}")

#     # 儲存最佳模型
#     best_fold_data = final_model_states[best_overall_fold]
#     best_model_path = os.path.join(
#         checkpoint_path,
#         f"best_model_fold_{best_overall_fold}_epoch_{best_fold_data[2]}_dice_{best_fold_data[1]:.4f}.pth",
#     )
#     torch.save(best_fold_data[0], best_model_path)

#     print(f"\n訓練完成!")
#     print(
#         f"最佳模型來自 Fold {best_overall_fold}, "
#         f"Epoch {best_fold_data[2]}, Dice={best_fold_data[1]:.4f}"
#     )
#     print(f"最佳模型已儲存: {best_model_path}")

#     # 最終記錄
#     wandb.log(
#         {
#             "best_model_path": best_model_path,
#             "best_fold": best_overall_fold,
#             "best_dice": best_overall_dice,
#             "avg_test_dice": metrics_stats["avg_dice"],
#             "std_test_dice": metrics_stats["std_dice"],
#             "avg_test_psnr": metrics_stats["avg_psnr"],
#             "std_test_psnr": metrics_stats["std_psnr"],
#             "avg_test_ssim": metrics_stats["avg_ssim"],
#             "std_test_ssim": metrics_stats["std_ssim"],
#         }
#     )

#     wandb.finish()
#     return metrics_stats


# -------------------------------------------------
# 不做k-fold
def main(args=None):
    # 解析參數
    if args is None:
        # 解析參數
        parser = argparse.ArgumentParser(description="OCTA 影像遷移學習擴散模型訓練")
        parser.add_argument("--epochs", type=int, default=100, help="訓練回合數")
        parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
        parser.add_argument(
            "--pretrained",
            type=str,
            default="CompVis/stable-diffusion-v1-4",
            help="預訓練模型路徑",
        )
        parser.add_argument(
            "--project_name",
            type=str,
            default="OCTA_Transfer_Diffusion",
            help="W&B 專案名稱",
        )
        parser.add_argument("--patience", type=int, default=15, help="早停耐心值")
        parser.add_argument(
            "--accumulation_steps", type=int, default=2, help="梯度累積步數"
        )
        parser.add_argument("--seed", type=int, default=42, help="隨機種子")
        parser.add_argument("--train_ratio", type=float, default=0.7, help="訓練集比例")
        parser.add_argument("--val_ratio", type=float, default=0.15, help="驗證集比例")
        args = parser.parse_args()

    # 設置隨機種子
    set_seed(args.seed)

    # 設定路徑
    date = datetime.now().strftime("%Y%m%d")
    exp_name = f"{date}_Diffusion_{args.pretrained}_{args.epochs}epochs_no_kfold"

    # 建立唯一資料夾
    results_path = get_unique_folder_name(f"./Diffusion_exp_results/results/{exp_name}")
    samples_path = get_unique_folder_name(f"./Diffusion_exp_results/samples/{exp_name}")
    checkpoint_path = get_unique_folder_name(
        f"./Diffusion_exp_results/checkpoints/{exp_name}"
    )

    for path in [results_path, samples_path, checkpoint_path]:
        os.makedirs(path, exist_ok=True)

    print(f"將使用以下資料夾:")
    print(f"結果: {results_path}")
    print(f"樣本: {samples_path}")
    print(f"權重: {checkpoint_path}")

    # 初始化 W&B
    wandb.init(
        project=args.project_name,
        name=exp_name,
        config={
            "architecture": "OCTADiffusion (Transfer Learning)",
            "dataset": "OCTA_medical_dataset",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "pretrained_model": args.pretrained,
            "patience": args.patience,
            "accumulation_steps": args.accumulation_steps,
            "seed": args.seed,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
        },
    )

    # 選擇設備
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")

    # 設定轉換
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),  # SD 期望 8 的倍數
            transforms.RandomHorizontalFlip(p=0.5),
            # transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),  # SD 期望 [-1, 1] 的輸入範圍
        ]
    )

    val_test_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # 建立基礎資料集
    base_dataset = OCTADataset(
        before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
        after_dir="../../Data/PCV_20250320/ground_truth/filled",
        transform=None,
    )

    # 直接劃分數據集為訓練集、驗證集和測試集
    dataset_size = len(base_dataset)
    indices = list(range(dataset_size))
    np.random.shuffle(indices)

    train_end = int(args.train_ratio * dataset_size)
    val_end = train_end + int(args.val_ratio * dataset_size)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    # 建立資料集
    train_dataset = OCTADatasetWithAug(
        before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
        after_dir="../../Data/PCV_20250320/ground_truth/filled",
        transform=train_transform,
        aug_factor=5,  # 每個原始圖像生成 5 個增強版本
        indices=train_indices,
    )

    val_dataset = OCTADataset(
        before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
        after_dir="../../Data/PCV_20250320/ground_truth/filled",
        transform=val_test_transform,
    )

    test_dataset = OCTADataset(
        before_dir="../../Data/PCV_20250320/have_label_dataset_preCC/and_images",
        after_dir="../../Data/PCV_20250320/ground_truth/filled",
        transform=val_test_transform,
    )

    # 準備採樣器
    val_sampler = torch.utils.data.SubsetRandomSampler(val_indices)
    test_sampler = torch.utils.data.SubsetRandomSampler(test_indices)

    # 建立資料載入器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=4,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        sampler=test_sampler,
        num_workers=4,
        pin_memory=True,
    )

    print(
        f"資料集大小: 訓練集={len(train_dataset)}, 驗證集={len(val_indices)}, 測試集={len(test_indices)}"
    )

    # 初始化模型
    model = OCTADiffusionModel(
        in_channels=1,
        out_channels=1,
        pretrained_model_name=args.pretrained,
        device=device,
    ).to(device)

    # 訓練模型 - 不再使用 fold
    best_state, best_dice, best_epoch, best_metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        fold=1,  # 將 fold 設為固定值，例如 1
        num_epochs=args.epochs,
        checkpoint_dir=checkpoint_path,
        samples_dir=samples_path,
        patience=args.patience,
        accumulation_steps=args.accumulation_steps,
    )

    # 測試最佳模型
    print(f"\n開始評估測試集效能...")
    model.load_state_dict(best_state)
    test_result = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=device,
        fold=1,  # 將 fold 設為固定值，例如 1
        results_path=results_path,
    )

    # 記錄測試結果
    print(
        f"測試集結果: Dice={test_result['dice']:.4f}, MSE={test_result['mse']:.4f}, "
        f"PSNR={test_result['psnr']:.4f}, SSIM={test_result['ssim']:.4f}"
    )

    wandb.log(
        {
            "test_dice": test_result["dice"],
            "test_mse": test_result["mse"],
            "test_psnr": test_result["psnr"],
            "test_ssim": test_result["ssim"],
        }
    )

    # 儲存最佳模型
    best_model_path = os.path.join(
        checkpoint_path,
        f"best_model_epoch_{best_epoch}_dice_{best_dice:.4f}.pth",
    )
    torch.save(best_state, best_model_path)

    print(f"\n訓練完成!")
    print(f"最佳模型來自 Epoch {best_epoch}, Dice={best_dice:.4f}")
    print(f"最佳模型已儲存: {best_model_path}")

    # 最終記錄
    wandb.log(
        {
            "best_model_path": best_model_path,
            "best_epoch": best_epoch,
            "best_dice": best_dice,
        }
    )

    wandb.finish()
    return test_result


if __name__ == "__main__":
    main()
