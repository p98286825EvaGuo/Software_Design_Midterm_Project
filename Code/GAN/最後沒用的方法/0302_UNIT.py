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
        before_image = Image.open(pair["before"]).convert("L")
        after_image = Image.open(pair["after"]).convert("L")

        if self.transform:
            before_image = self.transform(before_image)
            after_image = self.transform(after_image)

        return before_image, after_image, pair["before"]

# -------------------------------------------------
# 2. UNIT 模型架構：編碼器、解碼器和共享層
# -------------------------------------------------
class ResBlock(nn.Module):
    """残差块"""
    def __init__(self, dim, norm_layer=nn.InstanceNorm2d):
        super(ResBlock, self).__init__()
        self.model = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            norm_layer(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            norm_layer(dim)
        )
    
    def forward(self, x):
        return x + self.model(x)

class Encoder(nn.Module):
    """編碼器：將圖像映射到共享潛變量空間"""
    def __init__(self, input_nc=1, ngf=64, n_downsampling=2, n_blocks=4, norm_layer=nn.InstanceNorm2d):
        super(Encoder, self).__init__()
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            norm_layer(ngf),
            nn.ReLU(True)
        ]
        
        # 下采样
        for i in range(n_downsampling):
            mult = 2**i
            model += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1),
                norm_layer(ngf * mult * 2),
                nn.ReLU(True)
            ]
        
        # ResBlock（共享内容編碼器）
        mult = 2**n_downsampling
        for i in range(n_blocks):
            model += [ResBlock(ngf * mult, norm_layer)]
            
        self.model = nn.Sequential(*model)
    
    def forward(self, x):
        return self.model(x)

class ResBlockDecoder(nn.Module):
    """解碼器中的殘差塊"""
    def __init__(self, dim, norm_layer=nn.InstanceNorm2d):
        super(ResBlockDecoder, self).__init__()
        self.model = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            norm_layer(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            norm_layer(dim)
        )
    
    def forward(self, x):
        return x + self.model(x)

class ContentEncoder(nn.Module):
    """內容編碼器：提取圖像內容特徵"""
    def __init__(self, input_nc=1, ngf=64, n_downsampling=2, n_blocks=4, norm_layer=nn.InstanceNorm2d):
        super(ContentEncoder, self).__init__()
        self.encoder = Encoder(input_nc, ngf, n_downsampling, n_blocks, norm_layer)
        
    def forward(self, x):
        return self.encoder(x)

class StyleEncoder(nn.Module):
    """風格編碼器：提取圖像風格特徵，生成均值和方差"""
    def __init__(self, input_nc=1, ngf=64, n_downsampling=2, n_blocks=4, norm_layer=nn.InstanceNorm2d):
        super(StyleEncoder, self).__init__()
        self.encoder = Encoder(input_nc, ngf, n_downsampling, n_blocks, norm_layer)
        
        # 共享潛變量的通道數
        ndf = ngf * (2**n_downsampling)
        
        # 生成均值和對數方差的全連接層
        self.fc_mu = nn.Conv2d(ndf, ndf, kernel_size=1, stride=1, padding=0)
        self.fc_logvar = nn.Conv2d(ndf, ndf, kernel_size=1, stride=1, padding=0)
        
    def forward(self, x):
        shared_features = self.encoder(x)
        mu = self.fc_mu(shared_features)
        logvar = self.fc_logvar(shared_features)
        return mu, logvar

class Decoder(nn.Module):
    """解碼器：將潛變量映射回圖像空間"""
    def __init__(self, output_nc=1, ngf=64, n_downsampling=2, n_blocks=4, norm_layer=nn.InstanceNorm2d):
        super(Decoder, self).__init__()
        
        mult = 2**n_downsampling
        model = []
        
        # ResBlock
        for i in range(n_blocks):
            model += [ResBlockDecoder(ngf * mult, norm_layer)]
        
        # 上采样
        for i in range(n_downsampling):
            mult = 2**(n_downsampling - i)
            model += [
                nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1, output_padding=1),
                norm_layer(int(ngf * mult / 2)),
                nn.ReLU(True)
            ]
        
        # 輸出層
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()
        ]
        
        self.model = nn.Sequential(*model)
    
    def forward(self, x):
        return self.model(x)

class UNITGenerator(nn.Module):
    """UNIT 生成器：包含双編碼器和解碼器"""
    def __init__(self, input_nc=1, output_nc=1, ngf=64, ndf=64, latent_size=256, n_downsampling=2, n_blocks=4):
        super(UNITGenerator, self).__init__()
        
        norm_layer = nn.InstanceNorm2d
        
        # 內容編碼器
        self.content_encoder_A = ContentEncoder(input_nc, ngf, n_downsampling, n_blocks, norm_layer)
        self.content_encoder_B = ContentEncoder(input_nc, ngf, n_downsampling, n_blocks, norm_layer)
        
        # 風格編碼器
        self.style_encoder_A = StyleEncoder(input_nc, ngf, n_downsampling, n_blocks, norm_layer)
        self.style_encoder_B = StyleEncoder(input_nc, ngf, n_downsampling, n_blocks, norm_layer)
        
        # 解碼器
        self.decoder_A = Decoder(output_nc, ngf, n_downsampling, n_blocks, norm_layer)
        self.decoder_B = Decoder(output_nc, ngf, n_downsampling, n_blocks, norm_layer)
        
    def encode_A(self, image_A):
        """编码A域图像"""
        content_A = self.content_encoder_A(image_A)
        mu_A, logvar_A = self.style_encoder_A(image_A)
        return content_A, mu_A, logvar_A
    
    def encode_B(self, image_B):
        """编码B域图像"""
        content_B = self.content_encoder_B(image_B)
        mu_B, logvar_B = self.style_encoder_B(image_B)
        return content_B, mu_B, logvar_B
    
    def decode_A(self, content, mu=None, logvar=None):
        """解码为A域图像"""
        if mu is not None and logvar is not None:
            z = self.reparameterize(mu, logvar)
            content = content + z
        return self.decoder_A(content)
    
    def decode_B(self, content, mu=None, logvar=None):
        """解码为B域图像"""
        if mu is not None and logvar is not None:
            z = self.reparameterize(mu, logvar)
            content = content + z
        return self.decoder_B(content)
    
    def reparameterize(self, mu, logvar):
        """重参数化技巧：采样隐变量"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps.mul(std) + mu
    
    def forward(self, image_A, image_B=None, mode='train'):
        """前向传播"""
        if mode == 'train':
            # 训练模式：進行完整的重建和翻译
            # A -> B -> A
            content_A, mu_A, logvar_A = self.encode_A(image_A)
            image_A_recon = self.decode_A(content_A, mu_A, logvar_A)
            content_A_prime = self.content_encoder_B(image_A)
            image_AB = self.decode_B(content_A_prime)
            content_AB, mu_AB, logvar_AB = self.encode_B(image_AB)
            image_ABA = self.decode_A(content_AB)
            
            # B -> A -> B
            content_B, mu_B, logvar_B = self.encode_B(image_B)
            image_B_recon = self.decode_B(content_B, mu_B, logvar_B)
            content_B_prime = self.content_encoder_A(image_B)
            image_BA = self.decode_A(content_B_prime)
            content_BA, mu_BA, logvar_BA = self.encode_A(image_BA)
            image_BAB = self.decode_B(content_BA)
            
            return {
                'image_A_recon': image_A_recon,
                'image_B_recon': image_B_recon,
                'image_AB': image_AB,
                'image_BA': image_BA,
                'image_ABA': image_ABA,
                'image_BAB': image_BAB,
                'mu_A': mu_A, 'logvar_A': logvar_A,
                'mu_B': mu_B, 'logvar_B': logvar_B
            }
        
        elif mode == 'translate_A_to_B':
            # A -> B 转换模式
            content_A = self.content_encoder_A(image_A)
            return self.decode_B(content_A)
        
        elif mode == 'translate_B_to_A':
            # B -> A 转换模式
            content_B = self.content_encoder_B(image_A)
            return self.decode_A(content_B)
        
        elif mode == 'reconstruct_A':
            # A重建
            content_A, mu_A, logvar_A = self.encode_A(image_A)
            return self.decode_A(content_A, mu_A, logvar_A)
        
        elif mode == 'reconstruct_B':
            # B重建
            content_B, mu_B, logvar_B = self.encode_B(image_A)
            return self.decode_B(content_B, mu_B, logvar_B)

# -------------------------------------------------
# 3. UNIT 判别器
# -------------------------------------------------
class UNITDiscriminator(nn.Module):
    """UNIT 判别器 - 与 pix2pixHD 相似但更加简化"""
    def __init__(self, input_nc=1, ndf=64, n_layers=3, norm_layer=nn.InstanceNorm2d):
        super(UNITDiscriminator, self).__init__()
        
        kw = 4
        padw = 1
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True)
        ]
        
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]
        
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]
        
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)
        ]
        
        self.model = nn.Sequential(*sequence)
    
    def forward(self, input):
        return self.model(input)

# -------------------------------------------------
# 4. 工具函式 (SSIM, Dice, evaluate_model)
# -------------------------------------------------
def preprocess_images(generated, ground_truth):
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

def evaluate_model(model, data_loader, device, fold, test_results_path):
    model.eval()
    results = []
    save_dir = f"{test_results_path}/fold_{fold}"
    images_dir = os.path.join(save_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    with torch.no_grad():
        for batch_idx, (before, after, image_paths) in enumerate(
            tqdm(data_loader, desc=f"評估測試集 Fold {fold}")
        ):
            before = before.to(device)
            after = after.to(device)
            
            # 使用A->B翻译模式
            generated = model(before, mode='translate_A_to_B')

            for i in range(before.size(0)):
                image_name = os.path.splitext(os.path.basename(image_paths[i]))[0]
                single_before = before[i:i+1]
                single_after = after[i:i+1]
                single_generated = generated[i:i+1]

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

                # 計算評估指標
                mse = nn.MSELoss()(single_generated, single_after).item()
                mse_255 = nn.MSELoss()(
                    single_generated * 255, single_after * 255
                ).item()
                psnr = 10 * torch.log10(1 / torch.tensor(mse)).item()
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

    # 計算平均指標
    avg_mse = np.mean([r["mse"] for r in results])
    avg_psnr = np.mean([r["psnr"] for r in results])
    avg_ssim = np.mean([r["ssim"] for r in results])
    avg_dice = np.mean([r["dice"] for r in results])
    avg_results = {"mse": avg_mse, "psnr": avg_psnr, "ssim": avg_ssim, "dice": avg_dice}

    wandb.log(
        {
            f"fold_{fold}/test_metrics/avg_mse": avg_mse,
            f"fold_{fold}/test_metrics/avg_psnr": avg_psnr,
            f"fold_{fold}/test_metrics/avg_ssim": avg_ssim,
            f"fold_{fold}/test_metrics/avg_dice": avg_dice,
        }
    )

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
    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer("real_label", torch.tensor(target_real_label))
        self.register_buffer("fake_label", torch.tensor(target_fake_label))
        self.loss = nn.BCEWithLogitsLoss()

    def get_target_tensor(self, prediction, target_is_real):
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)

    def __call__(self, prediction, target_is_real):
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        return self.loss(prediction, target_tensor)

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

def kl_divergence_loss(mu, logvar):
    """KL散度损失 - VAE中的正则化项"""
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return kld

# -------------------------------------------------
# 6. 訓練函式
# -------------------------------------------------
def train_model(
    generator,
    disc_A,
    disc_B,
    train_loader,
    val_loader,
    num_epochs,
    device,
    fold,
    checkpoint_dir,
    samples_dir,
    weight_recon,
    weight_kl,
    weight_cycle,
    weight_dice
):
    best_val_dice = -float("inf")
    best_val_epoch = 0
    best_val_model_state = None
    best_val_metrics = None
    dice_compare_threshold = int(num_epochs * 0.75)  # 計算 75% 的 epoch 數

    # 初始化損失函數
    criterion_gan = GANLoss().to(device)
    criterion_recon = nn.L1Loss()
    criterion_dice = DiceLoss().to(device)

    # 優化器
    optimizer_g = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_d_A = optim.Adam(disc_A.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_d_B = optim.Adam(disc_B.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    os.makedirs(f"{samples_dir}/fold_{fold}", exist_ok=True)

    print(f"\n開始訓練 Fold {fold}")
    final_dice = 0

    for epoch in range(num_epochs):
        generator.train()
        disc_A.train()
        disc_B.train()

        epoch_g_losses = []
        epoch_d_a_losses = []
        epoch_d_b_losses = []

        train_bar = tqdm(
            train_loader, desc=f"[Fold {fold}] Epoch {epoch+1}/{num_epochs}"
        )

        for i, (before, after, _) in enumerate(train_bar):
            before = before.to(device)  # 域 A 图像
            after = after.to(device)   # 域 B 图像
            batch_size = before.size(0)

            # ---- (1) 訓練判別器 A ----
            optimizer_d_A.zero_grad()
            
            # 真實样本
            pred_real_A = disc_A(after)
            loss_d_real_A = criterion_gan(pred_real_A, True)
            
            # 虛假样本
            with torch.no_grad():
                fake_A = generator(before, after, mode='train')['image_BA']
            pred_fake_A = disc_A(fake_A.detach())
            loss_d_fake_A = criterion_gan(pred_fake_A, False)
            
            # 判別器 A 總損失
            loss_d_A = (loss_d_real_A + loss_d_fake_A) * 0.5
            loss_d_A.backward()
            optimizer_d_A.step()

            # ---- (2) 訓練判別器 B ----
            optimizer_d_B.zero_grad()
            
            # 真實样本
            pred_real_B = disc_B(before)
            loss_d_real_B = criterion_gan(pred_real_B, True)
            
            # 虛假样本
            with torch.no_grad():
                fake_B = generator(before, after, mode='train')['image_AB']
            pred_fake_B = disc_B(fake_B.detach())
            loss_d_fake_B = criterion_gan(pred_fake_B, False)
            
            # 判別器 B 總損失
            loss_d_B = (loss_d_real_B + loss_d_fake_B) * 0.5
            loss_d_B.backward()
            optimizer_d_B.step()

            # ---- (3) 訓練生成器 ----
            optimizer_g.zero_grad()
            
            # 生成所有變換后的图像和重构图像
            outputs = generator(before, after, mode='train')
            
            # GAN损失
            pred_fake_A = disc_A(outputs['image_BA'])
            loss_gan_A = criterion_gan(pred_fake_A, True)
            
            pred_fake_B = disc_B(outputs['image_AB'])
            loss_gan_B = criterion_gan(pred_fake_B, True)
            
            loss_gan = loss_gan_A + loss_gan_B
            
            # 重建损失
            loss_recon_A = criterion_recon(outputs['image_A_recon'], before)
            loss_recon_B = criterion_recon(outputs['image_B_recon'], after)
            loss_recon = loss_recon_A + loss_recon_B
            
            # Dice损失 (仅对B域)
            loss_dice = criterion_dice(outputs['image_AB'], after)
            
            # 循環一致性损失
            loss_cycle_A = criterion_recon(outputs['image_ABA'], before)
            loss_cycle_B = criterion_recon(outputs['image_BAB'], after)
            loss_cycle = loss_cycle_A + loss_cycle_B
            
            # KL散度损失
            loss_kl_A = kl_divergence_loss(outputs['mu_A'], outputs['logvar_A'])
            loss_kl_B = kl_divergence_loss(outputs['mu_B'], outputs['logvar_B'])
            loss_kl = loss_kl_A + loss_kl_B
            
            # 總損失
            loss_g = loss_gan + weight_recon * loss_recon + weight_kl * loss_kl + weight_cycle * loss_cycle + weight_dice * loss_dice
            
            loss_g.backward()
            optimizer_g.step()

            # 記錄損失
            epoch_g_losses.append(loss_g.item())
            epoch_d_a_losses.append(loss_d_A.item())
            epoch_d_b_losses.append(loss_d_B.item())

            train_bar.set_postfix(
                {
                    "G_Loss": f"{loss_g.item():.4f}",
                    "D_A_Loss": f"{loss_d_A.item():.4f}",
                    "D_B_Loss": f"{loss_d_B.item():.4f}"
                }
            )

        avg_g_loss = np.mean(epoch_g_losses)
        avg_d_a_loss = np.mean(epoch_d_a_losses)
        avg_d_b_loss = np.mean(epoch_d_b_losses)

        # ---- (4) 驗證 ----
        generator.eval()
        val_metrics = []
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc="Validating")
            for before, after, _ in val_bar:
                before = before.to(device)
                after = after.to(device)
                
                # A->B 翻译
                generated = generator(before, mode='translate_A_to_B')
                
                mse = nn.MSELoss()(generated, after).item()
                mse_255 = nn.MSELoss()(generated * 255, after * 255).item()
                psnr = 10 * torch.log10(1 / torch.tensor(mse, device=device)).item()
                ssim_value = calculate_ssim(generated, after)
                dice_value = calculate_dice(generated, after)
                val_metrics.append([mse_255, psnr, ssim_value, dice_value])

        avg_metrics = np.mean(val_metrics, axis=0)  # [ mse_255, psnr, ssim, dice ]
        final_dice = avg_metrics[3]
        current_val_metrics = {
            "mse": avg_metrics[0],
            "psnr": avg_metrics[1],
            "ssim": avg_metrics[2],
            "dice": avg_metrics[3],
        }

        # 只在後 25% 的 epoch 中更新最佳模型
        if epoch >= dice_compare_threshold:
            if avg_metrics[3] > best_val_dice:
                best_val_dice = avg_metrics[3]
                best_val_epoch = epoch + 1
                best_val_model_state = copy.deepcopy(generator.state_dict())
                best_val_metrics = current_val_metrics
                print(
                    f"\n[Fold {fold}] 在 Epoch {epoch+1} 找到新的最佳模型! Dice={best_val_dice:.4f}, MSE={avg_metrics[0]:.4f}, PSNR={avg_metrics[1]:.4f}, SSIM={avg_metrics[2]:.4f}"
                )

        # wandb 紀錄
        wandb.log(
            {
                f"fold_{fold}/epoch": epoch + 1,
                f"fold_{fold}/g_loss": avg_g_loss,
                f"fold_{fold}/d_a_loss": avg_d_a_loss,
                f"fold_{fold}/d_b_loss": avg_d_b_loss,
                f"fold_{fold}/val_mse": avg_metrics[0],
                f"fold_{fold}/val_psnr": avg_metrics[1],
                f"fold_{fold}/val_ssim": avg_metrics[2],
                f"fold_{fold}/val_dice": avg_metrics[3],
            }
        )

        # 每 200 個 epoch 儲存一次權重
        if (epoch + 1) % 200 == 0:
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
                sample_before = sample_batch[0][:4].to(device)  # 輸入影像
                sample_after = sample_batch[1][:4].to(device)  # 目標影像
                
                # 產生所有可能的變換樣本
                sample_results = generator(sample_before, sample_after, mode='train')
                sample_ab = sample_results['image_AB']  # A->B
                sample_ba = sample_results['image_BA']  # B->A
                sample_a_recon = sample_results['image_A_recon']  # A重建
                sample_b_recon = sample_results['image_B_recon']  # B重建
                sample_aba = sample_results['image_ABA']  # A->B->A
                sample_bab = sample_results['image_BAB']  # B->A->B

                # 將所有圖像都轉換為 3 通道以便觀察
                to_3c = lambda x: x.repeat(1, 3, 1, 1)
                sample_before = to_3c(sample_before)
                sample_after = to_3c(sample_after)
                sample_ab = to_3c(sample_ab)
                sample_ba = to_3c(sample_ba)
                sample_a_recon = to_3c(sample_a_recon)
                sample_b_recon = to_3c(sample_b_recon)
                sample_aba = to_3c(sample_aba)
                sample_bab = to_3c(sample_bab)

                # 做簡單拼接
                sample_images = torch.cat(
                    [sample_before, sample_a_recon, sample_ab, sample_aba,
                     sample_after, sample_b_recon, sample_ba, sample_bab], 
                    dim=0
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

    return best_val_model_state, final_dice, best_val_epoch

# -------------------------------------------------
# 7. 解析參數
# -------------------------------------------------
def parse_args(
    weight_recon=10.0, weight_kl=0.1, weight_cycle=10.0, weight_dice=10.0, epochs=100, project_name="UNIT_translation"
):
    parser = argparse.ArgumentParser(description="UNIT 訓練程式")
    args = parser.parse_args([])  # 創建空的參數

    # 手動設定參數
    args.weight_recon = weight_recon
    args.weight_kl = weight_kl
    args.weight_cycle = weight_cycle
    args.weight_dice = weight_dice
    args.epochs = epochs
    args.project_name = project_name

    return args

# -------------------------------------------------
# 8. main函數
# -------------------------------------------------
def main(args=None):
    # 解析命令列參數
    if args is None:
        args = parse_args()
    date = "20250303"
    epochs = args.epochs
    exp_name = (
        date
        + f"_UNIT_wRecon_{args.weight_recon}_wKL_{args.weight_kl}_wCycle_{args.weight_cycle}_wDice_{args.weight_dice}_{epochs}epochs"
    )

    # 檢查並建立不重複的資料夾路徑
    test_results_path = f"test_results/{exp_name}"
    samples_path = f"samples/{exp_name}"
    checkpoint_path = f"UNIT_checkpoint/{exp_name}"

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

    wandb.init(
        project=args.project_name,
        name=f"UNIT_({args.weight_recon},{args.weight_kl},{args.weight_cycle},{args.weight_dice},{epochs})",
        config={
            "architecture": "UNIT",
            "dataset": "0303_treatment_dataset",
            "epochs": epochs,
            "batch_size": 4,
            "learning_rate": 0.0002,
            "beta1": 0.5,
            "beta2": 0.999,
            "n_folds": 5,
            "weight_recon": args.weight_recon,
            "weight_kl": args.weight_kl,
            "weight_cycle": args.weight_cycle,
            "weight_dice": args.weight_dice,
        },
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")

    # transform
    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # 載入資料集 (請自行修改路徑)
    full_dataset = TreatmentDataset(
        before_dir=r"../../Data/PCV_20250302/have_label_dataset_preCC_vessel/images",  # CC vessel影像
        after_dir="../../Data/PCV_20250302/ground_truth/filled",
        transform=transform,
    )

    # K-Fold
    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    dataset_size = len(full_dataset)
    indices = list(range(dataset_size))

    best_overall_dice = 0
    best_overall_fold = 0
    final_generator_states = {}

    # 用來收集每個 fold 的「整體測試集」 各指標
    fold_test_result = {"dice": [], "mse": [], "psnr": [], "ssim": []}

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(indices), 1):
        print(f"\n{'='*50}")
        print(f"開始 Fold {fold}")
        print(f"{'='*50}")
        wandb.log({"current_fold": fold})

        # 分割訓練集和驗證集
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.2, random_state=42
        )

        train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
        val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)
        test_sampler = torch.utils.data.SubsetRandomSampler(test_idx)

        train_loader = DataLoader(full_dataset, batch_size=4, sampler=train_sampler)
        val_loader = DataLoader(full_dataset, batch_size=4, sampler=val_sampler)
        test_loader = DataLoader(full_dataset, batch_size=4, sampler=test_sampler)

        print(
            f"資料集大小: 訓練集={len(train_idx)} 驗證集={len(val_idx)} 測試集={len(test_idx)}"
        )

        # 初始化 UNIT 模型
        generator = UNITGenerator(
            input_nc=1,
            output_nc=1,
            ngf=64,
            n_downsampling=2,
            n_blocks=4
        ).to(device)

        # 初始化判別器
        disc_A = UNITDiscriminator(input_nc=1, ndf=64, n_layers=3).to(device)
        disc_B = UNITDiscriminator(input_nc=1, ndf=64, n_layers=3).to(device)

        # 訓練
        final_state, final_dice, best_epoch = train_model(
            generator,
            disc_A,
            disc_B,
            train_loader,
            val_loader,
            num_epochs=epochs,
            device=device,
            fold=fold,
            checkpoint_dir=checkpoint_path,
            samples_dir=samples_path,
            weight_recon=args.weight_recon,
            weight_kl=args.weight_kl,
            weight_cycle=args.weight_cycle,
            weight_dice=args.weight_dice
        )
        final_generator_states[fold] = (final_state, final_dice, best_epoch)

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

        # 將每個指標的結果加入對應的列表
        for metric in ["dice", "mse", "psnr", "ssim"]:
            fold_test_result[metric].append(test_result[metric])

        wandb.log({f"fold_{fold}/test_dice": test_result["dice"]})
        print(f"Fold {fold} 測試集 Dice: {test_result['dice']:.4f}")

        # 更新最佳
        if final_dice > best_overall_dice:
            best_overall_dice = final_dice
            best_overall_fold = fold
            best_overall_epoch = best_epoch
            print(
                f"\n[Info] 更新最佳模型! Fold {fold}, Epoch {best_epoch}, Dice={best_overall_dice:.4f}"
            )

    # 計算每個指標的平均值和標準差
    metrics_stats = {}
    for metric in ["dice", "mse", "psnr", "ssim"]:
        avg_value = np.mean(fold_test_result[metric])
        std_value = np.std(fold_test_result[metric])
        metrics_stats[f"avg_{metric}"] = avg_value
        metrics_stats[f"std_{metric}"] = std_value
        print(f"\n{metric.upper()} - 平均值: {avg_value:.4f}, 標準差: {std_value:.4f}")

    # 建立完整的 DataFrame
    df = pd.DataFrame(
        {
            "fold": list(range(1, k_folds + 1)),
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
    df.to_csv(csv_path, index=False)
    print(f"已將所有 fold 的 Test Dice 寫入: {csv_path}")

    # 儲存最佳 fold 模型
    best_model_path = f"{checkpoint_path}/best_fold_{best_overall_fold}_epoch_{best_overall_epoch}_dice_{best_overall_dice:.4f}.pth"
    torch.save(final_generator_states[best_overall_fold][0], best_model_path)

    print(f"\n全部訓練完成!")
    print(
        f"最佳模型來自 Fold {best_overall_fold}，Epoch {best_overall_epoch}，Dice={best_overall_dice:.4f}"
    )
    print(f"最佳模型已儲存: {best_model_path}")

    wandb.log(
        {
            "best_model_path": best_model_path,
            "best_fold": best_overall_fold,
            "final_best_dice": best_overall_dice,
            "avg_test_dice(5_folds)": metrics_stats["avg_dice"],
            "std_test_dice(5_folds)": metrics_stats["std_dice"],
            "avg_test_mse(5_folds)": metrics_stats["avg_mse"],
            "std_test_mse(5_folds)": metrics_stats["std_mse"],
            "avg_test_psnr(5_folds)": metrics_stats["avg_psnr"],
            "std_test_psnr(5_folds)": metrics_stats["std_psnr"],
            "avg_test_ssim(5_folds)": metrics_stats["avg_ssim"],
            "std_test_ssim(5_folds)": metrics_stats["std_ssim"],
        }
    )
    wandb.finish()
    return metrics_stats


if __name__ == "__main__":
    main()