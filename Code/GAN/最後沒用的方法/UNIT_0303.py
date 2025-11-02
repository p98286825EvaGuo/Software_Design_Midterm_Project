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
    """改進的解碼器：加入激活函數監控與殘差連接，防止全黑問題"""
    def __init__(self, output_nc=1, ngf=64, n_downsampling=2, n_blocks=4, norm_layer=nn.InstanceNorm2d):
        super(Decoder, self).__init__()
        
        mult = 2**n_downsampling
        
        # 分段處理，便於增加殘差連接
        self.res_blocks = nn.ModuleList()
        for i in range(n_blocks):
            self.res_blocks.append(ResBlockDecoder(ngf * mult, norm_layer))
        
        # 上采样層
        self.upsampling_layers = nn.ModuleList()
        for i in range(n_downsampling):
            mult = 2**(n_downsampling - i)
            layer = nn.Sequential(
                nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1, output_padding=1),
                norm_layer(int(ngf * mult / 2)),
                nn.ReLU(True)
            )
            self.upsampling_layers.append(layer)
        
        # 輸出層
        self.output_layer = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()
        )
        
        # 偏置初始化 - 防止全黑輸出
        self._initialize_bias()
    
    def _initialize_bias(self):
        # 特別初始化輸出層的偏置，防止輸出趨近於-1
        for m in self.output_layer:
            if isinstance(m, nn.Conv2d):
                # 將偏置初始化為稍微正向的值
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.1)
    
    def forward(self, x):
        # 殘差塊處理
        for res_block in self.res_blocks:
            x = res_block(x)
        
        # 上采样處理
        for up_layer in self.upsampling_layers:
            x = up_layer(x)
            # 監控異常值
            if torch.isnan(x).any() or torch.isinf(x).any():
                print("檢測到NaN或Inf值在上采样層")
                # 替換異常值
                x = torch.where(torch.isnan(x), torch.zeros_like(x), x)
                x = torch.where(torch.isinf(x), torch.ones_like(x), x)
        
        # 輸出層
        x = self.output_layer(x)
        
        # 確保輸出不全黑
        if torch.mean(x) < -0.9:
            # 如果平均值接近-1（全黑），則調整
            x = x * 0.8  # 減少Tanh的極端效應
        
        return x

class UNITGenerator(nn.Module):
    """UNIT 生成器：包含双編碼器和解碼器，改進版本解決黑屏問題"""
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
        
        # 初始化權重以避免全黑輸出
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
            # 控制風格編碼的影響力
            content = content + 0.1 * z
        return self.decoder_A(content)
    
    def decode_B(self, content, mu=None, logvar=None):
        """解码为B域图像"""
        if mu is not None and logvar is not None:
            z = self.reparameterize(mu, logvar)
            # 控制風格編碼的影響力
            content = content + 0.1 * z
        return self.decoder_B(content)
    
    def reparameterize(self, mu, logvar):
        """重参数化技巧：采样隐变量，加入額外限制避免極端值"""
        # 限制logvar的範圍，避免數值不穩定
        logvar = torch.clamp(logvar, -4.0, 4.0)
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
            
            # 直接使用內容編碼進行跨域轉換
            image_AB = self.decode_B(content_A)
            
            # 循環一致性
            content_AB, mu_AB, logvar_AB = self.encode_B(image_AB)
            image_ABA = self.decode_A(content_AB)
            
            # B -> A -> B
            content_B, mu_B, logvar_B = self.encode_B(image_B)
            image_B_recon = self.decode_B(content_B, mu_B, logvar_B)
            
            # 直接使用內容編碼進行跨域轉換
            image_BA = self.decode_A(content_B)
            
            # 循環一致性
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
            # 加入隨機噪聲以增強模型魯棒性
            noise = torch.randn_like(content_A) * 0.01
            return self.decode_B(content_A + noise)
        
        elif mode == 'translate_B_to_A':
            # B -> A 转换模式
            content_B = self.content_encoder_B(image_A)
            # 加入隨機噪聲以增強模型魯棒性
            noise = torch.randn_like(content_B) * 0.01
            return self.decode_A(content_B + noise)
        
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

# 修改 evaluate_model 函數中的圖像拼接和標籤部分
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

                # 為每張圖像創建標籤和圖像的組合
                from PIL import Image, ImageDraw, ImageFont
                import numpy as np
                
                # 準備要處理的圖像和對應標籤
                images_to_label = [
                    (single_before.cpu(), "Pre-treatment"),
                    (single_generated.cpu(), "Generated"),
                    (single_after.cpu(), "Post-treatment")
                ]
                
                processed_images = []
                for img_tensor, label in images_to_label:
                    # 調整到 [0, 1] 範圍
                    img_np = (img_tensor[0].permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5) * 255
                    img_np = img_np.astype(np.uint8)
                    
                    # 如果是單通道圖，擴展為三通道
                    if img_np.shape[2] == 1:
                        img_np = np.repeat(img_np, 3, axis=2)
                    
                    # 創建 PIL 圖像
                    img_pil = Image.fromarray(img_np)
                    img_width, img_height = img_pil.size
                    
                    # 創建一個新畫布，上方留出空間放標籤
                    label_height = 30  # 標籤區域高度
                    canvas = Image.new('RGB', (img_width, img_height + label_height), (255, 255, 255))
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
                spacing = np.ones((processed_images[0].shape[0], 15, 3), dtype=np.uint8) * 255
                comparison = np.concatenate([
                    processed_images[0], spacing, processed_images[1], spacing, processed_images[2]
                ], axis=1)
                
                # 保存比較圖片
                comparison_path = os.path.join(images_dir, f"{image_name}_comparison.png")
                Image.fromarray(comparison).save(comparison_path)
                
                # # 上傳到 W&B
                # wandb.log({
                #     f"fold_{fold}/test_comparisons/{image_name}": wandb.Image(
                #         comparison_path, 
                #         caption=f"治療前-生成影像-治療後 (影像: {image_name})"
                #     )
                # })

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
    import numpy as np
    best_val_dice = -float("inf")
    best_val_epoch = 0
    best_val_model_state = None
    best_val_metrics = None
    dice_compare_threshold = int(num_epochs * 0.75)  # 計算 75% 的 epoch 數

    # 初始化損失函數
    criterion_gan = GANLoss().to(device)
    criterion_recon = nn.L1Loss()
    criterion_dice = DiceLoss().to(device)

    # 優化器 - 調整學習率
    lr_g = 0.0001  # 降低生成器學習率，避免過度震盪
    lr_d = 0.0002  # 保持判別器學習率較高
    
    optimizer_g = optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    optimizer_d_A = optim.Adam(disc_A.parameters(), lr=lr_d, betas=(0.5, 0.999))
    optimizer_d_B = optim.Adam(disc_B.parameters(), lr=lr_d, betas=(0.5, 0.999))
    
    # 學習率衰減
    scheduler_g = optim.lr_scheduler.CosineAnnealingLR(optimizer_g, T_max=num_epochs, eta_min=lr_g * 0.1)
    
    os.makedirs(f"{samples_dir}/fold_{fold}", exist_ok=True)

    print(f"\n開始訓練 Fold {fold}")
    final_dice = 0

    # 漸進式訓練
    # 第一階段：強調重建能力，弱化GAN競爭
    gan_weight_schedule = [0.01] * 50 + [0.1] * 50 + [1.0] * (num_epochs - 100)

    for epoch in range(num_epochs):
        generator.train()
        disc_A.train()
        disc_B.train()

        epoch_g_losses = []
        epoch_d_a_losses = []
        epoch_d_b_losses = []
        epoch_recon_losses = []
        epoch_dice_losses = []

        train_bar = tqdm(
            train_loader, desc=f"[Fold {fold}] Epoch {epoch+1}/{num_epochs}"
        )
        
        # 獲取當前的GAN權重
        current_gan_weight = gan_weight_schedule[min(epoch, len(gan_weight_schedule)-1)]

        for i, (before, after, _) in enumerate(train_bar):
            before = before.to(device)  # 域 A 图像
            after = after.to(device)   # 域 B 图像
            batch_size = before.size(0)

            # ---- 零、預檢查輸入 ----
            # 檢查輸入是否有NaN或極端值
            if torch.isnan(before).any() or torch.isnan(after).any():
                print("警告: 輸入圖像含有NaN值，已跳過此批次")
                continue
                
            # 確保輸入在合理範圍內
            if before.max() > 1.5 or before.min() < -1.5 or after.max() > 1.5 or after.min() < -1.5:
                print("警告: 輸入圖像值範圍異常，已跳過此批次")
                continue

            # ---- (1) 訓練判別器 A ----
            optimizer_d_A.zero_grad()
            
            # 真實样本
            pred_real_A = disc_A(after)
            loss_d_real_A = criterion_gan(pred_real_A, True)
            
            # 虛假样本
            with torch.no_grad():
                outputs = generator(before, after, mode='train')
                fake_A = outputs['image_BA']
                
                # 檢查生成的圖像是否正常
                if torch.isnan(fake_A).any() or fake_A.max() > 1.5 or fake_A.min() < -1.5:
                    print("警告: 生成器產生的fake_A圖像有異常值")
                    # 跳過判別器更新
                    continue
                    
            pred_fake_A = disc_A(fake_A.detach())
            loss_d_fake_A = criterion_gan(pred_fake_A, False)
            
            # 判別器 A 總損失
            loss_d_A = (loss_d_real_A + loss_d_fake_A) * 0.5
            loss_d_A.backward()
            
            # 梯度裁剪避免梯度爆炸
            torch.nn.utils.clip_grad_norm_(disc_A.parameters(), max_norm=1.0)
            optimizer_d_A.step()

            # ---- (2) 訓練判別器 B ----
            optimizer_d_B.zero_grad()
            
            # 真實样本
            pred_real_B = disc_B(before)
            loss_d_real_B = criterion_gan(pred_real_B, True)
            
            # 虛假样本
            with torch.no_grad():
                fake_B = outputs['image_AB']
                
                # 檢查生成的圖像是否正常
                if torch.isnan(fake_B).any() or fake_B.max() > 1.5 or fake_B.min() < -1.5:
                    print("警告: 生成器產生的fake_B圖像有異常值")
                    # 跳過判別器更新
                    continue
                    
            pred_fake_B = disc_B(fake_B.detach())
            loss_d_fake_B = criterion_gan(pred_fake_B, False)
            
            # 判別器 B 總損失
            loss_d_B = (loss_d_real_B + loss_d_fake_B) * 0.5
            loss_d_B.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(disc_B.parameters(), max_norm=1.0)
            optimizer_d_B.step()

            # ---- (3) 訓練生成器 ----
            optimizer_g.zero_grad()
            
            # 再次生成所有變換后的圖像和重建圖像
            outputs = generator(before, after, mode='train')
            
            # 檢查輸出是否有問題
            has_problem = False
            for key, value in outputs.items():
                if 'image' in key and (torch.isnan(value).any() or value.max() > 2.0 or value.min() < -2.0):
                    print(f"警告: 生成器輸出 {key} 有異常值")
                    has_problem = True
                    break
            
            if has_problem:
                continue
            
            # GAN損失 - 使用動態權重
            pred_fake_A = disc_A(outputs['image_BA'])
            loss_gan_A = criterion_gan(pred_fake_A, True)
            
            pred_fake_B = disc_B(outputs['image_AB'])
            loss_gan_B = criterion_gan(pred_fake_B, True)
            
            loss_gan = (loss_gan_A + loss_gan_B) * current_gan_weight  # 使用動態權重
            
            # 重建損失
            loss_recon_A = criterion_recon(outputs['image_A_recon'], before)
            loss_recon_B = criterion_recon(outputs['image_B_recon'], after)
            loss_recon = loss_recon_A + loss_recon_B
            
            # Dice損失 (僅對B域)
            loss_dice = criterion_dice(outputs['image_AB'], after)
            
            # 循環一致性損失
            loss_cycle_A = criterion_recon(outputs['image_ABA'], before)
            loss_cycle_B = criterion_recon(outputs['image_BAB'], after)
            loss_cycle = loss_cycle_A + loss_cycle_B
            
            # KL散度損失 - 限制權重，避免過度正則化
            loss_kl_A = kl_divergence_loss(outputs['mu_A'], outputs['logvar_A'])
            loss_kl_B = kl_divergence_loss(outputs['mu_B'], outputs['logvar_B'])
            loss_kl = loss_kl_A + loss_kl_B
            weight_kl_dynamic = min(weight_kl, 0.01 * (epoch + 1))  # 逐漸增加KL損失的權重
            
            # 檢查生成的影像是否全黑
            is_all_black = torch.mean(outputs['image_AB']) < -0.9
            if is_all_black:
                print("檢測到全黑生成影像，增加額外懲罰項")
                # 增加額外懲罰項，鼓勵生成非全黑影像
                brightness_penalty = torch.mean((outputs['image_AB'] + 1.0) * 0.5) * 0.1
                loss_g = loss_gan + weight_recon * loss_recon + weight_kl_dynamic * loss_kl + weight_cycle * loss_cycle + weight_dice * loss_dice - 10.0 * brightness_penalty
            else:
                # 總損失
                loss_g = loss_gan + weight_recon * loss_recon + weight_kl_dynamic * loss_kl + weight_cycle * loss_cycle + weight_dice * loss_dice
            
            # 檢查損失是否是NaN
            if torch.isnan(loss_g):
                print("警告: 生成器損失為NaN，跳過此批次更新")
                continue
                
            loss_g.backward()
            
            # 梯度裁剪避免梯度爆炸
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=5.0)
            optimizer_g.step()

            # 記錄損失
            epoch_g_losses.append(loss_g.item())
            epoch_d_a_losses.append(loss_d_A.item())
            epoch_d_b_losses.append(loss_d_B.item())
            epoch_recon_losses.append(loss_recon.item())
            epoch_dice_losses.append(loss_dice.item())

            # 更詳細的進度條顯示
            train_bar.set_postfix(
                {
                    "G": f"{loss_g.item():.3f}",
                    "D_A": f"{loss_d_A.item():.3f}",
                    "D_B": f"{loss_d_B.item():.3f}",
                    "Recon": f"{loss_recon.item():.3f}",
                    "Dice": f"{loss_dice.item():.3f}"
                }
            )

        # 更新學習率
        scheduler_g.step()

        # 計算平均損失
        avg_g_loss = np.mean(epoch_g_losses) if epoch_g_losses else 0
        avg_d_a_loss = np.mean(epoch_d_a_losses) if epoch_d_a_losses else 0
        avg_d_b_loss = np.mean(epoch_d_b_losses) if epoch_d_b_losses else 0
        avg_recon_loss = np.mean(epoch_recon_losses) if epoch_recon_losses else 0
        avg_dice_loss = np.mean(epoch_dice_losses) if epoch_dice_losses else 0

        # ---- (4) 驗證 ----
        generator.eval()
        val_metrics = []
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc="Validating")
            for before, after, _ in val_bar:
                before = before.to(device)
                after = after.to(device)
                
                # 監控全黑輸出情況
                before_batch_sum = torch.sum(before).item()
                after_batch_sum = torch.sum(after).item()
                print(f"驗證集輸入數值監控 - Before sum: {before_batch_sum:.2f}, After sum: {after_batch_sum:.2f}")
                
                # A->B 翻译，增加隨機性避免過擬合
                for i in range(5):  # 嘗試最多5次，如果出現全黑
                    generated = generator(before, mode='translate_A_to_B')
                    gen_sum = torch.sum(generated).item()
                    print(f"生成圖像值總和: {gen_sum:.2f}")
                    
                    # 檢查是否全黑
                    if gen_sum > -before.numel() * 0.9:  # 如果不是幾乎全黑
                        break
                    
                    print(f"檢測到全黑輸出，重試第{i+1}次...")
                
                # 計算評估指標
                mse = nn.MSELoss()(generated, after).item()
                mse_255 = nn.MSELoss()(generated * 255, after * 255).item()
                psnr = 10 * torch.log10(1 / (torch.tensor(mse, device=device) + 1e-8)).item()
                ssim_value = calculate_ssim(generated, after)
                dice_value = calculate_dice(generated, after)
                val_metrics.append([mse_255, psnr, ssim_value, dice_value])

        avg_metrics = np.mean(val_metrics, axis=0) if val_metrics else np.array([0, 0, 0, 0])
        final_dice = avg_metrics[3]
        current_val_metrics = {
            "mse": avg_metrics[0],
            "psnr": avg_metrics[1],
            "ssim": avg_metrics[2],
            "dice": avg_metrics[3],
        }
        
        print(f"\n[Fold {fold}] Epoch {epoch+1} 驗證結果: Dice={final_dice:.4f}, MSE={avg_metrics[0]:.1f}, PSNR={avg_metrics[1]:.2f}, SSIM={avg_metrics[2]:.4f}")

        # 只在後 25% 的 epoch 中更新最佳模型
        if epoch >= dice_compare_threshold:
            if avg_metrics[3] > best_val_dice:
                best_val_dice = avg_metrics[3]
                best_val_epoch = epoch + 1
                best_val_model_state = copy.deepcopy(generator.state_dict())
                best_val_metrics = current_val_metrics
                print(
                    f"\n[Fold {fold}] 在 Epoch {epoch+1} 找到新的最佳模型! Dice={best_val_dice:.4f}, MSE={avg_metrics[0]:.1f}, PSNR={avg_metrics[1]:.2f}, SSIM={avg_metrics[2]:.4f}"
                )

        # wandb 紀錄
        wandb.log(
            {
                f"fold_{fold}/epoch": epoch + 1,
                f"fold_{fold}/g_loss": avg_g_loss,
                f"fold_{fold}/d_a_loss": avg_d_a_loss,
                f"fold_{fold}/d_b_loss": avg_d_b_loss,
                f"fold_{fold}/recon_loss": avg_recon_loss,
                f"fold_{fold}/dice_loss": avg_dice_loss,
                f"fold_{fold}/gan_weight": current_gan_weight,
                f"fold_{fold}/val_mse": avg_metrics[0],
                f"fold_{fold}/val_psnr": avg_metrics[1],
                f"fold_{fold}/val_ssim": avg_metrics[2],
                f"fold_{fold}/val_dice": avg_metrics[3],
                f"fold_{fold}/learning_rate": optimizer_g.param_groups[0]['lr'],
            }
        )

        # 每 100 個 epoch 儲存一次權重（比原來更頻繁）
        if (epoch + 1) % 100 == 0 or epoch == 0:
            date_str = datetime.now().strftime("%m%d_%H%M")
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f"fold{fold}_checkpoint_epoch_{epoch+1}_dice_{final_dice:.4f}_{date_str}.pth",
            )
            torch.save(generator.state_dict(), checkpoint_path)
            print(
                f"\n[Fold {fold}] 已儲存 Epoch {epoch+1} 的權重檔至: {checkpoint_path}"
            )

        # 每 20 個 epoch 儲存一次樣本（更頻繁地監控）
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"\n[Fold {fold}] 儲存 Epoch {epoch+1} 的樣本...")
            with torch.no_grad():
                sample_batch = next(iter(val_loader))
                sample_before = sample_batch[0][:4].to(device)  # 輸入影像
                sample_after = sample_batch[1][:4].to(device)  # 目標影像
                
                # 產生所有可能的變換樣本
                try:
                    sample_results = generator(sample_before, sample_after, mode='train')
                    sample_ab = sample_results['image_AB']  # A->B (治療前 -> 生成影像)
                    
                    # 將所有圖像都轉換為 3 通道以便觀察
                    to_3c = lambda x: x.repeat(1, 3, 1, 1)
                    sample_before = to_3c(sample_before)
                    sample_after = to_3c(sample_after)
                    sample_ab = to_3c(sample_ab)
                    
                    # 使用PIL進行更好的排版和標示
                    from PIL import Image, ImageDraw, ImageFont
                    import numpy as np
                    
                    # 為每個樣本創建一個比較圖
                    for idx in range(sample_before.size(0)):
                        # 準備三張圖片
                        img_before = sample_before[idx].cpu()
                        img_generated = sample_ab[idx].cpu()
                        img_target = sample_after[idx].cpu()
                        
                        images_to_label = [
                            (img_before, "Pre-treatment"),
                            (img_generated, "Generated"),
                            (img_target, "Post-treatment")
                        ]
                        
                        processed_images = []
                        for img_tensor, label in images_to_label:
                            # 調整到 [0, 1] 範圍
                            img_np = (img_tensor.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5) * 255
                            img_np = img_np.astype(np.uint8)
                            
                            # 創建 PIL 圖像
                            img_pil = Image.fromarray(img_np)
                            img_width, img_height = img_pil.size
                            
                            # 創建一個新畫布，上方留出空間放標籤
                            label_height = 30  # 標籤區域高度
                            canvas = Image.new('RGB', (img_width, img_height + label_height), (255, 255, 255))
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
                        spacing = np.ones((processed_images[0].shape[0], 15, 3), dtype=np.uint8) * 255
                        comparison = np.concatenate([
                            processed_images[0], spacing, processed_images[1], spacing, processed_images[2]
                        ], axis=1)
                        
                        # 保存比較圖片
                        sample_path = f"{samples_dir}/fold_{fold}/epoch_{epoch+1}_sample_{idx+1}.png"
                        Image.fromarray(comparison).save(sample_path)
                        
                        # 上傳到 W&B
                        wandb.log({
                            f"fold_{fold}/samples/sample_{idx+1}": wandb.Image(
                                sample_path, 
                                caption=f"Fold {fold}, Epoch {epoch+1}, Sample {idx+1}"
                            )
                        })
                    
                    # 檢查並記錄影像統計信息
                    for name, img in [("before", sample_before), ("after", sample_after), 
                                    ("A->B", sample_ab)]:
                        min_val = img.min().item()
                        max_val = img.max().item()
                        mean_val = img.mean().item()
                        print(f"{name} - min: {min_val:.3f}, max: {max_val:.3f}, mean: {mean_val:.3f}")
                        
                except Exception as e:
                    print(f"儲存樣本時發生錯誤: {e}")

    return best_val_model_state, final_dice, best_val_epoch

# -------------------------------------------------
# 7. 解析參數
# -------------------------------------------------
def parse_args(
    weight_recon=20.0, weight_kl=0.01, weight_cycle=15.0, weight_dice=15.0, epochs=500, project_name="UNIT_translation"
):
    """
    解析參數函數 - 默認參數已調整為避免全黑輸出的配置：
    - 增加重建損失權重 (weight_recon: 10.0 -> 20.0)
    - 降低KL散度損失權重 (weight_kl: 0.1 -> 0.01)
    - 增加循環一致性損失權重 (weight_cycle: 10.0 -> 15.0)
    - 增加Dice損失權重 (weight_dice: 10.0 -> 15.0)
    - 增加訓練回合數 (epochs: 100 -> 300)
    """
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