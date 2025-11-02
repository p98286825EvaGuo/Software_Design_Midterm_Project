import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.font_manager import FontProperties
import matplotlib

# 確保matplotlib可以顯示中文
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'STSong', 'SimSun']
matplotlib.rcParams['axes.unicode_minus'] = False

# 數據一：僅使用 L1 Loss 和 Dice Loss
weights1 = ['(50,10)', '(50,20)', '(50,30)', '(50,40)', '(50,50)']
dice1 = [12.48, 12.38, 13.30, 12.59, 13.18]
dice_std1 = [2.42, 2.21, 2.76, 2.54, 2.23]
mse1 = [6343.03, 6452.18, 6520.51, 6490.07, 6239.57]
mse_std1 = [1075.20, 636.20, 1121.54, 865.44, 844.92]
psnr1 = [11.89, 11.75, 11.89, 11.86, 12.02]
psnr_std1 = [0.74, 0.71, 0.66, 0.72, 0.81]
ssim1 = [80.75, 79.95, 80.39, 79.96, 80.57]
ssim_std1 = [2.79, 1.75, 2.40, 2.56, 2.07]

# 數據二：使用 L1 Loss、Dice Loss 和 Perceptual Loss
weights2 = weights1.copy()  # 權重組合相同
dice2 = [12.63, 12.06, 12.27, 11.59, 12.35]
dice_std2 = [3.13, 1.80, 2.11, 2.82, 2.21]
mse2 = [6426.75, 6326.97, 6225.47, 6279.69, 6258.57]
mse_std2 = [731.42, 725.78, 731.52, 915.24, 840.25]
psnr2 = [11.73, 11.86, 11.91, 11.84, 11.84]
psnr_std2 = [0.69, 0.60, 0.47, 0.75, 0.72]
ssim2 = [80.23, 79.92, 80.36, 79.75, 79.96]
ssim_std2 = [2.04, 1.85, 2.29, 2.76, 2.38]

# 創建一個圖表來比較所有指標
fig, axs = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('不同權重組合下的模型性能比較', fontsize=16)

# 設定X軸位置
x = np.arange(len(weights1))
width = 0.35

# Dice係數比較
axs[0, 0].bar(x - width/2, dice1, width, yerr=dice_std1, label='僅 L1+Dice Loss', capsize=5)
axs[0, 0].bar(x + width/2, dice2, width, yerr=dice_std2, label='L1+Dice+Perceptual Loss', capsize=5)
axs[0, 0].set_ylabel('Dice (%)')
axs[0, 0].set_title('Dice係數比較')
axs[0, 0].set_xticks(x)
axs[0, 0].set_xticklabels(weights1)
axs[0, 0].legend()
axs[0, 0].grid(True, linestyle='--', alpha=0.7)
axs[0, 0].annotate('(較高越好)', xy=(0.05, 0.95), xycoords='axes fraction')

# MSE比較
axs[0, 1].bar(x - width/2, mse1, width, yerr=mse_std1, label='僅 L1+Dice Loss', capsize=5)
axs[0, 1].bar(x + width/2, mse2, width, yerr=mse_std2, label='L1+Dice+Perceptual Loss', capsize=5)
axs[0, 1].set_ylabel('MSE')
axs[0, 1].set_title('均方誤差(MSE)比較')
axs[0, 1].set_xticks(x)
axs[0, 1].set_xticklabels(weights1)
axs[0, 1].legend()
axs[0, 1].grid(True, linestyle='--', alpha=0.7)
# 越低越好，增加文字說明
axs[0, 1].annotate('(較低越好)', xy=(0.05, 0.95), xycoords='axes fraction')

# PSNR比較
axs[1, 0].bar(x - width/2, psnr1, width, yerr=psnr_std1, label='僅 L1+Dice Loss', capsize=5)
axs[1, 0].bar(x + width/2, psnr2, width, yerr=psnr_std2, label='L1+Dice+Perceptual Loss', capsize=5)
axs[1, 0].set_ylabel('PSNR (dB)')
axs[1, 0].set_title('峰值信噪比(PSNR)比較')
axs[1, 0].set_xticks(x)
axs[1, 0].set_xticklabels(weights1)
axs[1, 0].legend()
axs[1, 0].grid(True, linestyle='--', alpha=0.7)
# 越高越好，增加文字說明
axs[1, 0].annotate('(較高越好)', xy=(0.05, 0.95), xycoords='axes fraction')

# SSIM比較
axs[1, 1].bar(x - width/2, ssim1, width, yerr=ssim_std1, label='僅 L1+Dice Loss', capsize=5)
axs[1, 1].bar(x + width/2, ssim2, width, yerr=ssim_std2, label='L1+Dice+Perceptual Loss', capsize=5)
axs[1, 1].set_ylabel('SSIM (%)')
axs[1, 1].set_title('結構相似性(SSIM)比較')
axs[1, 1].set_xticks(x)
axs[1, 1].set_xticklabels(weights1)
axs[1, 1].legend()
axs[1, 1].grid(True, linestyle='--', alpha=0.7)
# 越高越好，增加文字說明
axs[1, 1].annotate('(較高越好)', xy=(0.05, 0.95), xycoords='axes fraction')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('figure1_metrics_comparison.png', dpi=300)
plt.close()

# 修改：使用表格代替熱力圖來顯示最佳權重組合
# 找出每個指標在每個模型配置下的最佳權重組合
best_dice1_idx = dice1.index(max(dice1))
best_dice2_idx = dice2.index(max(dice2))
best_mse1_idx = mse1.index(min(mse1))
best_mse2_idx = mse2.index(min(mse2))
best_psnr1_idx = psnr1.index(max(psnr1))
best_psnr2_idx = psnr2.index(max(psnr2))
best_ssim1_idx = ssim1.index(max(ssim1))
best_ssim2_idx = ssim2.index(max(ssim2))

# 創建表格數據
table_data = [
    ['評估指標', '僅 L1+Dice Loss', 'L1+Dice+Perceptual Loss'],
    ['Dice (%)', weights1[best_dice1_idx], weights2[best_dice2_idx]],
    ['MSE', weights1[best_mse1_idx], weights2[best_mse2_idx]],
    ['PSNR (dB)', weights1[best_psnr1_idx], weights2[best_psnr2_idx]],
    ['SSIM (%)', weights1[best_ssim1_idx], weights2[best_ssim2_idx]]
]

# 創建表格
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('off')
ax.axis('tight')
table = ax.table(cellText=table_data, loc='center', cellLoc='center', colWidths=[0.3, 0.35, 0.35])
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 1.5)
ax.set_title('不同評估指標下的最佳權重組合', fontsize=16, pad=20)
plt.tight_layout()
plt.savefig('figure2_best_weights_table.png', dpi=300)
plt.close()

# 創建雷達圖來綜合比較最佳權重組合
# 標準化數據以便在雷達圖上比較
dice1_norm = [val/max(dice1+dice2) for val in dice1]
dice2_norm = [val/max(dice1+dice2) for val in dice2]
# MSE取反，因為越低越好
mse1_norm = [1-(val/max(mse1+mse2)) for val in mse1]
mse2_norm = [1-(val/max(mse1+mse2)) for val in mse2]
psnr1_norm = [val/max(psnr1+psnr2) for val in psnr1]
psnr2_norm = [val/max(psnr1+psnr2) for val in psnr2]
ssim1_norm = [val/max(ssim1+ssim2) for val in ssim1]
ssim2_norm = [val/max(ssim1+ssim2) for val in ssim2]

# 在每個權重組合下的雷達圖
# 選擇幾個代表性的權重組合
weights_to_show = [0, 2, 4]  # (50,10), (50,30), (50,50)
labels = ['Dice', 'MSE (反向)', 'PSNR', 'SSIM']

angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]  # 閉合雷達圖

fig, axs = plt.subplots(1, len(weights_to_show), figsize=(18, 6), subplot_kw=dict(polar=True))
fig.suptitle('選定權重組合下的模型性能比較（雷達圖）', fontsize=16)

for i, idx in enumerate(weights_to_show):
    ax = axs[i]
    
    # 數據一
    values1 = [dice1_norm[idx], mse1_norm[idx], psnr1_norm[idx], ssim1_norm[idx]]
    values1 += values1[:1]  # 閉合雷達圖
    ax.plot(angles, values1, 'b-', linewidth=2, label='僅 L1+Dice Loss')
    ax.fill(angles, values1, 'b', alpha=0.1)
    
    # 數據二
    values2 = [dice2_norm[idx], mse2_norm[idx], psnr2_norm[idx], ssim2_norm[idx]]
    values2 += values2[:1]  # 閉合雷達圖
    ax.plot(angles, values2, 'r-', linewidth=2, label='L1+Dice+Perceptual Loss')
    ax.fill(angles, values2, 'r', alpha=0.1)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title(f'權重 {weights1[idx]}')
    
    if i == 0:
        ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))

plt.tight_layout()
plt.savefig('figure3_radar_charts.png', dpi=300)
plt.close()

# 創建一個表格來總結最佳配置
summary_data = {
    '評估指標': ['Dice(%)', 'MSE', 'PSNR(dB)', 'SSIM(%)'],
    '數據一最佳值': [
        f'{max(dice1):.2f}±{dice_std1[dice1.index(max(dice1))]:.2f} ({weights1[dice1.index(max(dice1))]})', 
        f'{min(mse1):.2f}±{mse_std1[mse1.index(min(mse1))]:.2f} ({weights1[mse1.index(min(mse1))]})',
        f'{max(psnr1):.2f}±{psnr_std1[psnr1.index(max(psnr1))]:.2f} ({weights1[psnr1.index(max(psnr1))]})',
        f'{max(ssim1):.2f}±{ssim_std1[ssim1.index(max(ssim1))]:.2f} ({weights1[ssim1.index(max(ssim1))]})'
    ],
    '數據二最佳值': [
        f'{max(dice2):.2f}±{dice_std2[dice2.index(max(dice2))]:.2f} ({weights2[dice2.index(max(dice2))]})', 
        f'{min(mse2):.2f}±{mse_std2[mse2.index(min(mse2))]:.2f} ({weights2[mse2.index(min(mse2))]})',
        f'{max(psnr2):.2f}±{psnr_std2[psnr2.index(max(psnr2))]:.2f} ({weights2[psnr2.index(max(psnr2))]})',
        f'{max(ssim2):.2f}±{ssim_std2[ssim2.index(max(ssim2))]:.2f} ({weights2[ssim2.index(max(ssim2))]})'
    ],
    '加入Perceptual Loss的影響': [
        '略微降低' if max(dice2) < max(dice1) else '略微提升',
        '降低(改善)' if min(mse2) < min(mse1) else '提升(變差)',
        '略微降低' if max(psnr2) < max(psnr1) else '略微提升',
        '略微降低' if max(ssim2) < max(ssim1) else '略微提升'
    ]
}

fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('off')
table = ax.table(
    cellText=list(zip(*list(summary_data.values()))),
    colLabels=list(summary_data.keys()),
    cellLoc='center',
    loc='center',
    bbox=[0, 0, 1, 1]
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.5)
plt.title('模型性能總結對比表', fontsize=14, pad=20)

plt.tight_layout()
plt.savefig('figure4_summary_table.png', dpi=300)
plt.close()

# 額外增加線圖比較
fig, axs = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('不同權重組合下的模型性能線圖比較', fontsize=16)

# Dice係數比較
axs[0, 0].plot(weights1, dice1, 'b-o', label='僅 L1+Dice Loss')
axs[0, 0].plot(weights1, dice2, 'r-o', label='L1+Dice+Perceptual Loss')
axs[0, 0].set_ylabel('Dice (%)')
axs[0, 0].set_title('Dice係數比較')
axs[0, 0].grid(True)
axs[0, 0].legend()
axs[0, 0].annotate('(較高越好)', xy=(0.05, 0.95), xycoords='axes fraction')

# MSE比較
axs[0, 1].plot(weights1, mse1, 'b-o', label='僅 L1+Dice Loss')
axs[0, 1].plot(weights1, mse2, 'r-o', label='L1+Dice+Perceptual Loss')
axs[0, 1].set_ylabel('MSE')
axs[0, 1].set_title('均方誤差(MSE)比較')
axs[0, 1].grid(True)
axs[0, 1].legend()
axs[0, 1].annotate('(較低越好)', xy=(0.05, 0.95), xycoords='axes fraction')

# PSNR比較
axs[1, 0].plot(weights1, psnr1, 'b-o', label='僅 L1+Dice Loss')
axs[1, 0].plot(weights1, psnr2, 'r-o', label='L1+Dice+Perceptual Loss')
axs[1, 0].set_ylabel('PSNR (dB)')
axs[1, 0].set_title('峰值信噪比(PSNR)比較')
axs[1, 0].grid(True)
axs[1, 0].legend()
axs[1, 0].annotate('(較高越好)', xy=(0.05, 0.95), xycoords='axes fraction')

# SSIM比較
axs[1, 1].plot(weights1, ssim1, 'b-o', label='僅 L1+Dice Loss')
axs[1, 1].plot(weights1, ssim2, 'r-o', label='L1+Dice+Perceptual Loss')
axs[1, 1].set_ylabel('SSIM (%)')
axs[1, 1].set_title('結構相似性(SSIM)比較')
axs[1, 1].grid(True)
axs[1, 1].legend()
axs[1, 1].annotate('(較高越好)', xy=(0.05, 0.95), xycoords='axes fraction')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('figure5_line_comparison.png', dpi=300)
plt.close()

print("所有圖表已成功生成！")