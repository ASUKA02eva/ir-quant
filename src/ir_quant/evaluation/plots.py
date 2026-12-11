import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict

# 全局绘图配置
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3


# ===================== 1. 训练过程指标曲线 =====================
def plot_training_curves(history: Dict[str, List[float]], save_dir: str, show: bool = False):
    """
    绘制训练/验证的 Loss、RMSE、R² 变化曲线
    :param history: 训练历史字典，键：train_loss/val_loss、train_rmse/val_rmse、train_r2/val_r2
    :param save_dir: 图片保存目录（如 outputs/exp_xxx/figures）
    :param show: 是否弹窗显示图片
    """
    if not history or not history.get('train_loss'):
        return

    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss 子图
    axes[0].plot(epochs, history['train_loss'], label='Train', color='#1f77b4', linewidth=1.5)
    axes[0].plot(epochs, history['val_loss'], label='Validation', color='#ff7f0e', linewidth=1.5)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Loss Curve')
    axes[0].legend()

    # RMSE 子图
    axes[1].plot(epochs, history['train_rmse'], label='Train', color='#1f77b4', linewidth=1.5)
    axes[1].plot(epochs, history['val_rmse'], label='Validation', color='#ff7f0e', linewidth=1.5)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('RMSE')
    axes[1].set_title('RMSE Curve')
    axes[1].legend()

    # R² 子图
    axes[2].plot(epochs, history['train_r2'], label='Train', color='#1f77b4', linewidth=1.5)
    axes[2].plot(epochs, history['val_r2'], label='Validation', color='#ff7f0e', linewidth=1.5)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('R²')
    axes[2].set_title('R² Curve')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), bbox_inches='tight')
    if show:
        plt.show()
    plt.close()


# ===================== 2. 预测值-真实值散点图 =====================
def plot_pred_vs_true(y_true: np.ndarray, y_pred: np.ndarray,
                      target_names: List[str] = None,
                      save_dir: str = None,
                      show: bool = False):
    """
    分组分绘制预测值 vs 真实值散点图，附带 y=x 参考线和指标标注
    :param y_true: 真实标签，形状 [样本数, 组分数]
    :param y_pred: 预测结果，形状 [样本数, 组分数]
    :param target_names: 组分名称列表
    :param save_dir: 图片保存目录；为 None 时只绘图不保存
    :param show: 是否弹窗显示
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError(
            f"y_true/y_pred 应为二维 [样本数, 目标数]，实际为 "
            f"{y_true.shape} / {y_pred.shape}"
        )
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true 与 y_pred 形状不一致: {y_true.shape} vs {y_pred.shape}")

    n_targets = y_true.shape[1]
    if n_targets == 0:
        raise ValueError("至少需要一个目标才能绘图")

    if target_names is None:
        target_names = [f'Target {i+1}' for i in range(n_targets)]
    elif len(target_names) != n_targets:
        raise ValueError(
            f"target_names 长度 {len(target_names)} 与目标数 {n_targets} 不一致"
        )
    target_names = [str(name) for name in target_names]

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    # 自动排布子图
    cols = min(2, n_targets)
    rows = (n_targets + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten() if n_targets > 1 else [axes]

    for i in range(n_targets):
        ax = axes[i]
        yt = y_true[:, i]
        yp = y_pred[:, i]

        # 计算该组分指标
        rmsep = np.sqrt(np.mean((yt - yp) ** 2))
        r2 = 1 - np.sum((yt - yp) ** 2) / (np.sum((yt - np.mean(yt)) ** 2) + 1e-8)

        # 绘制散点 + 参考线
        ax.scatter(yt, yp, alpha=0.7, s=35, edgecolors='k', linewidth=0.5)
        val_min = min(yt.min(), yp.min())
        val_max = max(yt.max(), yp.max())
        ax.plot([val_min, val_max], [val_min, val_max], 'r--', label='y = x', linewidth=1.5)

        # 左上角标注指标
        text = f'RMSEP = {rmsep:.4f}\nR² = {r2:.4f}'
        ax.text(0.05, 0.95, text, transform=ax.transAxes,
                va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_xlabel('True Value')
        ax.set_ylabel('Predicted Value')
        ax.set_title(target_names[i])
        ax.legend()
        ax.set_aspect('equal', adjustable='box')

    # 隐藏多余空图
    for j in range(n_targets, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if save_dir is not None:
        plt.savefig(os.path.join(save_dir, 'pred_vs_true.png'), bbox_inches='tight')
    if show:
        plt.show()
    plt.close()


# ===================== 3. 光谱曲线绘制 =====================
def plot_spectra(spectra: np.ndarray,
                 wavelength: np.ndarray = None,
                 sample_indices: List[int] = None,
                 title: str = 'Spectral Curves',
                 save_path: str = None,
                 show: bool = False):
    """
    绘制多条光谱曲线，支持预处理前后对比
    :param spectra: 光谱矩阵，形状 [样本数, 波长数]
    :param wavelength: 波长数组，为空则用通道索引
    :param sample_indices: 绘制的样本索引，默认随机抽5条
    :param title: 图标题
    :param save_path: 保存完整路径（含文件名）
    :param show: 是否弹窗显示
    """
    spectra = np.asarray(spectra)
    if spectra.ndim != 2:
        raise ValueError(f"spectra 应为二维 [样本数, 波长数]，实际为 {spectra.shape}")
    if spectra.shape[0] == 0:
        raise ValueError("spectra 不能为空")

    if wavelength is not None:
        wavelength = np.asarray(wavelength).ravel()
        if len(wavelength) != spectra.shape[1]:
            raise ValueError(
                f"wavelength 长度 {len(wavelength)} 与光谱列数 {spectra.shape[1]} 不一致"
            )

    plt.figure(figsize=(10, 4))

    # 选择样本
    if sample_indices is None:
        n_show = min(5, len(spectra))
        sample_indices = np.random.choice(len(spectra), n_show, replace=False)
    else:
        sample_indices = list(sample_indices)
        if any(i < 0 or i >= len(spectra) for i in sample_indices):
            raise IndexError("sample_indices 中存在越界索引")

    # x轴：波长或通道号
    if wavelength is None:
        x = np.arange(spectra.shape[1])
        x_label = 'Channel Index'
    else:
        x = wavelength
        x_label = 'Wavelength (nm)'

    for idx in sample_indices:
        plt.plot(x, spectra[idx], linewidth=1, label=f'Sample {idx}')

    plt.xlabel(x_label)
    plt.ylabel('Spectral Intensity')
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()
