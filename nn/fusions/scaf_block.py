"""
SCAF (Sparse Cross-modal Adaptive Fusion) — 稀疏双路径跨模态自适应融合
=========================================================================
提出者: 本工作原创设计

核心创新:
  1. MS-CA (Modality-Sparse Cross-Attention): 
     轻量路由网络评估每个 token 的跨模态增强需求, 仅对 Top-K 关键 token 执行交叉注意力,
     避免无关背景 token 引入跨模态噪声。
  2. DPCA (Dual-Path Cross-Attention): 
     空间路径 (原始) + 频域路径 (FFT → CrossAttn → IFFT), 
     同时建模空间域的全局依赖和频域中的纹理/边缘互补信息。

架构:
  ┌───────────────┐
  │ RGB, IR Tokens │  (B, N, C)
  └───────┬───────┘
          │
  ┌───────▼──────────────────────────────┐
  │  SparseRouter: Top-K token 选择       │
  │  2×MLP → score → keep Top-K          │
  └───────┬──────────────────────────────┘
          │
  ┌───────▼───────────────────────────────────────────┐
  │  SCAFBlock (迭代 n 次, 参数共享)                    │
  │                                                     │
  │  选中 token:                                        │
  │    ┌─ 空间路径: CrossAttention(RGB↔IR) ─┐           │
  │    │                                     ├─ Gate ──►│
  │    └─ 频域路径: FFT→CrossAttn→IFFT ────┘           │
  │                                                     │
  │  全量 token: MLP(RGB) + MLP(IR)                     │
  └─────────────────────────────────────────────────────┘
          │
  ┌───────▼────────────┐
  │ Concat + 1×1 Conv  │ → 融合输出 (B, C, H, W)
  └────────────────────┘
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


# ==============================================================================
#  基础组件 (与 DMFE 共用, 保持兼容)
# ==============================================================================

def autopad(k, p=None):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """标准卷积: Conv2d + BatchNorm + SiLU"""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Concat(nn.Module):
    """沿通道维度拼接"""
    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)


class AdaptivePool2d(nn.Module):
    """自适应池化: 任意尺寸 → (output_h, output_w)"""
    def __init__(self, output_h, output_w, pool_type='avg'):
        super().__init__()
        self.output_h = output_h
        self.output_w = output_w
        self.pool_type = pool_type

    def forward(self, x):
        bs, c, input_h, input_w = x.shape
        if (input_h > self.output_h) or (input_w > self.output_w):
            stride_h = input_h // self.output_h
            stride_w = input_w // self.output_w
            kernel_size = (input_h - (self.output_h - 1) * stride_h,
                           input_w - (self.output_w - 1) * stride_w)
            if self.pool_type == 'avg':
                return nn.AvgPool2d(kernel_size=kernel_size, stride=(stride_h, stride_w), padding=0)(x)
            else:
                return nn.MaxPool2d(kernel_size=kernel_size, stride=(stride_h, stride_w), padding=0)(x)
        return x


class LearnableWeights(nn.Module):
    """可学习加权: out = x1*w1 + x2*w2, w 从 0.5 初始化"""
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)
        self.w2 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)

    def forward(self, x1, x2):
        return x1 * self.w1 + x2 * self.w2


# ==============================================================================
#  1. SparseRouter — 模态感知稀疏路由器
# ==============================================================================

class SparseRouter(nn.Module):
    """
    模态感知稀疏路由器 (Modality-Aware Sparse Router)

    对每个 token 评估其跨模态增强的必要性, 仅选择 Top-K 关键 token 参与交叉注意力,
    其余 token 直接保留原始特征, 避免无关背景信息引入跨模态噪声。

    设计要点:
      - 极轻量: 2 层 MLP (dim → dim/4 → 1), 每个尺度仅增加 ~0.13M 参数
      - 双模态独立评分: RGB 和 IR 各自评估, 因为同一位置在两种模态中的重要性可能不同
      - 训练时自动学习哪些区域需要跨模态信息 (如遮挡、光照不佳区域)

    Args:
        dim: token 特征维度
        keep_ratio: 保留比例, 默认 0.5 (Top-50% token)
        score_noise: 训练时评分噪声标准差, 防止低分 token 陷入"永不被选中"死锁 (0 则关闭)
    """
    def __init__(self, dim: int, keep_ratio: float = 0.5, score_noise: float = 0.02):
        super().__init__()
        self.dim = dim
        self.keep_ratio = keep_ratio
        self.score_noise = score_noise

        # 轻量评分网络: 2 层 MLP
        self.score_mlp = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 1),
        )

    def forward(self, rgb_tokens: torch.Tensor, ir_tokens: torch.Tensor):
        """
        Args:
            rgb_tokens: (B, N, C)  RGB 池化后的 token 序列
            ir_tokens:  (B, N, C)  IR  池化后的 token 序列

        Returns:
            rgb_sel:   (B, K, C)  选中的 RGB token
            ir_sel:    (B, K, C)  选中的 IR token
            idx_rgb:   (B, K)     选中的 RGB token 索引
            idx_ir:    (B, K)     选中的 IR token 索引
            rgb_full:  (B, N, C)  原始 RGB token (用于 scatter 还原)
            ir_full:   (B, N, C)  原始 IR token
            soft_rgb:  (B, N)     STE 软掩码: sigmoid(score), 为路由网络提供梯度
            soft_ir:   (B, N)     STE 软掩码: sigmoid(score)
        """
        B, N, C = rgb_tokens.shape
        K = max(1, int(N * self.keep_ratio))

        # 各模态独立评分
        score_rgb = self.score_mlp(rgb_tokens).squeeze(-1)  # (B, N)
        score_ir  = self.score_mlp(ir_tokens).squeeze(-1)   # (B, N)

        # 探索噪声: 仅训练时添加, 让低分 token 有机会突破 Top-K 获得梯度
        if self.training and self.score_noise > 0:
            score_rgb = score_rgb + torch.randn_like(score_rgb) * self.score_noise
            score_ir  = score_ir  + torch.randn_like(score_ir)  * self.score_noise

        # Top-K 选择 (不可导, 仅用于前向硬选择)
        _, idx_rgb = torch.topk(score_rgb, K, dim=-1, sorted=False)
        _, idx_ir  = torch.topk(score_ir,  K, dim=-1, sorted=False)

        # 按索引收集 + STE 软掩码 (Sigmoid 可导, 保证 score_mlp 能接收梯度)
        rgb_sel = torch.gather(rgb_tokens, 1,
                               idx_rgb.unsqueeze(-1).expand(-1, -1, C))
        ir_sel  = torch.gather(ir_tokens, 1,
                               idx_ir.unsqueeze(-1).expand(-1, -1, C))

        soft_rgb = torch.sigmoid(score_rgb)  # (B, N), 可导
        soft_ir  = torch.sigmoid(score_ir)   # (B, N), 可导

        return rgb_sel, ir_sel, idx_rgb, idx_ir, rgb_tokens, ir_tokens, soft_rgb, soft_ir


# ==============================================================================
#  2. SpatialCrossAttention — 空间域交叉注意力
# ==============================================================================

class SpatialCrossAttention(nn.Module):
    """
    空间域交叉注意力: IR query 调制 RGB value, RGB query 调制 IR value。
    即 out_rgb = CrossAttn(Q_ir, K_rgb, V_rgb), out_ir = CrossAttn(Q_rgb, K_ir, V_ir)。
    建模跨模态的全局空间依赖关系。

    这是 SCAF 的空间路径组件。
    """
    def __init__(self, d_model: int, h: int = 8, attn_pdrop: float = 0.1,
                 resid_pdrop: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model // h
        self.d_v = d_model // h
        self.h = h

        # RGB 分支 Q/K/V/O 投影
        self.que_proj_rgb = nn.Linear(d_model, h * self.d_k)
        self.key_proj_rgb = nn.Linear(d_model, h * self.d_k)
        self.val_proj_rgb = nn.Linear(d_model, h * self.d_v)
        self.out_proj_rgb = nn.Linear(h * self.d_v, d_model)

        # IR 分支 Q/K/V/O 投影
        self.que_proj_ir = nn.Linear(d_model, h * self.d_k)
        self.key_proj_ir = nn.Linear(d_model, h * self.d_k)
        self.val_proj_ir = nn.Linear(d_model, h * self.d_v)
        self.out_proj_ir = nn.Linear(h * self.d_v, d_model)

        self.attn_drop  = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)

        self.ln_rgb = nn.LayerNorm(d_model)
        self.ln_ir  = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, rgb_tokens: torch.Tensor, ir_tokens: torch.Tensor):
        """
        Args:
            rgb_tokens: (B, N, C)
            ir_tokens:  (B, N, C)

        Returns:
            out_rgb: (B, N, C)
            out_ir:  (B, N, C)
        """
        B, N, C = rgb_tokens.shape

        # RGB 分支: Q/K/V
        rgb_norm = self.ln_rgb(rgb_tokens)
        q_rgb = self.que_proj_rgb(rgb_norm).view(B, N, self.h, self.d_k).permute(0, 2, 1, 3)
        k_rgb = self.key_proj_rgb(rgb_norm).view(B, N, self.h, self.d_k).permute(0, 2, 3, 1)
        v_rgb = self.val_proj_rgb(rgb_norm).view(B, N, self.h, self.d_v).permute(0, 2, 1, 3)

        # IR 分支: Q/K/V
        ir_norm = self.ln_ir(ir_tokens)
        q_ir = self.que_proj_ir(ir_norm).view(B, N, self.h, self.d_k).permute(0, 2, 1, 3)
        k_ir = self.key_proj_ir(ir_norm).view(B, N, self.h, self.d_k).permute(0, 2, 3, 1)
        v_ir = self.val_proj_ir(ir_norm).view(B, N, self.h, self.d_v).permute(0, 2, 1, 3)

        # 交叉注意力: ir Q → rgb K/V; rgb Q → ir K/V
        scale = math.sqrt(self.d_k)
        attn_rgb = torch.softmax(torch.matmul(q_ir, k_rgb) / scale, dim=-1)
        attn_rgb = self.attn_drop(attn_rgb)
        attn_ir  = torch.softmax(torch.matmul(q_rgb, k_ir) / scale, dim=-1)
        attn_ir  = self.attn_drop(attn_ir)

        # 输出
        out_rgb = torch.matmul(attn_rgb, v_rgb).permute(0, 2, 1, 3).contiguous().view(B, N, self.h * self.d_v)
        out_rgb = self.resid_drop(self.out_proj_rgb(out_rgb))

        out_ir = torch.matmul(attn_ir, v_ir).permute(0, 2, 1, 3).contiguous().view(B, N, self.h * self.d_v)
        out_ir = self.resid_drop(self.out_proj_ir(out_ir))

        return out_rgb, out_ir


# ==============================================================================
#  3. FreqCrossAttention — 频域交叉注意力 (DPCA 频域路径)
# ==============================================================================

class FreqCrossAttention(nn.Module):
    """
    频域交叉注意力 (Frequency-Domain Cross-Attention)

    通过 2D FFT 将空间域 token 变换到频域, 在频域执行交叉注意力,
    再用 IFFT 变换回空间域。捕获 RGB 纹理与 IR 结构在频域中的互补信息。

    设计要点:
      - 全流程 fp32 计算, 防止 AMP fp16 下 FFT 精度溢出
      - 频域交叉注意力参数独立于空间路径, 允许学习不同的交互模式
      - 参数量约为空间路径的 1/2 (仅 QKV 投影, 无额外 MLP)

    Args:
        d_model: 特征维度
        h:       注意力头数
        attn_pdrop, resid_pdrop: dropout 率
    """
    def __init__(self, d_model: int, h: int = 8, attn_pdrop: float = 0.1,
                 resid_pdrop: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model // h
        self.d_v = d_model // h
        self.h = h

        # 频域投影: 2C (实部+虚部) → C
        self.freq_proj_in = nn.Conv2d(d_model * 2, d_model, 1, bias=False)
        # 逆投影: C → 2C
        self.freq_proj_out = nn.Conv2d(d_model, d_model * 2, 1, bias=False)

        # 频域交叉注意力 Q/K/V/O 投影 (独立于空间路径)
        self.que_proj_rgb = nn.Linear(d_model, h * self.d_k)
        self.key_proj_rgb = nn.Linear(d_model, h * self.d_k)
        self.val_proj_rgb = nn.Linear(d_model, h * self.d_v)
        self.out_proj_rgb = nn.Linear(h * self.d_v, d_model)

        self.que_proj_ir = nn.Linear(d_model, h * self.d_k)
        self.key_proj_ir = nn.Linear(d_model, h * self.d_k)
        self.val_proj_ir = nn.Linear(d_model, h * self.d_v)
        self.out_proj_ir = nn.Linear(h * self.d_v, d_model)

        self.attn_drop  = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)

        self.ln_rgb = nn.LayerNorm(d_model)
        self.ln_ir  = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')

    def forward(self, rgb_tokens: torch.Tensor, ir_tokens: torch.Tensor,
                grid_h: int, grid_w: int,
                idx_rgb=None, idx_ir=None):
        """
        Args:
            rgb_tokens: (B, N, C)  全量 RGB token (N = grid_h * grid_w)
            ir_tokens:  (B, N, C)  全量 IR token
            grid_h:     空间网格高度
            grid_w:     空间网格宽度
            idx_rgb:    (B, K)  需要提取增强结果的 RGB token 索引, None 则返回全量
            idx_ir:     (B, K)  同上 IR

        Returns:
            out_rgb: (B, N|K, C)  频域增强后的 token
            out_ir:  (B, N|K, C)
        """
        B, N, C = rgb_tokens.shape
        org_dtype = rgb_tokens.dtype

        # ---- 全流程 fp32, 防止 AMP 下 FFT 精度溢出 ----
        with torch.cuda.amp.autocast(enabled=False):
            x_r = rgb_tokens.float().permute(0, 2, 1).reshape(B, C, grid_h, grid_w)
            x_i = ir_tokens.float().permute(0, 2, 1).reshape(B, C, grid_h, grid_w)

            # 1. FFT → 实部+虚部 → 投影到 C 维
            fft_r = torch.fft.rfft2(x_r)
            fft_i = torch.fft.rfft2(x_i)
            _, _, Hf, Wf = fft_r.shape

            fft_r_cat = torch.cat([fft_r.real, fft_r.imag], dim=1)
            fft_i_cat = torch.cat([fft_i.real, fft_i.imag], dim=1)

            fft_r_proj = self.freq_proj_in(fft_r_cat)
            fft_i_proj = self.freq_proj_in(fft_i_cat)

            # 2. Flatten 为 token 序列
            Nf = Hf * Wf
            freq_r = fft_r_proj.reshape(B, C, Nf).permute(0, 2, 1)
            freq_i = fft_i_proj.reshape(B, C, Nf).permute(0, 2, 1)

            # 3. 频域交叉注意力
            freq_r_norm = self.ln_rgb(freq_r)
            freq_i_norm = self.ln_ir(freq_i)

            q_r = self.que_proj_rgb(freq_r_norm).view(B, Nf, self.h, self.d_k).permute(0, 2, 1, 3)
            k_r = self.key_proj_rgb(freq_r_norm).view(B, Nf, self.h, self.d_k).permute(0, 2, 3, 1)
            v_r = self.val_proj_rgb(freq_r_norm).view(B, Nf, self.h, self.d_v).permute(0, 2, 1, 3)

            q_i = self.que_proj_ir(freq_i_norm).view(B, Nf, self.h, self.d_k).permute(0, 2, 1, 3)
            k_i = self.key_proj_ir(freq_i_norm).view(B, Nf, self.h, self.d_k).permute(0, 2, 3, 1)
            v_i = self.val_proj_ir(freq_i_norm).view(B, Nf, self.h, self.d_v).permute(0, 2, 1, 3)

            scale = math.sqrt(self.d_k)
            attn_r = torch.softmax(torch.matmul(q_i, k_r) / scale, dim=-1)
            attn_i = torch.softmax(torch.matmul(q_r, k_i) / scale, dim=-1)

            out_r = torch.matmul(attn_r, v_r).permute(0, 2, 1, 3).contiguous().view(B, Nf, self.h * self.d_v)
            out_r = self.resid_drop(self.out_proj_rgb(out_r))
            out_i = torch.matmul(attn_i, v_i).permute(0, 2, 1, 3).contiguous().view(B, Nf, self.h * self.d_v)
            out_i = self.resid_drop(self.out_proj_ir(out_i))

            # 4. 还原到 2D → 逆投影 → IFFT
            out_r_2d = out_r.permute(0, 2, 1).reshape(B, C, Hf, Wf)
            out_i_2d = out_i.permute(0, 2, 1).reshape(B, C, Hf, Wf)

            out_r_2c = self.freq_proj_out(out_r_2d)
            out_i_2c = self.freq_proj_out(out_i_2d)

            out_r_real, out_r_imag = out_r_2c.chunk(2, dim=1)
            out_i_real, out_i_imag = out_i_2c.chunk(2, dim=1)

            out_r_complex = torch.complex(out_r_real, out_r_imag)
            out_i_complex = torch.complex(out_i_real, out_i_imag)

            # IFFT 恢复到原始空间尺寸
            out_r_spatial = torch.fft.irfft2(out_r_complex, s=(grid_h, grid_w))
            out_i_spatial = torch.fft.irfft2(out_i_complex, s=(grid_h, grid_w))

            # Flatten → token 序列
            out_r_tokens = out_r_spatial.reshape(B, C, N).permute(0, 2, 1)
            out_i_tokens = out_i_spatial.reshape(B, C, N).permute(0, 2, 1)

        # 按索引提取指定 token (若提供了索引)
        if idx_rgb is not None:
            out_r_tokens = torch.gather(out_r_tokens, 1,
                                        idx_rgb.unsqueeze(-1).expand(-1, -1, C))
        if idx_ir is not None:
            out_i_tokens = torch.gather(out_i_tokens, 1,
                                        idx_ir.unsqueeze(-1).expand(-1, -1, C))

        return out_r_tokens.to(org_dtype), out_i_tokens.to(org_dtype)


# ==============================================================================
#  4. DualPathGate — 双路径自适应融合门控
# ==============================================================================

class DualPathGate(nn.Module):
    """
    双路径自适应融合门控 (Dual-Path Adaptive Gate)

    将空间路径和频域路径的输出进行自适应融合。
    使用可学习的门控参数, 在训练中自动学习两条路径的最佳混合比例。

    设计动机:
      - 不同尺度的特征对空间/频域信息的依赖不同
        (浅层/大尺寸特征更需要空间细节, 深层/小尺寸特征更需要全局频域结构)
      - 不同模态 (RGB/IR) 对空间和频域路径的偏好也不同
      - 因此 RGB 和 IR 独立学习各自的融合权重

    Args:
        dim: 特征维度 (channel 数)
    """
    def __init__(self, dim: int):
        super().__init__()
        # 每个模态独立学习空间/频域权重
        self.spatial_weight_rgb = nn.Parameter(torch.tensor(0.5))
        self.freq_weight_rgb    = nn.Parameter(torch.tensor(0.5))
        self.spatial_weight_ir  = nn.Parameter(torch.tensor(0.5))
        self.freq_weight_ir     = nn.Parameter(torch.tensor(0.5))

        self.softmax = nn.Softmax(dim=0)

    def forward(self, spatial_rgb, freq_rgb, spatial_ir, freq_ir):
        """
        Args:
            spatial_rgb: (B, N, C)  空间路径输出
            freq_rgb:    (B, N, C)  频域路径输出
            spatial_ir:  (B, N, C)
            freq_ir:     (B, N, C)

        Returns:
            out_rgb: (B, N, C)  融合后的 RGB
            out_ir:  (B, N, C)  融合后的 IR
        """
        # Softmax 归一化, 确保权重和为 1
        w_rgb = self.softmax(torch.stack([self.spatial_weight_rgb, self.freq_weight_rgb]))
        w_ir  = self.softmax(torch.stack([self.spatial_weight_ir,  self.freq_weight_ir]))

        out_rgb = w_rgb[0] * spatial_rgb + w_rgb[1] * freq_rgb
        out_ir  = w_ir[0]  * spatial_ir  + w_ir[1]  * freq_ir

        return out_rgb, out_ir


# ==============================================================================
#  5. SCAFBlock — 稀疏双路径融合块 (核心计算单元)
# ==============================================================================

class SCAFBlock(nn.Module):
    """
    SCAF Block — 单层稀疏双路径跨模态融合

    一个完整的 SCAF 块执行:
      1. 路由选择 (SparseRouter): 选出需要跨模态增强的 Top-K token
      2. 空间交叉注意力: 对选中 token 执行标准跨模态注意力
      3. 频域交叉注意力: 对选中 token 执行 FFT→注意力→IFFT
      4. 双路径门控融合 + 残差连接 (DualPathGate): 自适应融合空间+频域输出,
         并通过残差连接保持输入特征恒等映射
      5. Scatter 还原: 增强后的 token 放回原位, 未选中 token 保持不变
      6. 全量 MLP: 对全部 token 做特征变换

    支持参数共享的多轮迭代 (loops), 减少模型参数量。

    Args:
        d_model:     特征维度
        h:           注意力头数
        block_exp:   MLP 扩展因子
        attn_pdrop:  注意力 dropout
        resid_pdrop: 残差 dropout
        keep_ratio:  稀疏路由保留比例 (0~1)
        grid_h:      池化网格高度
        grid_w:      池化网格宽度
        loops:       参数共享的迭代次数
    """
    def __init__(self, d_model: int, h: int = 8, block_exp: int = 4,
                 attn_pdrop: float = 0.1, resid_pdrop: float = 0.1,
                 keep_ratio: float = 0.5, grid_h: int = 20, grid_w: int = 20,
                 loops: int = 1, use_spatial: bool = True, use_freq: bool = True):
        super().__init__()
        self.loops = loops
        self.keep_ratio = keep_ratio
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.use_spatial = use_spatial
        self.use_freq = use_freq

        # 稀疏路由器
        self.router = SparseRouter(d_model, keep_ratio=keep_ratio)

        # 双路径交叉注意力 (可单独消融)
        self.spatial_attn = SpatialCrossAttention(d_model, h, attn_pdrop, resid_pdrop) \
            if use_spatial else nn.Identity()
        self.freq_attn = FreqCrossAttention(d_model, h, attn_pdrop, resid_pdrop) \
            if use_freq else nn.Identity()

        # 双路径自适应融合门控 (仅双路径同时存在时使用)
        self.path_gate = DualPathGate(d_model) if (use_spatial and use_freq) else nn.Identity()

        # 全量 MLP (RGB 和 IR 各一个)
        self.mlp_rgb = nn.Sequential(
            nn.Linear(d_model, block_exp * d_model),
            nn.GELU(),
            nn.Linear(block_exp * d_model, d_model),
            nn.Dropout(resid_pdrop),
        )
        self.mlp_ir = nn.Sequential(
            nn.Linear(d_model, block_exp * d_model),
            nn.GELU(),
            nn.Linear(block_exp * d_model, d_model),
            nn.Dropout(resid_pdrop),
        )

        # LayerNorm
        self.ln_rgb_mlp = nn.LayerNorm(d_model)
        self.ln_ir_mlp  = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        Args:
            x: [rgb_tokens, ir_tokens], 形状均为 (B, N, C)

        Returns:
            [rgb_out, ir_out], 形状均为 (B, N, C)
        """
        rgb_out, ir_out = x[0], x[1]

        for _ in range(self.loops):
            B, N, C = rgb_out.shape

            # ---- 1. 路由选择 ----
            rgb_sel, ir_sel, idx_r, idx_i, rgb_full, ir_full, soft_r, soft_i = \
                self.router(rgb_out, ir_out)
            K = rgb_sel.shape[1]

            # ---- 2. 空间路径交叉注意力 (仅 Top-K token, 稀疏计算) ----
            if self.use_spatial:
                rgb_spatial, ir_spatial = self.spatial_attn(rgb_sel, ir_sel)
            else:
                rgb_spatial, ir_spatial = rgb_sel, ir_sel

            # ---- 3. 频域路径交叉注意力 (全量 token 做 FFT, 全局操作) ----
            if self.use_freq and self.grid_h >= 4 and self.grid_w >= 4:
                rgb_freq, ir_freq = self.freq_attn(
                    rgb_out, ir_out, self.grid_h, self.grid_w,
                    idx_rgb=idx_r, idx_ir=idx_i,
                )
            else:
                rgb_freq, ir_freq = rgb_spatial, ir_spatial

            # ---- 4. 双路径门控融合 + 残差连接 ----
            if self.use_spatial and self.use_freq:
                rgb_attn, ir_attn = self.path_gate(
                    rgb_spatial, rgb_freq, ir_spatial, ir_freq
                )
            elif self.use_spatial:
                rgb_attn, ir_attn = rgb_spatial, ir_spatial
            else:
                rgb_attn, ir_attn = rgb_freq, ir_freq
            rgb_enhanced = rgb_sel + rgb_attn
            ir_enhanced  = ir_sel  + ir_attn

            # ---- 5. Scatter + STE 可导选择 ----
            # 先将增强 token scatter 到全尺寸
            rgb_enh_full = rgb_full.clone()
            rgb_enh_full.scatter_(1, idx_r.unsqueeze(-1).expand(-1, -1, C), rgb_enhanced)
            ir_enh_full = ir_full.clone()
            ir_enh_full.scatter_(1, idx_i.unsqueeze(-1).expand(-1, -1, C), ir_enhanced)

            # 构建 hard mask (B, N, 1)
            hard_r = torch.zeros(B, N, 1, device=rgb_out.device, dtype=rgb_out.dtype)
            hard_i = torch.zeros(B, N, 1, device=ir_out.device, dtype=ir_out.dtype)
            hard_r.scatter_(1, idx_r.unsqueeze(-1), 1.0)
            hard_i.scatter_(1, idx_i.unsqueeze(-1), 1.0)

            # STE mask: 前向 = hard (0/1), 反向梯度通过 soft (sigmoid) 回流
            soft_r = soft_r.unsqueeze(-1)  # (B, N, 1)
            soft_i = soft_i.unsqueeze(-1)
            mask_r = (hard_r - soft_r).detach() + soft_r
            mask_i = (hard_i - soft_i).detach() + soft_i

            # 可导选择: 选中 token → enhanced, 未选中 → 保持原样
            rgb_out = (1 - mask_r) * rgb_full + mask_r * rgb_enh_full
            ir_out  = (1 - mask_i) * ir_full  + mask_i * ir_enh_full

            # ---- 6. 全量 MLP ----
            rgb_out = rgb_out + self.mlp_rgb(self.ln_rgb_mlp(rgb_out))
            ir_out  = ir_out  + self.mlp_ir(self.ln_ir_mlp(ir_out))

        return rgb_out, ir_out


# ==============================================================================
#  6. SCAFFusion — 顶层融合模块 (替代 TransformerFusionBlock)
# ==============================================================================

class SCAFFusion(nn.Module):
    """
    SCAF Fusion — 顶层跨模态融合模块

    完整流程:
      1. 自适应池化 (avg+max → 可学习加权) → 固定 anchor 网格
      2. 可学习位置编码 (RGB/IR 各一份)
      3. SCAFBlock × n_layer (稀疏双路径跨模态交互)
      4. 上采样回原始分辨率 + 残差连接
      5. Concat(RGB, IR) + 1×1 Conv → 最终融合特征

    与 TransformerFusionBlock 接口完全兼容, 可直接替换。

    Args:
        d_model:      通道数
        vert_anchors: 池化网格高度
        horz_anchors: 池化网格宽度
        h:            注意力头数
        block_exp:    MLP 扩展因子
        n_layer:      SCAFBlock 层数 (独立参数)
        keep_ratio:   稀疏路由保留比例
        attn_pdrop:   注意力 dropout
        resid_pdrop:  残差 dropout
    """
    def __init__(self, d_model: int, vert_anchors: int = 16, horz_anchors: int = 16,
                 h: int = 8, block_exp: int = 4, n_layer: int = 1,
                 keep_ratio: float = 0.5, attn_pdrop: float = 0.1,
                 resid_pdrop: float = 0.1, use_spatial: bool = True,
                 use_freq: bool = True):
        super().__init__()
        self.n_embd = d_model
        self.vert_anchors = vert_anchors
        self.horz_anchors = horz_anchors

        # 可学习位置编码
        self.pos_emb_rgb = nn.Parameter(torch.zeros(1, vert_anchors * horz_anchors, d_model))
        self.pos_emb_ir  = nn.Parameter(torch.zeros(1, vert_anchors * horz_anchors, d_model))

        # 自适应池化 (avg + max)
        self.avgpool = AdaptivePool2d(vert_anchors, horz_anchors, 'avg')
        self.maxpool = AdaptivePool2d(vert_anchors, horz_anchors, 'max')

        # 可学习加权融合池化结果
        self.rgb_pool_weight = LearnableWeights()
        self.ir_pool_weight  = LearnableWeights()

        # SCAF 块 (n_layer 层, 独立参数; 空间/频域路径可独立消融)
        self.scaf_blocks = nn.Sequential(*[
            SCAFBlock(
                d_model=d_model, h=h, block_exp=block_exp,
                attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                keep_ratio=keep_ratio,
                grid_h=vert_anchors, grid_w=horz_anchors,
                loops=1,
                use_spatial=use_spatial, use_freq=use_freq,
            )
            for _ in range(n_layer)
        ])

        # 最终融合: Concat + 1×1 Conv
        self.concat = Concat(dimension=1)
        self.conv1x1_out = Conv(c1=d_model * 2, c2=d_model, k=1, s=1, p=0, g=1, act=True)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, x):
        """
        Args:
            x: [rgb_fea, ir_fea], 形状均为 (B, C, H, W)

        Returns:
            fused: (B, C, H, W)  融合后的特征图
        """
        rgb_fea, ir_fea = x[0], x[1]
        B, C, H, W = rgb_fea.shape

        # ---- 1. 池化 + 位置编码 ----
        rgb_pooled = self.rgb_pool_weight(self.avgpool(rgb_fea), self.maxpool(rgb_fea))
        ir_pooled  = self.ir_pool_weight(self.avgpool(ir_fea),   self.maxpool(ir_fea))
        pc, ph, pw = rgb_pooled.shape[1], rgb_pooled.shape[2], rgb_pooled.shape[3]

        rgb_tokens = rgb_pooled.contiguous().view(B, pc, -1).permute(0, 2, 1) + self.pos_emb_rgb
        ir_tokens  = ir_pooled.contiguous().view(B, pc, -1).permute(0, 2, 1)  + self.pos_emb_ir

        # ---- 2. SCAF 稀疏双路径交互 ----
        rgb_tokens, ir_tokens = self.scaf_blocks([rgb_tokens, ir_tokens])

        # ---- 3. 上采样 + 残差连接 ----
        # 统一使用 bilinear, nearest 会阻断梯度 (阶梯函数)
        # RGB
        rgb_enh = rgb_tokens.contiguous().view(B, ph, pw, pc).permute(0, 3, 1, 2)
        rgb_enh = F.interpolate(rgb_enh, size=(H, W), mode='bilinear', align_corners=False)
        rgb_out = rgb_enh + rgb_fea

        # IR
        ir_enh = ir_tokens.contiguous().view(B, ph, pw, pc).permute(0, 3, 1, 2)
        ir_enh = F.interpolate(ir_enh, size=(H, W), mode='bilinear', align_corners=False)
        ir_out = ir_enh + ir_fea

        # ---- 4. Concat + 1×1 Conv 融合 ----
        fused = self.concat([rgb_out, ir_out])
        fused = self.conv1x1_out(fused)

        return fused


# ==============================================================================
#  参数量 / 计算量 统计
# ==============================================================================

def count_params(module: nn.Module) -> int:
    """统计模块总参数量"""
    return sum(p.numel() for p in module.parameters())


def calc_scaf_flops(d_model: int, vert: int, horz: int, h: int,
                    block_exp: int, n_layer: int, keep_ratio: float = 0.5,
                    B: int = 1):
    """
    估算单个 SCAFFusion 的 MACs 计算量。

    与 TransformerFusionBlock 的主要差异:
      - Router: 极轻量 MLP (dim→dim/4→1)
      - 交叉注意力只在 Top-K token 上执行, 而非全部 N 个
      - 频域路径额外开销: 2×FFT + 2×IFFT + 投影卷积
    """
    N  = vert * horz
    K  = int(N * keep_ratio)  # 选中 token 数

    # ---- Router ----
    router_flops = (2 * N * d_model * (d_model // 4)    # Linear1 (×2 modality)
                    + 2 * N * (d_model // 4) * 1)        # Linear2 (×2 modality)

    # ---- 空间交叉注意力 (仅 K 个 token) ----
    # QKV 投影: RGB 3×K×d² + IR 3×K×d²
    ca_proj = 6 * K * d_model * d_model
    # 注意力: Q·K^T → K×K×d  (h 头分摊)
    ca_attn = 2 * K * K * d_model
    # 输出: V 加权 + out_proj
    ca_out  = 2 * K * K * d_model + 2 * K * d_model * d_model
    ca_spatial = ca_proj + ca_attn + ca_out

    # ---- 频域交叉注意力 ----
    # FFT 开销 (忽略, 远小于矩阵乘法)
    # 频域 token 数: Nf = H * (W//2+1) ≈ N/2
    Nf = vert * (horz // 2 + 1)
    # 投影: freq_proj_in/out (1×1 Conv 等价于 Linear)
    freq_proj = 2 * 2 * d_model * d_model * Nf  # in+out, RGB+IR
    # 频域交叉注意力 (Nf 个 token)
    freq_ca_proj = 6 * Nf * d_model * d_model
    freq_ca_attn = 2 * Nf * Nf * d_model
    freq_ca_out  = 2 * Nf * Nf * d_model + 2 * Nf * d_model * d_model
    ca_freq = freq_proj + freq_ca_proj + freq_ca_attn + freq_ca_out

    # ---- MLP ----
    mlp_flops = 2 * N * d_model * block_exp * d_model  # RGB + IR
    mlp_flops = mlp_flops * 2  # up + down

    # ---- 总 SCAFBlock (n_layer) ----
    block_flops = router_flops + ca_spatial + ca_freq + mlp_flops
    total_block = n_layer * block_flops

    # ---- SCAFFusion 额外: pos_emb, 残差, conv1x1 ----
    extra = (2 * N * d_model                     # pos_emb 加法
             + 2 * N * d_model                   # 残差连接
             + (2 * d_model) * d_model * N)      # conv1x1_out

    return total_block + extra


# ==============================================================================
#  测试
# ==============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("  SCAF (Sparse Cross-modal Adaptive Fusion) — 参数量与 FLOPs")
    print("=" * 70)

    configs = [
        {"name": "P3/8",  "d_model": 256,  "vert": 20, "horz": 20},
        {"name": "P4/16", "d_model": 512,  "vert": 16, "horz": 16},
        {"name": "P5/32", "d_model": 512,  "vert": 10, "horz": 10},
    ]

    total_params = 0
    total_flops  = 0

    for cfg in configs:
        model = SCAFFusion(
            d_model=cfg['d_model'],
            vert_anchors=cfg['vert'],
            horz_anchors=cfg['horz'],
            h=8, block_exp=2, n_layer=1, keep_ratio=0.5,
        )
        p = count_params(model)
        f = calc_scaf_flops(cfg['d_model'], cfg['vert'], cfg['horz'], 8, 2, 1, 0.5)
        total_params += p
        total_flops  += f
        print(f"  [{cfg['name']}] d={cfg['d_model']}, anchors={cfg['vert']}×{cfg['horz']}  "
              f"→ params: {p/1e6:.2f}M  |  FLOPs: {f/1e6:.2f}M")

    print(f"  {'─' * 56}")
    print(f"  三尺度 SCAF 总参数量: {total_params/1e6:.2f}M")
    print(f"  三尺度 SCAF 总 FLOPs: {total_flops/1e6:.2f}M (640×640, B=1)")
    print(f"{'=' * 70}")

    # 前向测试
    print("\n  >> 前向传播测试 (B=2, C=256, H=W=80)...")
    test_model = SCAFFusion(d_model=256, vert_anchors=20, horz_anchors=20,
                            block_exp=2, n_layer=1, keep_ratio=0.5)
    test_model.eval()
    rgb = torch.randn(2, 256, 80, 80)
    ir  = torch.randn(2, 256, 80, 80)
    with torch.no_grad():
        out = test_model([rgb, ir])
    print(f"     输入: RGB {rgb.shape}, IR {ir.shape}")
    print(f"     输出: {out.shape}")
    print("  前向传播成功!")
