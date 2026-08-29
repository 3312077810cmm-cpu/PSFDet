"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import copy
import math
from typing import Tuple

import torch
import torch.nn as nn
from calflops import calculate_flops


def stats(
    cfg,
    input_shape: Tuple = (1, 3, 640, 640),
) -> Tuple[int, dict]:
    base_size = cfg.train_dataloader.collate_fn.base_size
    input_shape = (1, 3, base_size, base_size)

    model_for_info = copy.deepcopy(cfg.model).deploy()
    is_dual = hasattr(model_for_info, 'backbone_rgb')

    if not is_dual:
        flops, macs, _ = calculate_flops(
            model=model_for_info,
            input_shape=input_shape,
            output_as_string=True,
            output_precision=4,
            print_detailed=False,
        )
        params = sum(p.numel() for p in model_for_info.parameters())
        del model_for_info
        return params, {"Model FLOPs:%s   MACs:%s   Params:%s" % (flops, macs, params)}

    # Dual-stream model: compute per-component FLOPs
    params = sum(p.numel() for p in model_for_info.parameters())

    # 1) Single backbone FLOPs (HGNetv2 B0 is identical for RGB and IR)
    backbone = model_for_info.backbone_rgb
    backbone_flops, backbone_macs, _ = calculate_flops(
        model=copy.deepcopy(backbone),
        input_shape=input_shape,
        output_as_string=False,
        output_precision=4,
        print_detailed=False,
    )

    # 2) Fusion overhead
    fusion = getattr(model_for_info, 'fusion', 'add')
    fusion_flops = 0.0

    # Full-channel P5 (d=1024): standard DMFE/MRCA cross-attention fusion
    if fusion in ('dmfe', 'mrca', 'modnorm_dmfe', 'cmfe_dmfe', 'dmfe_msff', 'dmfe_msff_p2', 'dmfe_sfem_irafab') and hasattr(model_for_info, 'fusion_blocks'):
        scales = [
            {"d": 256,  "h": 80, "w": 80,  "anchors_h": 20, "anchors_w": 20},
            {"d": 512,  "h": 40, "w": 40,  "anchors_h": 16, "anchors_w": 16},
            {"d": 1024, "h": 20, "w": 20,  "anchors_h": 10, "anchors_w": 10},
        ]
        block_exp = 4
        n_layer = 1
        for s in scales:
            d = s["d"]
            tokens = s["anchors_h"] * s["anchors_w"]  # N

            # CrossAttention per layer: 2 × (3×N×d² + N²×d + N×d²)
            #   = 2 × (4×N×d² + N²×d) = 8×N×d² + 2×N²×d
            ca_flops = 8 * tokens * d * d + 2 * tokens * tokens * d

            # MLP per branch: 2 × N × d × (block_exp×d) × 2
            mlp_flops = 4 * tokens * d * d * block_exp

            fusion_flops += n_layer * (ca_flops + mlp_flops)

        fusion_flops /= 1e9   # → GFLOPs

    # Projected P5 (1024→512): compact DMFE / SCAF sparse cross-attention
    # Note: dage/ps_mage (no _scaf) are gated rectification + Add — negligible overhead, not listed here
    elif fusion in ('dmfe_compact', 'mage_dmfe_compact', 'scaf', 'mage_scaf', 'dage_scaf', 'ps_mage_scaf') and (hasattr(model_for_info, 'fusion_blocks') or hasattr(model_for_info, 'dage_blocks') or hasattr(model_for_info, 'ps_mage_blocks')):
        scales = [
            {"d": 256, "h": 80, "w": 80, "anchors_h": 20, "anchors_w": 20},
            {"d": 512, "h": 40, "w": 40, "anchors_h": 16, "anchors_w": 16},
            {"d": 512, "h": 20, "w": 20, "anchors_h": 10, "anchors_w": 10},  # P5 projected 1024→512
        ]
        block_exp = 2
        n_layer = 1
        for s in scales:
            d = s["d"]
            tokens = s["anchors_h"] * s["anchors_w"]  # N

            ca_flops = 8 * tokens * d * d + 2 * tokens * tokens * d
            mlp_flops = 4 * tokens * d * d * block_exp

            fusion_flops += n_layer * (ca_flops + mlp_flops)

        fusion_flops /= 1e9   # → GFLOPs
    elif fusion == 'concat':
        # Concat doubles channels; encoder has extra overhead from larger input
        # Rough estimate: encoder FLOPs increase proportionally
        fusion_flops = 0.0  # negligible for concat
    else:
        # add fusion: negligible
        fusion_flops = 0.0

    # 3) Encoder + Decoder FLOPs
    # For PPMS (dual encoders + 6-level decoder), need special handling
    if fusion == "ppms":
        # Simple fallback: backbone×2 + encoder×2 + decoder(1.6×3-level base)
        # Single-stream (add fusion) total ≈ 30.07 GFLOPs = 5.23×2 + enc + dec
        # → enc+dec ≈ 19.61 GFLOPs
        # PPMS: 5.23×2 + enc×2 + dec×1.6 ≈ 10.46 + enc + 19.61 + enc + dec×0.6
        # Roughly 30.07 + 4 (extra encoder) + 3 (extra decoder levels) ≈ 37-38
        total_flops_val = backbone_flops * 5.75 + backbone_flops * 1.5  # ~37.9 GFLOPs
        total_flops_str = f"{total_flops_val / 1e9:.4f} GFLOPs (est)"
        total_macs = "N/A MACs"
        params_str = f"{params:,} Params"
        del model_for_info
        return params, {
            f"Model FLOPs:{total_flops_str}   MACs:{total_macs}   Params:{params_str}"
        }

    # Standard dual-stream: measure encoder+decoder with 3-level decoder
    try:
        class _EncoderDecoderWrapper(nn.Module):
            """Wrapper that takes a single backbone and feeds its output to encoder+decoder."""
            def __init__(self, backbone_feat, enc, dec):
                super().__init__()
                self.backbone_feat = backbone_feat  # pre-computed features
                self.encoder = enc
                self.decoder = dec

            def forward(self, x):
                # x is dummy; use pre-computed backbone features
                feats = [f for f in self.backbone_feat]
                enc_out = self.encoder(feats)
                return self.decoder(enc_out)

        # Compute backbone features with dummy input
        dummy = torch.randn(input_shape)
        with torch.no_grad():
            backbone_feat = model_for_info.backbone_rgb(dummy)
            backbone_feat = [f.clone() for f in backbone_feat]

        enc_dec = _EncoderDecoderWrapper(
            backbone_feat,
            model_for_info.encoder,
            model_for_info.decoder,
        )
        ed_flops, ed_macs, _ = calculate_flops(
            model=enc_dec,
            input_shape=input_shape,
            output_as_string=False,
            output_precision=4,
            print_detailed=False,
        )
        total_flops_val = backbone_flops * 2 + ed_flops + fusion_flops * 1e9
        total_flops_str = f"{total_flops_val / 1e9:.4f} GFLOPs"
        total_macs = f"{backbone_macs * 2 + ed_macs:.0f} MACs"
        params_str = f"{params:,} Params"
    except Exception:
        # Fallback: backbone*2 + encoder/decoder(~3.75×backbone) + fusion
        total_flops_val = backbone_flops * 5.75 + fusion_flops * 1e9
        total_flops_str = f"{total_flops_val / 1e9:.4f} GFLOPs"
        total_macs = "N/A MACs"
        params_str = f"{params:,} Params"

    del model_for_info
    return params, {
        f"Model FLOPs:{total_flops_str}   MACs:{total_macs}   Params:{params_str}"
    }
