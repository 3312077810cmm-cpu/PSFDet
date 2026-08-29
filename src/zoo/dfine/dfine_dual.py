"""
D-FINE Dual-Stream Model (RGB + IR)
Mid-level fusion with multiple strategies: add, concat, dmfe.
"""
import copy
import torch
import torch.nn as nn

from ...core import register

__all__ = ["DFINE_Dual"]


@register()
class DFINE_Dual(nn.Module):
    __inject__ = [
        "backbone_rgb",
        "backbone_ir",
        "encoder",
        "decoder",
    ]

    def __init__(
        self,
        backbone_rgb: nn.Module,
        backbone_ir: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        fusion: str = "add",
        dmfe_opts: dict = None,
    ):
        super().__init__()
        self.backbone_rgb = backbone_rgb
        self.backbone_ir = backbone_ir
        self.encoder = encoder
        self.decoder = decoder
        self.fusion = fusion
        self.modnorm_blocks = None
        self.fusion_blocks = None

        # ---- PPMS: 双路编码器 + 6层 decoder (不预先融合) ----
        if self.fusion == "ppms":
            from nn.fusions.ppms_deformable_attn import DualModalEncoder
            # 获取编码器输出通道数用于模态嵌入
            modal_dim = getattr(encoder, 'hidden_dim', 256)
            self.dual_encoder = DualModalEncoder(encoder, modal_dim=modal_dim)
            self.encoder = nn.Identity()  # 释放原始 encoder 参数 (已由 dual_encoder 持有副本)

        # ---- ModalityNorm standalone (cross-modal statistics alignment only) ----
        if self.fusion == "modnorm":
            from nn.fusions.modality_norm import ModalityNorm

            modnorm_scales = [256, 512, 1024]  # P3, P4, P5 channels
            self.modnorm_blocks = nn.ModuleList([
                nn.ModuleDict({
                    "rgb2ir": ModalityNorm(nc=c),  # RGB stats → normalize IR
                    "ir2rgb": ModalityNorm(nc=c),  # IR stats → normalize RGB
                })
                for c in modnorm_scales
            ])
            self.fusion_blocks = None

        # ---- ModalityNorm + DMFE combined fusion ----
        elif self.fusion == "modnorm_dmfe":
            from nn.fusions.modality_norm import ModalityNorm
            from nn.fusions.dmfe import TransformerFusionBlock

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 4)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20, "c": 256},    # P3
                {"d_model": 512,  "vert": 16, "horz": 16, "c": 512},    # P4
                {"d_model": 1024, "vert": 10, "horz": 10, "c": 1024},   # P5
            ]

            # ModalityNorm: cross-modal statistics alignment (pre-processing)
            self.modnorm_blocks = nn.ModuleList([
                nn.ModuleDict({
                    "rgb2ir": ModalityNorm(nc=s["c"]),
                    "ir2rgb": ModalityNorm(nc=s["c"]),
                })
                for s in fusion_scales
            ])

            # DMFE fusion: cross-attention on aligned features
            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

        # ---- CMFE + DMFE: cross-modal frequency enhancement before DMFE (P3 only) ----
        elif self.fusion == "cmfe_dmfe":
            from nn.fusions.dmfe import TransformerFusionBlock
            from nn.blocks.cmfe import CMFE

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 4)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},
                {"d_model": 512,  "vert": 16, "horz": 16},
                {"d_model": 1024, "vert": 10, "horz": 10},
            ]

            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            # CMFE: P3 尺度跨模态频域增强, 参数仅 +0.18M
            cmfe_e = dmfe_opts.get("cmfe_e", 0.25)
            self.cmfe = CMFE(dim=256, e=cmfe_e)

        # ---- DMFE + MSFF-FE: DMFE fusion + frequency enhancement on P3+P4 (S2+S3) ----
        elif self.fusion == "dmfe_msff":
            from nn.fusions.dmfe import TransformerFusionBlock
            from nn.blocks.msff_fe import MFFF

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 4)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},   # P3: stride 8,  80×80
                {"d_model": 512,  "vert": 16, "horz": 16},   # P4: stride 16, 40×40
                {"d_model": 1024, "vert": 10, "horz": 10},   # P5: stride 32, 20×20
            ]

            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            # MSFF-FE: 作用于 P3 和 P4 (对应 UAV-DETR 的 S2 和 S3)
            # P3 (80x80, 256ch) + P4 (40x40, 512ch)
            # P5 (20x20, 1024ch) 不增强 (对应 UAV-DETR 中 S4/S5 走其他路径)
            msff_e = dmfe_opts.get("msff_e", 0.25)
            self.msff_fe_p3 = MFFF(dim=256, e=msff_e)   # P3: 256ch -> 64ch 经 FFT
            self.msff_fe_p4 = MFFF(dim=512, e=msff_e)   # P4: 512ch -> 128ch 经 FFT

        # ---- DMFE + MSFF-FE + P2: P2 MSFF only, P3 DMFE+MSFF, P4/P5 DMFE only ----
        elif self.fusion == "dmfe_msff_p2":
            from nn.fusions.dmfe import TransformerFusionBlock
            from nn.blocks.msff_fe import MFFF

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 4)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},   # P3: stride 8
                {"d_model": 512,  "vert": 16, "horz": 16},   # P4: stride 16
                {"d_model": 1024, "vert": 10, "horz": 10},   # P5: stride 32
            ]

            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            # MSFF-FE: P2 各模态分别增强, P3 融合后增强, P4/P5 不增强
            msff_e = dmfe_opts.get("msff_e", 0.25)
            self.msff_p2_rgb = MFFF(dim=64, e=msff_e)    # RGB P2: 64ch -> 16ch FFT
            self.msff_p2_ir  = MFFF(dim=64, e=msff_e)    # IR P2:  64ch -> 16ch FFT
            self.msff_fe_p3  = MFFF(dim=256, e=msff_e)   # fused P3: 256ch -> 64ch FFT

        # ---- DMFE fusion blocks (one per scale) ----
        elif self.fusion == "dmfe":
            from nn.fusions.dmfe import TransformerFusionBlock

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 4)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            # Channel → anchor mapping for 3 feature scales
            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},   # P3: stride 8,  80×80
                {"d_model": 512,  "vert": 16, "horz": 16},   # P4: stride 16, 40×40
                {"d_model": 1024, "vert": 10, "horz": 10},   # P5: stride 32, 20×20
            ]

            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

        # ---- DMFE Compact: block_exp=2 + P5 投影压缩 (1024→512→1024) ----
        elif self.fusion == "dmfe_compact":
            from nn.fusions.dmfe import TransformerFusionBlock

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 2)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},   # P3
                {"d_model": 512,  "vert": 16, "horz": 16},   # P4
                {"d_model": 512,  "vert": 10, "horz": 10},   # P5: 1024→512 投影后融合
            ]

            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            # P5 前后投影: 1024 → 512 → DMFE → 1024
            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- DMFE + SFEM + IR-AFAB: P3 双流预增强, P3/P4/P5 全 DMFE ----
        elif self.fusion == "dmfe_sfem_irafab":
            from nn.fusions.dmfe import TransformerFusionBlock
            from nn.blocks.sfem import SFEM
            from nn.blocks.ir_afab import IR_AFAB

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 4)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},   # P3
                {"d_model": 512,  "vert": 16, "horz": 16},   # P4
                {"d_model": 1024, "vert": 10, "horz": 10},   # P5
            ]

            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            # P3 only: SFEM (RGB) + IR-AFAB (IR)
            sfem_opts = dmfe_opts.get("sfem_opts", {})
            sfem_n = sfem_opts.get("n", 1)
            sfem_e = sfem_opts.get("e", 0.5)
            self.sfem_p3 = SFEM(256, 256, n=sfem_n, e=sfem_e)

            irafab_opts = dmfe_opts.get("irafab_opts", {})
            irafab_n = irafab_opts.get("n", 1)
            irafab_e = irafab_opts.get("e", 0.5)
            self.ir_afab_p3 = IR_AFAB(256, 256, n=irafab_n, c3k=False, e=irafab_e)

        # ---- MAGE + BiTE: CVPR 2026 gated-pre-rectification + linearised-attention fusion ----
        elif self.fusion == "mage_bite":
            from nn.fusions.mage import MAGE
            from nn.fusions.bite import BiTE

            if dmfe_opts is None:
                dmfe_opts = {}
            mage_reduction = dmfe_opts.get("mage_reduction", 1)
            mage_lambda_c = dmfe_opts.get("mage_lambda_c", 0.5)
            mage_lambda_s = dmfe_opts.get("mage_lambda_s", 0.5)
            bite_reduction = dmfe_opts.get("bite_reduction", 4)
            bite_num_heads = dmfe_opts.get("bite_num_heads", 4)
            bite_norm = dmfe_opts.get("bite_norm", "bn")

            # P3/P4 native dims; P5 projected (1024->512) for efficiency
            mage_scales = [256, 512, 512]   # P3, P4, P5(proj)
            self.mage_blocks = nn.ModuleList([
                MAGE(dim=d, reduction=mage_reduction,
                     lambda_c=mage_lambda_c, lambda_s=mage_lambda_s)
                for d in mage_scales
            ])

            NormLayer = nn.BatchNorm2d if bite_norm == "bn" else nn.LayerNorm
            self.bite_blocks = nn.ModuleList([
                BiTE(dim=d, reduction=bite_reduction,
                     num_heads=bite_num_heads, norm_layer=NormLayer)
                for d in mage_scales
            ])

            # P5: 1024 -> 512 -> MAGE+BiTE -> 1024
            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up   = nn.Conv2d(512, 1024, 1)

        # ---- BiTE standalone: linearised cross-attention fusion (no MAGE) ----
        elif self.fusion == "bite":
            from nn.fusions.bite import BiTE

            if dmfe_opts is None:
                dmfe_opts = {}
            bite_reduction = dmfe_opts.get("bite_reduction", 4)
            bite_num_heads = dmfe_opts.get("bite_num_heads", 4)
            bite_norm = dmfe_opts.get("bite_norm", "bn")

            # P3/P4/P5 native dims (no projection)
            bite_scales = [256, 512, 1024]
            NormLayer = nn.BatchNorm2d if bite_norm == "bn" else nn.LayerNorm
            self.bite_blocks = nn.ModuleList([
                BiTE(dim=d, reduction=bite_reduction,
                     num_heads=bite_num_heads, norm_layer=NormLayer)
                for d in bite_scales
            ])

        # ---- MAGE + DMFE Compact: CVPR 2026 gated rectification + compact CrossTransformer ----
        elif self.fusion == "mage_dmfe_compact":
            from nn.fusions.mage import MAGE
            from nn.fusions.dmfe import TransformerFusionBlock

            if dmfe_opts is None:
                dmfe_opts = {}
            mage_reduction = dmfe_opts.get("mage_reduction", 1)
            mage_lambda_c = dmfe_opts.get("mage_lambda_c", 0.5)
            mage_lambda_s = dmfe_opts.get("mage_lambda_s", 0.5)
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 2)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            # MAGE: gated pre-rectification (P3/P4 native, P5 projected 1024→512)
            mage_scales = [256, 512, 512]
            self.mage_blocks = nn.ModuleList([
                MAGE(dim=d, reduction=mage_reduction,
                     lambda_c=mage_lambda_c, lambda_s=mage_lambda_s)
                for d in mage_scales
            ])

            # DMFE Compact: block_exp=2, P5 on projected 512
            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},   # P3
                {"d_model": 512,  "vert": 16, "horz": 16},   # P4
                {"d_model": 512,  "vert": 10, "horz": 10},   # P5: 1024→512 投影后融合
            ]
            self.fusion_blocks = nn.ModuleList([
                TransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            # P5 前后投影: 1024 → 512 → DMFE → 1024
            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- SCAF: Sparse Cross-modal Adaptive Fusion (本工作原创) ----
        elif self.fusion == "scaf":
            from nn.fusions.scaf_block import SCAFFusion

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 2)
            n_layer = dmfe_opts.get("n_layer", 1)
            keep_ratio = dmfe_opts.get("keep_ratio", 0.5)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)
            # 位置消融: 指定在哪几层放 SCAF (0=P3, 1=P4, 2=P5)
            # 默认 [0,1,2] 三处全加, 与历史实验完全一致
            scaf_levels = dmfe_opts.get("scaf_levels", [0, 1, 2])
            # 双路径消融: 空间路径 / 频域路径 可单独关闭
            use_spatial = dmfe_opts.get("use_spatial", True)
            use_freq = dmfe_opts.get("use_freq", True)

            # P3/P4 native dims; P5 1024→512 投影压缩
            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},
                {"d_model": 512,  "vert": 16, "horz": 16},
                {"d_model": 512,  "vert": 10, "horz": 10},
            ]

            blocks = []
            for s_idx, s in enumerate(fusion_scales):
                if s_idx in scaf_levels:
                    blocks.append(SCAFFusion(
                        d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                        h=h, block_exp=block_exp, n_layer=n_layer,
                        keep_ratio=keep_ratio,
                        attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                        use_spatial=use_spatial, use_freq=use_freq,
                    ))
                else:
                    blocks.append(nn.Identity())
            self.fusion_blocks = nn.ModuleList(blocks)

            # 只有 P5 需要投影时(即 scaf_levels 含 2)才构建投影
            if 2 in scaf_levels:
                self.p5_proj_down = nn.Conv2d(1024, 512, 1)
                self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- MAGE + SCAF: gated rectification + sparse dual-path fusion ----
        elif self.fusion == "mage_scaf":
            from nn.fusions.mage import MAGE
            from nn.fusions.scaf_block import SCAFFusion

            if dmfe_opts is None:
                dmfe_opts = {}
            mage_reduction = dmfe_opts.get("mage_reduction", 1)
            mage_lambda_c = dmfe_opts.get("mage_lambda_c", 0.5)
            mage_lambda_s = dmfe_opts.get("mage_lambda_s", 0.5)
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 2)
            n_layer = dmfe_opts.get("n_layer", 1)
            keep_ratio = dmfe_opts.get("keep_ratio", 0.5)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            # MAGE: gated pre-rectification (P3/P4 native, P5 projected 1024→512)
            mage_scales = [256, 512, 512]
            self.mage_blocks = nn.ModuleList([
                MAGE(dim=d, reduction=mage_reduction,
                     lambda_c=mage_lambda_c, lambda_s=mage_lambda_s)
                for d in mage_scales
            ])

            # SCAF: sparse dual-path fusion (P5 on projected 512)
            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},
                {"d_model": 512,  "vert": 16, "horz": 16},
                {"d_model": 512,  "vert": 10, "horz": 10},
            ]
            self.fusion_blocks = nn.ModuleList([
                SCAFFusion(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    keep_ratio=keep_ratio,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- DAGE: Dynamic Adaptive Gated Exchange + Add fusion ----
        elif self.fusion == "dage":
            from nn.fusions.dage import DAGE

            if dmfe_opts is None:
                dmfe_opts = {}
            dage_base_lambda = dmfe_opts.get("dage_base_lambda", 0.5)

            # DAGE: dynamic adaptive gated pre-rectification
            # P3(256ch), P4(512ch), P5 projected 1024→512
            dage_scales = [256, 512, 512]
            self.dage_blocks = nn.ModuleList([
                DAGE(dim=d, base_lambda=dage_base_lambda)
                for d in dage_scales
            ])

            # P5 projection: 1024 → 512 → DAGE → Add → 1024
            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- DAGE + SCAF: dynamic gated rectification + sparse dual-path fusion ----
        elif self.fusion == "dage_scaf":
            from nn.fusions.dage import DAGE
            from nn.fusions.scaf_block import SCAFFusion

            if dmfe_opts is None:
                dmfe_opts = {}
            dage_base_lambda = dmfe_opts.get("dage_base_lambda", 0.5)
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 2)
            n_layer = dmfe_opts.get("n_layer", 1)
            keep_ratio = dmfe_opts.get("keep_ratio", 0.5)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            # DAGE: dynamic gated pre-rectification
            dage_scales = [256, 512, 512]
            self.dage_blocks = nn.ModuleList([
                DAGE(dim=d, base_lambda=dage_base_lambda)
                for d in dage_scales
            ])

            # SCAF: sparse dual-path fusion (P5 on projected 512)
            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},
                {"d_model": 512,  "vert": 16, "horz": 16},
                {"d_model": 512,  "vert": 10, "horz": 10},
            ]
            self.fusion_blocks = nn.ModuleList([
                SCAFFusion(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    keep_ratio=keep_ratio,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- PS-MAGE: Proxy-Guided Spectral Gated Exchange + Add fusion ----
        elif self.fusion == "ps_mage":
            from nn.fusions.ps_mage import PSMAGE

            if dmfe_opts is None:
                dmfe_opts = {}
            ps_proxy_dim = dmfe_opts.get("ps_proxy_dim", 32)
            ps_reduction = dmfe_opts.get("ps_reduction", 4)
            ps_base_lambda = dmfe_opts.get("ps_base_lambda", 0.5)

            # PS-MAGE: proxy-guided spectral gated pre-rectification
            # P3(256ch), P4(512ch), P5 projected 1024→512
            ps_mage_scales = [256, 512, 512]
            self.ps_mage_blocks = nn.ModuleList([
                PSMAGE(dim=d, proxy_dim=ps_proxy_dim,
                       reduction=ps_reduction, base_lambda=ps_base_lambda)
                for d in ps_mage_scales
            ])

            # P5 projection: 1024 → 512 → PS-MAGE → Add → 1024
            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- PS-MAGE + SCAF: proxy-guided spectral gating + sparse dual-path fusion ----
        elif self.fusion == "ps_mage_scaf":
            from nn.fusions.ps_mage import PSMAGE
            from nn.fusions.scaf_block import SCAFFusion

            if dmfe_opts is None:
                dmfe_opts = {}
            ps_proxy_dim = dmfe_opts.get("ps_proxy_dim", 32)
            ps_reduction = dmfe_opts.get("ps_reduction", 4)
            ps_base_lambda = dmfe_opts.get("ps_base_lambda", 0.5)
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 2)
            n_layer = dmfe_opts.get("n_layer", 1)
            keep_ratio = dmfe_opts.get("keep_ratio", 0.5)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            # PS-MAGE: proxy-guided spectral gated pre-rectification
            ps_mage_scales = [256, 512, 512]
            self.ps_mage_blocks = nn.ModuleList([
                PSMAGE(dim=d, proxy_dim=ps_proxy_dim,
                       reduction=ps_reduction, base_lambda=ps_base_lambda)
                for d in ps_mage_scales
            ])

            # SCAF: sparse dual-path fusion (P5 on projected 512)
            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},
                {"d_model": 512,  "vert": 16, "horz": 16},
                {"d_model": 512,  "vert": 10, "horz": 10},
            ]
            self.fusion_blocks = nn.ModuleList([
                SCAFFusion(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    keep_ratio=keep_ratio,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

            self.p5_proj_down = nn.Conv2d(1024, 512, 1)
            self.p5_proj_up = nn.Conv2d(512, 1024, 1)

        # ---- MRCA fusion blocks (one per scale) ----
        elif self.fusion == "mrca":
            from nn.fusions.mrca import MRCATransformerFusionBlock

            if dmfe_opts is None:
                dmfe_opts = {}
            h = dmfe_opts.get("heads", 8)
            block_exp = dmfe_opts.get("block_exp", 4)
            n_layer = dmfe_opts.get("n_layer", 1)
            attn_pdrop = dmfe_opts.get("attn_pdrop", 0.1)
            resid_pdrop = dmfe_opts.get("resid_pdrop", 0.1)

            fusion_scales = [
                {"d_model": 256,  "vert": 20, "horz": 20},   # P3: stride 8
                {"d_model": 512,  "vert": 16, "horz": 16},   # P4: stride 16
                {"d_model": 1024, "vert": 10, "horz": 10},   # P5: stride 32
            ]

            self.fusion_blocks = nn.ModuleList([
                MRCATransformerFusionBlock(
                    d_model=s["d_model"], vert_anchors=s["vert"], horz_anchors=s["horz"],
                    h=h, block_exp=block_exp, n_layer=n_layer,
                    attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop,
                )
                for s in fusion_scales
            ])

        # ---- IC-Fusion fusion blocks (one per scale) ----
        elif self.fusion == "icf":
            from nn.fusions.ICFusion import ShuffleGate, LargeKernelGate, ShuffleFusion

            icf_scales = [
                {"in_channels": 256,  "cg": 8},    # P3: stride 8,  80×80
                {"in_channels": 512,  "cg": 16},   # P4: stride 16, 40×40
                {"in_channels": 1024, "cg": 32},   # P5: stride 32, 20×20
            ]

            self.fusion_blocks = nn.ModuleList()
            for s in icf_scales:
                in_ch = s["in_channels"]
                groups = int(in_ch / s["cg"])
                full_ch = in_ch * 2

                block = nn.ModuleDict({
                    "shuffle1": ShuffleGate(full_ch, full_ch, groups=groups),
                    "lka": LargeKernelGate(full_ch, kernel_size=5, dilation=2),
                    "shuffle2": ShuffleFusion(full_ch, full_ch, groups=groups),
                })
                # Zero-init all conv weights: makes ICFusion act as identity at start
                # (GELU(0) = 0 → gate = 0 → output ≈ residual, then learn naturally)
                for m in block.modules():
                    if isinstance(m, nn.Conv2d) and m.weight.requires_grad:
                        nn.init.constant_(m.weight, 0.0)
                self.fusion_blocks.append(block)
        # ---- CBAM fusion: channel + spatial attention rectification → Add ----
        elif self.fusion == "cbam":
            from nn.fusions.cbam import CBAMFusion

            if dmfe_opts is None:
                dmfe_opts = {}
            cbam_reduction = dmfe_opts.get("cbam_reduction", 16)
            cbam_spatial_kernel = dmfe_opts.get("cbam_spatial_kernel", 7)

            # CBAM: rectifies each modality independently, then Add
            # P3(256ch), P4(512ch), P5(1024ch)
            cbam_scales = [256, 512, 1024]
            self.cbam_blocks = nn.ModuleList([
                CBAMFusion(dim=d, reduction=cbam_reduction,
                           spatial_kernel=cbam_spatial_kernel)
                for d in cbam_scales
            ])

        else:
            self.modnorm_blocks = None
            self.fusion_blocks = None

    def forward(self, x, targets=None):
        # x is (rgb_tensor, ir_tensor) tuple [B, C, H, W]
        rgb_feat = self.backbone_rgb(x[0])
        ir_feat = self.backbone_ir(x[1])

        # ---- PPMS: 6层解码器, 不预先融合 ----
        if self.fusion == "ppms":
            all_feats, spatial_shapes = self.dual_encoder(rgb_feat, ir_feat)
            return self.decoder(all_feats, targets)

        # Feature fusion at multiple levels (mid-level fusion)
        if self.fusion == "add":
            fused_feat = [(r + i) / 2.0 for r, i in zip(rgb_feat, ir_feat)]
        elif self.fusion == "concat":
            fused_feat = [torch.cat([r, i], dim=1) for r, i in zip(rgb_feat, ir_feat)]
        elif self.fusion == "modnorm":
            # ModalityNorm: align cross-modal statistics, then simple add
            fused_feat = []
            for idx, (r, ir) in enumerate(zip(rgb_feat, ir_feat)):
                mn = self.modnorm_blocks[idx]
                r_aligned = mn["ir2rgb"](ir, r)   # IR stats → normalize RGB
                ir_aligned = mn["rgb2ir"](r, ir)   # RGB stats → normalize IR
                fused_feat.append((r_aligned + ir_aligned) / 2.0)
        elif self.fusion == "modnorm_dmfe":
            # ModalityNorm alignment → DMFE cross-attention fusion
            fused_feat = []
            for idx, (r, ir) in enumerate(zip(rgb_feat, ir_feat)):
                mn = self.modnorm_blocks[idx]
                r_aligned = mn["ir2rgb"](ir, r)
                ir_aligned = mn["rgb2ir"](r, ir)
                fused_feat.append(
                    self.fusion_blocks[idx]([r_aligned, ir_aligned])
                )
        elif self.fusion == "cmfe_dmfe":
            # CMFE: P3 尺度跨模态频域双向增强 (DMFE 之前)
            rgb_enh, ir_enh = self.cmfe(rgb_feat[0], ir_feat[0])
            # DMFE 融合: P3 用增强特征, P4/P5 用原始特征
            fused_feat = [
                self.fusion_blocks[0]([rgb_enh, ir_enh]),
                self.fusion_blocks[1]([rgb_feat[1], ir_feat[1]]),
                self.fusion_blocks[2]([rgb_feat[2], ir_feat[2]]),
            ]
        elif self.fusion == "dmfe_msff":
            # DMFE fusion at all scales, then MSFF-FE enhancement on P3+P4
            fused_feat = [
                self.fusion_blocks[idx]([r, ir])
                for idx, (r, ir) in enumerate(zip(rgb_feat, ir_feat))
            ]
            # MSFF-FE: 频域增强 P3 和 P4 (对应 UAV-DETR 的 S2+S3)
            fused_feat[0] = self.msff_fe_p3(fused_feat[0])
            fused_feat[1] = self.msff_fe_p4(fused_feat[1])
        elif self.fusion == "dmfe_msff_p2":
            # P2: 各模态 MSFF 增强后 concat (不经过 DMFE)
            p2_rgb = self.msff_p2_rgb(rgb_feat[0])
            p2_ir = self.msff_p2_ir(ir_feat[0])
            p2_feat = torch.cat([p2_rgb, p2_ir], dim=1)
            # P3/P4/P5: DMFE fusion
            fused_feat = [
                self.fusion_blocks[idx]([r, ir])
                for idx, (r, ir) in enumerate(zip(rgb_feat[1:], ir_feat[1:]))
            ]
            # P3 MSFF (P4/P5 no MSFF)
            fused_feat[0] = self.msff_fe_p3(fused_feat[0])
            # P2 + [P3, P4, P5] -> 4-level encoder
            fused_feat = [p2_feat] + fused_feat
        elif self.fusion == "dmfe":
            fused_feat = [
                self.fusion_blocks[idx]([r, ir])
                for idx, (r, ir) in enumerate(zip(rgb_feat, ir_feat))
            ]
        elif self.fusion == "dmfe_compact":
            # P5: 1024→512 投影压缩后 DMFE, 再投回 1024
            r5 = self.p5_proj_down(rgb_feat[2])
            i5 = self.p5_proj_down(ir_feat[2])
            fused_feat = [
                self.fusion_blocks[0]([rgb_feat[0], ir_feat[0]]),
                self.fusion_blocks[1]([rgb_feat[1], ir_feat[1]]),
                self.fusion_blocks[2]([r5, i5]),
            ]
            fused_feat[2] = self.p5_proj_up(fused_feat[2])
        elif self.fusion == "dmfe_sfem_irafab":
            # P3: SFEM + IR-AFAB 预增强 → 全尺度 DMFE
            rgb_feat[0] = self.sfem_p3(rgb_feat[0])
            ir_feat[0]  = self.ir_afab_p3(ir_feat[0])
            fused_feat = [
                self.fusion_blocks[idx]([r, ir])
                for idx, (r, ir) in enumerate(zip(rgb_feat, ir_feat))
            ]
        elif self.fusion == "mage_bite":
            # MAGE+BiTE 全程 fp32: BiTE 的 CrossPath 内 softmax + K^T@V 累加
            # 在 AMP fp16 下溢出 (6400 token × scale → >65504)
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.mage_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                f3 = self.bite_blocks[0](r3, i3)
                r4, i4 = self.mage_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                f4 = self.bite_blocks[1](r4, i4)
                r5 = self.p5_proj_down(rgb_feat[2].float())
                i5 = self.p5_proj_down(ir_feat[2].float())
                r5, i5 = self.mage_blocks[2](r5, i5)
                f5 = self.bite_blocks[2](r5, i5)
                f5 = self.p5_proj_up(f5)
                fused_feat = [f3, f4, f5]
        elif self.fusion == "bite":
            # BiTE 全程 fp32: linearised attention 的 K^T@V 累加在 fp16 下溢出
            with torch.cuda.amp.autocast(enabled=False):
                f3 = self.bite_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                f4 = self.bite_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                f5 = self.bite_blocks[2](rgb_feat[2].float(), ir_feat[2].float())
            fused_feat = [f3, f4, f5]
        elif self.fusion == "mage_dmfe_compact":
            # MAGE gated rectification (fp32, protects softmax/sigmoid gates)
            feat_dtype = rgb_feat[0].dtype
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.mage_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                r4, i4 = self.mage_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                r5 = self.p5_proj_down(rgb_feat[2].float())
                i5 = self.p5_proj_down(ir_feat[2].float())
                r5, i5 = self.mage_blocks[2](r5, i5)
                # convert back to original dtype for DMFE (cross_attn already has fp32 guard)
                r3, i3 = r3.to(feat_dtype), i3.to(feat_dtype)
                r4, i4 = r4.to(feat_dtype), i4.to(feat_dtype)
                r5, i5 = r5.to(feat_dtype), i5.to(feat_dtype)
            # DMFE Compact: CrossTransformer on rectified features
            fused_feat = [
                self.fusion_blocks[0]([r3, i3]),
                self.fusion_blocks[1]([r4, i4]),
                self.fusion_blocks[2]([r5, i5]),
            ]
            fused_feat[2] = self.p5_proj_up(fused_feat[2])
        elif self.fusion == "scaf":
            # SCAF: 稀疏双路径融合 (P5 投影到 512)
            # 位置消融: 未选中的层退化为 baseline add, 与融合位置无关
            fused_feat = []
            for lv in range(3):
                block = self.fusion_blocks[lv]
                if isinstance(block, nn.Identity):
                    # 退化路径: 与 baseline "add" 完全一致 (r + i) / 2
                    fused_feat.append((rgb_feat[lv] + ir_feat[lv]) / 2.0)
                else:
                    r, i = rgb_feat[lv], ir_feat[lv]
                    if lv == 2:
                        r = self.p5_proj_down(r)
                        i = self.p5_proj_down(i)
                    out = block([r, i])
                    if lv == 2:
                        out = self.p5_proj_up(out)
                    fused_feat.append(out)
        elif self.fusion == "mage_scaf":
            # MAGE gated rectification (fp32, protects softmax/sigmoid gates)
            feat_dtype = rgb_feat[0].dtype
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.mage_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                r4, i4 = self.mage_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                r5 = self.p5_proj_down(rgb_feat[2].float())
                i5 = self.p5_proj_down(ir_feat[2].float())
                r5, i5 = self.mage_blocks[2](r5, i5)
                # Convert back to original dtype for SCAF
                r3, i3 = r3.to(feat_dtype), i3.to(feat_dtype)
                r4, i4 = r4.to(feat_dtype), i4.to(feat_dtype)
                r5, i5 = r5.to(feat_dtype), i5.to(feat_dtype)
            # SCAF: sparse dual-path fusion on rectified features
            fused_feat = [
                self.fusion_blocks[0]([r3, i3]),
                self.fusion_blocks[1]([r4, i4]),
                self.fusion_blocks[2]([r5, i5]),
            ]
            fused_feat[2] = self.p5_proj_up(fused_feat[2])
        elif self.fusion == "dage":
            # DAGE rectification → Add fusion (fp32 guard for torch.var safety)
            feat_dtype = rgb_feat[0].dtype
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.dage_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                r4, i4 = self.dage_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                r5 = self.p5_proj_down(rgb_feat[2].float())
                i5 = self.p5_proj_down(ir_feat[2].float())
                r5, i5 = self.dage_blocks[2](r5, i5)
                r3, i3 = r3.to(feat_dtype), i3.to(feat_dtype)
                r4, i4 = r4.to(feat_dtype), i4.to(feat_dtype)
                r5, i5 = r5.to(feat_dtype), i5.to(feat_dtype)
            fused_feat = [
                (r3 + i3) / 2.0,
                (r4 + i4) / 2.0,
                (r5 + i5) / 2.0,
            ]
            fused_feat[2] = self.p5_proj_up(fused_feat[2])
        elif self.fusion == "dage_scaf":
            # DAGE gated rectification → SCAF sparse dual-path fusion
            feat_dtype = rgb_feat[0].dtype
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.dage_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                r4, i4 = self.dage_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                r5 = self.p5_proj_down(rgb_feat[2].float())
                i5 = self.p5_proj_down(ir_feat[2].float())
                r5, i5 = self.dage_blocks[2](r5, i5)
                r3, i3 = r3.to(feat_dtype), i3.to(feat_dtype)
                r4, i4 = r4.to(feat_dtype), i4.to(feat_dtype)
                r5, i5 = r5.to(feat_dtype), i5.to(feat_dtype)
            fused_feat = [
                self.fusion_blocks[0]([r3, i3]),
                self.fusion_blocks[1]([r4, i4]),
                self.fusion_blocks[2]([r5, i5]),
            ]
            fused_feat[2] = self.p5_proj_up(fused_feat[2])
        elif self.fusion == "ps_mage":
            # PS-MAGE rectification → Add fusion (fp32 guard for torch.var in spectral)
            feat_dtype = rgb_feat[0].dtype
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.ps_mage_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                r4, i4 = self.ps_mage_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                r5 = self.p5_proj_down(rgb_feat[2].float())
                i5 = self.p5_proj_down(ir_feat[2].float())
                r5, i5 = self.ps_mage_blocks[2](r5, i5)
                r3, i3 = r3.to(feat_dtype), i3.to(feat_dtype)
                r4, i4 = r4.to(feat_dtype), i4.to(feat_dtype)
                r5, i5 = r5.to(feat_dtype), i5.to(feat_dtype)
            fused_feat = [
                (r3 + i3) / 2.0,
                (r4 + i4) / 2.0,
                (r5 + i5) / 2.0,
            ]
            fused_feat[2] = self.p5_proj_up(fused_feat[2])
        elif self.fusion == "ps_mage_scaf":
            # PS-MAGE gated rectification → SCAF sparse dual-path fusion
            feat_dtype = rgb_feat[0].dtype
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.ps_mage_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                r4, i4 = self.ps_mage_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                r5 = self.p5_proj_down(rgb_feat[2].float())
                i5 = self.p5_proj_down(ir_feat[2].float())
                r5, i5 = self.ps_mage_blocks[2](r5, i5)
                r3, i3 = r3.to(feat_dtype), i3.to(feat_dtype)
                r4, i4 = r4.to(feat_dtype), i4.to(feat_dtype)
                r5, i5 = r5.to(feat_dtype), i5.to(feat_dtype)
            fused_feat = [
                self.fusion_blocks[0]([r3, i3]),
                self.fusion_blocks[1]([r4, i4]),
                self.fusion_blocks[2]([r5, i5]),
            ]
            fused_feat[2] = self.p5_proj_up(fused_feat[2])
        elif self.fusion == "mrca":
            fused_feat = [
                self.fusion_blocks[idx]([r, ir])
                for idx, (r, ir) in enumerate(zip(rgb_feat, ir_feat))
            ]
        elif self.fusion == "icf":
            fused_feat = []
            for idx, (r, ir) in enumerate(zip(rgb_feat, ir_feat)):
                block = self.fusion_blocks[idx]
                in_ch = r.shape[1]
                feat = torch.cat([r, ir], dim=1)
                attn = block["shuffle1"](feat) + feat
                attn = block["lka"](attn) + attn
                feat = block["shuffle2"](attn) + attn
                out_rgb, out_ir = torch.split(feat, [in_ch, in_ch], dim=1)
                fused_feat.append((out_rgb + out_ir) / 2.0)
        elif self.fusion == "cbam":
            # CBAM channel+spatial attention rectification → Add fusion
            with torch.cuda.amp.autocast(enabled=False):
                r3, i3 = self.cbam_blocks[0](rgb_feat[0].float(), ir_feat[0].float())
                r4, i4 = self.cbam_blocks[1](rgb_feat[1].float(), ir_feat[1].float())
                r5, i5 = self.cbam_blocks[2](rgb_feat[2].float(), ir_feat[2].float())
                r3, i3 = r3.to(rgb_feat[0].dtype), i3.to(i3.dtype)
                r4, i4 = r4.to(rgb_feat[0].dtype), i4.to(i4.dtype)
                r5, i5 = r5.to(rgb_feat[0].dtype), i5.to(i5.dtype)
            fused_feat = [
                (r3 + i3) / 2.0,
                (r4 + i4) / 2.0,
                (r5 + i5) / 2.0,
            ]
        else:
            fused_feat = [(r + i) / 2.0 for r, i in zip(rgb_feat, ir_feat)]

        x = self.encoder(fused_feat)
        x = self.decoder(x, targets)
        return x

    def deploy(self):
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self
