
"""
D-FINE Single-Modal Validation (VEDAI / DroneVehicle)
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import argparse
import torch

from src.core import YAMLConfig
from src.misc import dist_utils
from src.data import CocoEvaluator, get_coco_api_from_dataset
from src.solver.det_engine import evaluate

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ====== 默认配置：DroneVehicle IR ======
DEFAULT_CONFIG = os.path.join(PROJECT_DIR, "configs/dfine/dfine_s_dronevehicle_ir.yml")
DEFAULT_CHECKPOINT = os.path.join(PROJECT_DIR, "output/dfine_s_dronevehicle_ir/best_stg1.pth")

# ====== 可切换用 ======
# DroneVehicle RGB: configs\dfine\dfine_s_dronevehicle_rgb.yml
# VEDAI RGB: configs\dfine\dfine_s_vedai_rgb.yml
# VEDAI IR:  configs\dfine\dfine_s_vedai_ir.yml

# 类别名映射（根据 num_classes 自动选择）
CLASS_NAMES = {
    5: ['car', 'truck', 'bus', 'van', 'freight_car'],       # DroneVehicle
    8: ['car', 'truck', 'pickup', 'tractor', 'camping_car', 'van', 'boat', 'others'],  # VEDAI
}


def parse_args():
    parser = argparse.ArgumentParser(description="D-FINE Validation (VEDAI / DroneVehicle)")

    parser.add_argument("-c", "--config", type=str, default=DEFAULT_CONFIG,
                        help="配置文件路径")
    parser.add_argument("-r", "--resume", type=str, default=DEFAULT_CHECKPOINT,
                        help="模型权重路径")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"],
                        help="评估数据集: val 或 test")
    parser.add_argument("--no-ema", action="store_true",
                        help="不使用 EMA 权重")
    parser.add_argument("-d", "--device", type=str, default=None,
                        help="设备")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    return parser.parse_args()


def load_checkpoint(model, path, use_ema=True):
    print(f"Loading checkpoint from: {path}")
    state = torch.load(path, map_location="cpu")

    if use_ema and "ema" in state:
        print("  -> Using EMA weights")
        checkpoint_state = state["ema"]["module"] if "module" in state["ema"] else state["ema"]
    elif "model" in state:
        print("  -> Using model weights")
        checkpoint_state = state["model"]
    else:
        checkpoint_state = state

    # 移除 module. 前缀 (DDP)
    new_state = {}
    for k, v in checkpoint_state.items():
        new_state[k.replace("module.", "")] = v

    model_state = model.state_dict()
    matched = 0
    missed = []
    for k in model_state:
        if k in new_state and model_state[k].shape == new_state[k].shape:
            model_state[k].copy_(new_state[k])
            matched += 1
        else:
            missed.append(k)

    print(f"  Matched: {matched}/{len(model_state)} params")
    if missed:
        print(f"  Missed keys: {len(missed)} (first 5: {missed[:5]})")


def print_per_class_ap(coco_evaluator):
    """打印每个类别的 AP"""
    if coco_evaluator is None:
        return
    if "bbox" not in coco_evaluator.coco_eval:
        return

    eval_result = coco_evaluator.coco_eval["bbox"].eval
    if eval_result is None or "precision" not in eval_result:
        return

    precision = eval_result["precision"]  # (T, R, K, A, M)
    num_classes = precision.shape[2]

    print("\n" + "-" * 70)
    print("Per-class Average Precision:")
    print("-" * 70)
    print(f"{'Class':<16} {'AP@50:95':>10} {'AP@50':>10} {'AP@75':>10}")
    print("-" * 70)

    for cls_id in range(num_classes):
        # AP@0.50:0.95: all IoUs, all areas, maxDets=100
        per_cls = precision[:, :, cls_id, 0, -1]
        valid = per_cls[per_cls > -1]
        ap = valid.mean().item() * 100 if len(valid) > 0 else -1.0

        # AP@0.5: IoU idx=0
        per_cls_50 = precision[0, :, cls_id, 0, -1]
        valid_50 = per_cls_50[per_cls_50 > -1]
        ap50 = valid_50.mean().item() * 100 if len(valid_50) > 0 else -1.0

        # AP@0.75: IoU idx=5
        per_cls_75 = precision[5, :, cls_id, 0, -1]
        valid_75 = per_cls_75[per_cls_75 > -1]
        ap75 = valid_75.mean().item() * 100 if len(valid_75) > 0 else -1.0

        name = CLASS_NAMES.get(num_classes, [f"cls_{i}" for i in range(num_classes)])[cls_id]
        print(f"{name:<16} {ap:>10.2f} {ap50:>10.2f} {ap75:>10.2f}")

    print("-" * 70)


def main(args):
    dist_utils.setup_distributed(0, "builtin", seed=args.seed)

    cfg = YAMLConfig(args.config, resume=args.resume)
    cfg.yaml_cfg["eval_spatial_size"] = None

    # 切换 test 集（适配 VEDAI 和 DroneVehicle 的不同目录结构）
    if args.split == "test":
        for key in ("img_folder", "ann_folder"):
            path = cfg.yaml_cfg["val_dataloader"]["dataset"][key]
            # DroneVehicle: val/valimg → test/testimg, val/vallabel → test/testlabel
            # VEDAI:        val/images → test/images,  val/labels → test/labels
            path = path.replace("val/val", "test/test")  # DroneVehicle
            path = path.replace("/val/", "/test/")       # VEDAI 兼容
            cfg.yaml_cfg["val_dataloader"]["dataset"][key] = path

    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 模型
    model = cfg.model.to(device)

    # 加载权重
    load_checkpoint(model, args.resume, use_ema=not args.no_ema)

    # DataLoader
    val_dataloader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)

    # Evaluator
    base_ds = get_coco_api_from_dataset(val_dataloader.dataset)
    evaluator = CocoEvaluator(base_ds, iou_types=["bbox"])

    criterion = cfg.criterion.to(device) if hasattr(cfg.criterion, "to") else cfg.criterion
    postprocessor = cfg.postprocessor.to(device) if hasattr(cfg.postprocessor, "to") else cfg.postprocessor

    # 评估
    test_stats, coco_evaluator = evaluate(
        model, criterion, postprocessor, val_dataloader,
        evaluator, device, epoch=-1, use_wandb=False,
    )

    # 打印结果
    print("\n" + "=" * 60)
    print(f"Evaluation on {args.split} set completed.")
    print("=" * 60)
    for k, v in test_stats.items():
        print(f"{k}: {v}")

    print_per_class_ap(coco_evaluator)


if __name__ == "__main__":
    args = parse_args()
    main(args)
