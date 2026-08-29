"""
D-FINE Dual-Stream Validation (RGB + IR)
Evaluate DMFE-fusion dual-stream model on DroneVehicle.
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

DEFAULT_CONFIG = os.path.join(PROJECT_DIR, "configs/dfine/dfine_s_dronevehicle_dual_mage_bite.yml")
DEFAULT_CHECKPOINT = os.path.join(PROJECT_DIR, "output/dfine_s_dronevehicle_dual_mage_bite/best_stg1.pth")

CLASS_NAMES = ['car', 'truck', 'bus', 'van', 'freight_car']


def parse_args():
    parser = argparse.ArgumentParser(description="D-FINE Dual-Stream Validation")
    parser.add_argument("-c", "--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("-r", "--resume", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("-d", "--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_dual_checkpoint(model, path, use_ema=True):
    """Load checkpoint into dual-stream model, handling EMA and key mapping."""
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

    # Remove module. prefix (DDP)
    new_state = {}
    for k, v in checkpoint_state.items():
        new_state[k.replace("module.", "")] = v

    # Load with shape matching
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
        print(f"  Missed: {len(missed)} keys")
        for m in missed[:10]:
            print(f"    - {m}")
    return model


def switch_to_test_split(cfg_yaml):
    """Switch val paths from val/ to test/ in DroneVehicle directory layout."""
    for key in ("img_folder", "ir_folder", "ann_folder"):
        if key in cfg_yaml["val_dataloader"]["dataset"]:
            path = cfg_yaml["val_dataloader"]["dataset"][key]
            # DroneVehicle: val/valimg → test/testimg, val/valimgr → test/testimgr, val/vallabel → test/testlabel
            path = path.replace("val/val", "test/test")
            cfg_yaml["val_dataloader"]["dataset"][key] = path


def print_per_class_ap(coco_evaluator):
    """Print per-class AP50:95, AP50, AP75."""
    if coco_evaluator is None or "bbox" not in coco_evaluator.coco_eval:
        print("No COCO evaluation results available.")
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

    ap_all = []
    for cls_id in range(num_classes):
        per_cls = precision[:, :, cls_id, 0, -1]
        valid = per_cls[per_cls > -1]
        ap = valid.mean().item() * 100 if len(valid) > 0 else -1.0

        per_cls_50 = precision[0, :, cls_id, 0, -1]
        valid_50 = per_cls_50[per_cls_50 > -1]
        ap50 = valid_50.mean().item() * 100 if len(valid_50) > 0 else -1.0

        per_cls_75 = precision[5, :, cls_id, 0, -1]
        valid_75 = per_cls_75[per_cls_75 > -1]
        ap75 = valid_75.mean().item() * 100 if len(valid_75) > 0 else -1.0

        name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls_{cls_id}"
        print(f"{name:<16} {ap:>10.2f} {ap50:>10.2f} {ap75:>10.2f}")
        if ap > 0:
            ap_all.append(ap)

    print("-" * 70)
    if ap_all:
        print(f"{'mAP':<16} {sum(ap_all)/len(ap_all):>10.2f}")
    print()


def main(args):
    dist_utils.setup_distributed(0, "builtin", seed=args.seed)

    cfg = YAMLConfig(args.config, resume=args.resume)
    cfg.yaml_cfg["eval_spatial_size"] = None

    # Switch to test split if requested
    if args.split == "test":
        switch_to_test_split(cfg.yaml_cfg)
        print(f"Switched to test split")

    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Build dual-stream model
    model = cfg.model.to(device)

    # Load weights
    load_dual_checkpoint(model, args.resume, use_ema=not args.no_ema)

    # DataLoader (dual-stream dataset, samples are [rgb_batch, ir_batch])
    val_dataloader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)

    # Evaluator
    base_ds = get_coco_api_from_dataset(val_dataloader.dataset)
    evaluator = CocoEvaluator(base_ds, iou_types=["bbox"])

    criterion = cfg.criterion.to(device) if hasattr(cfg.criterion, "to") else cfg.criterion
    postprocessor = cfg.postprocessor.to(device) if hasattr(cfg.postprocessor, "to") else cfg.postprocessor

    print(f"\nEvaluating on {args.split} set ...")
    print(f"  Total samples: {len(val_dataloader.dataset)}")
    print()

    # Evaluate
    test_stats, coco_evaluator = evaluate(
        model, criterion, postprocessor, val_dataloader,
        evaluator, device, epoch=-1, use_wandb=False,
    )

    # Print results
    print("\n" + "=" * 60)
    print(f"Dual-Stream Evaluation on {args.split} set")
    print("=" * 60)
    for k, v in test_stats.items():
        if hasattr(v, '__iter__') and not isinstance(v, str):
            labels = ["AP50:95", "AP50", "AP75", "APsmall", "APmedium", "APlarge"]
            for lbl, val in zip(labels, v):
                print(f"  {lbl}: {val:.4f} ({val*100:.2f}%)")
        else:
            print(f"  {k}: {v}")

    print_per_class_ap(coco_evaluator)


if __name__ == "__main__":
    args = parse_args()
    main(args)
