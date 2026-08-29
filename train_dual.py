"""
Dual-Stream D-Fine Training Entry (RGB + IR)
Thin wrapper over train.py, just adds --ir-ckpt for IR backbone init.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import argparse
import torch
from src.core import YAMLConfig, yaml_utils
from src.misc import dist_utils
from src.solver import TASKS


def main(args):
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    # 若未显式指定 output-dir，则根据配置文件名自动输出到 autodl 数据盘
    if not args.output_dir:
        cfg_stem = os.path.splitext(os.path.basename(args.config))[0]
        args.output_dir = f"/root/autodl-tmp/output/{cfg_stem}"
        print(f"[train_dual] output_dir auto-set to: {args.output_dir}")

    # resume 时不需要 tuning
    if args.resume:
        args.tuning = None

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({
        k: v for k, v in args.__dict__.items()
        if k not in ["update", "ir_ckpt"] and v is not None
    })

    cfg = YAMLConfig(args.config, **update_dict)

    if args.resume or args.tuning:
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    # Pass IR checkpoint path to solver via config attribute
    cfg.ir_ckpt = args.ir_ckpt

    if safe_get_rank() == 0:
        print("cfg: ")
        from pprint import pprint
        pprint(cfg.__dict__)

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)

    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()


def safe_get_rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, default="configs/dfine/dfine_s_dronevehicle_dual_bite.yml")
    parser.add_argument("-r", "--resume", type=str, help="resume from checkpoint")
    parser.add_argument("-t", "--tuning", type=str, default="dfine_s_obj2coco.pth")
    parser.add_argument("--ir-ckpt", type=str, default="best_stg1_ir.pth", help="IR backbone checkpoint")
    parser.add_argument("-d", "--device", type=str, help="device")
    parser.add_argument("--seed", type=int, help="exp reproducibility")
    parser.add_argument("--use-amp", action="store_true", default=True)
    parser.add_argument("--output-dir", type=str, help="output directoy")
    parser.add_argument("--summary-dir", type=str, help="tensorboard summry")
    parser.add_argument("--test-only", action="store_true", default=False)
    parser.add_argument("-u", "--update", nargs="+", help="update yaml config")
    parser.add_argument("--print-freq", type=int, default=100)
    parser.add_argument("--print-rank", type=int, default=0)
    parser.add_argument("--print-method", type=str, default="builtin", choices=["builtin", "file"])
    args = parser.parse_args()
    main(args)
