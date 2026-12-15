#!/usr/bin/env python3
import argparse
import json
import sys
sys.dont_write_bytecode = True
from tamt_retha.config import read_config
from tamt_retha.data.tamt_data import read_splits
from tamt_retha.runner import train


def main():
    p = argparse.ArgumentParser(description="TAMT target-base episodic adaptation with ReTHA")
    p.add_argument("--config", required=True)
    p.add_argument("--shot", type=int, choices=(1, 5))
    p.add_argument("--mode", choices=("full", "lora_only", "retha_only", "tamt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", choices=("none", "bf16", "fp16"))
    p.add_argument("--workers", type=int)
    p.add_argument("--out")
    p.add_argument("--resume")
    p.add_argument("--validate-data", action="store_true")
    args = p.parse_args()
    cfg = read_config(args.config, shot=args.shot, mode=args.mode, amp=args.amp, workers=args.workers)
    if args.validate_data:
        splits = read_splits(cfg)
        print(json.dumps({k: v.summary() for k, v in splits.items()}, indent=2))
        for split in splits.values():
            split.validate(cfg["ways"], cfg["shot"], cfg["query"])
        return
    if not args.out:
        p.error("--out is required for training")
    train(cfg, args.out, args.device, args.resume)


if __name__ == "__main__":
    main()
