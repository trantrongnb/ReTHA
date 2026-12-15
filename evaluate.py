#!/usr/bin/env python3
import argparse
import sys
sys.dont_write_bytecode = True
from tamt_retha.config import read_config
from tamt_retha.runner import evaluate


def main():
    p = argparse.ArgumentParser(description="Novel-class prototype evaluation; no gradient updates")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--shot", type=int, choices=(1, 5))
    p.add_argument("--mode", choices=("full", "lora_only", "retha_only", "frozen", "tamt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", choices=("none", "bf16", "fp16"))
    p.add_argument("--workers", type=int)
    p.add_argument("--test-episodes", type=int)
    p.add_argument("--test-repeats", type=int)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = read_config(args.config, shot=args.shot, mode=args.mode, amp=args.amp,
                      workers=args.workers, test_episodes=args.test_episodes,
                      test_repeats=args.test_repeats)
    evaluate(cfg, args.checkpoint, args.out, args.device)


if __name__ == "__main__":
    main()
