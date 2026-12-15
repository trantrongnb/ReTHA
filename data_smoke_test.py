#!/usr/bin/env python3
"""One real-data train/val/test episode per shot; NOT a full benchmark run."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
sys.dont_write_bytecode = True
import torch
from tamt_retha.config import read_config
from tamt_retha.data.tamt_data import read_splits
from tamt_retha.runner import train, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/hmdb51.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    cfg = read_config(args.config)
    cfg.update(epochs=1,train_episodes=1,val_episodes=1,test_episodes=1,test_repeats=1)
    report = {'smoke_only':True,'data_format':cfg['data_format'],
              'dataset':cfg['dataset'],'device':args.device,'torch':str(torch.__version__),
              'python':sys.executable,'splits':{k:v.summary() for k,v in read_splits(cfg).items()},
              'results':[]}
    # Checkpoint I/O and evaluation are exercised, without retaining ~500MB of
    # smoke-only weights or mixing them with full training output directories.
    with tempfile.TemporaryDirectory(prefix='tamt_retha_real_smoke_') as tmp:
        for shot in (1,5):
            cfg['shot'] = shot
            run = Path(tmp)/f'{shot}shot'
            history = train(cfg,run,args.device)
            evaluation = evaluate(cfg,run/'best_model.pt',run/'novel',args.device)
            report['results'].append({'shot':shot,'config':dict(cfg),'history':history,
                                      'evaluation':evaluation})
    report['temporary_checkpoints_removed'] = True
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))
    print(f'Real-data smoke tests passed: {out}',flush=True)


if __name__ == '__main__':
    main()
