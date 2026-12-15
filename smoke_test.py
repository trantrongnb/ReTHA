#!/usr/bin/env python3
"""Full-size source-checkpoint smoke test on random tensors, NOT a benchmark."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.dont_write_bytecode = True
import torch
from tamt_retha.models.videomae import EncoderConfig
from tamt_retha.methods.episodic_retha import EpisodicReTHA
from tamt_retha.checkpoint_io import load_source
from tamt_retha.upstream import WORKSPACE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--query', type=int, default=1)
    parser.add_argument('--out')
    args = parser.parse_args()
    if args.query < 1:
        parser.error('--query must be positive')
    device = torch.device(args.device)
    torch.set_num_threads(2)
    results = []
    for shot in (1,5):
        torch.manual_seed(1)
        model = EpisodicReTHA(EncoderConfig(grad_checkpointing=True))
        source = load_source(model.encoder, WORKSPACE / 'TAMT/checkpoints/pretrained/112112vit-s-140epoch.pt')
        frozen = {n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        model.to(device).train()
        optimizer = torch.optim.Adam(model.trainable_parameters(),lr=1e-3,weight_decay=5e-4)
        episode = torch.randn(5,shot+args.query,3,16,112,112,device=device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.monotonic()
        loss, logits, _ = model.episode_loss(episode,shot,4)
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
            else:
                assert p.grad is None, name
        assert model.retha.alpha.grad.abs().sum() > 0
        assert model.retha.beta.grad.abs().sum() > 0
        alpha_grad = model.retha.alpha.grad.abs().sum().item()
        beta_grad = model.retha.beta.grad.abs().sum().item()
        optimizer.step()
        for name,p in model.named_parameters():
            if name in frozen:
                assert torch.equal(p.detach().cpu(),frozen[name]), name
        model.eval()
        with torch.no_grad():
            prediction = model(episode,shot,4)
        assert prediction.shape == (5*args.query,5) and torch.isfinite(prediction).all()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        result = dict(shot=shot,query=args.query,train_loss=loss.item(),
                      trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      alpha_gradient_l1=alpha_grad,beta_gradient_l1=beta_grad,
                      seconds=time.monotonic()-start,
                      peak_cuda_mb=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                      source_sha256=source['sha256'])
        results.append(result)
        print(json.dumps(result),flush=True)
        del loss, logits, prediction, model, optimizer, episode, frozen
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if args.out:
        path = Path(args.out)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({'synthetic_only':True,'device':str(device),'results':results},indent=2))


if __name__ == '__main__':
    main()
