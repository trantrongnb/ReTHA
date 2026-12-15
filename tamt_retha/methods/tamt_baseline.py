"""Original HTTN modules on the same episodes as the integration.

The active temporal_cov/add forward is transcribed from MetaTemplate to avoid
its unconditional .cuda(). Source TAA/GTMT modules and trainability stay
unchanged; source checkpoint loading is made path-independent.
"""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from ..upstream import WORKSPACE, source_module, tamt_methods
from ..checkpoint_io import safe_load, file_sha256
from .episodic_retha import tamt_metric


class TAMTBaseline(nn.Module):
    def __init__(self, ways=5, shot=5, query=12):
        super().__init__()
        architecture = source_module("_tamt_original_videomae",
                                     WORKSPACE / "TAMT/network/VideoMAE.py")
        methods = tamt_methods()
        params = SimpleNamespace(n_query=query, method="meta_deepbdc",
                                 n_shot=shot, reduce_dim=256)
        self.net = methods.MetaDeepBDC(params, architecture.vit_small_patch16_112, ways, shot)
        self.covariance = __import__(
            "_tamt_original_methods.tools.MPNCOV", fromlist=["CovpoolLayer"])

    def load_source(self, path):
        source = safe_load(path)["module"]
        own = self.net.feature.state_dict()
        unexpected = set(source) - set(own) - {"head.weight", "head.bias"}
        picked = {k: v for k, v in source.items() if k in own}
        missing = set(own) - set(picked)
        allowed = lambda k: (".tam." in k or ".norm3." in k or "temporal_conv." in k
                             or k.startswith("fc_norm2."))
        if unexpected or any(not allowed(k) for k in missing):
            raise ValueError(f"Baseline source mismatch: {unexpected}, missing={missing}")
        for k, v in picked.items():
            if v.shape != own[k].shape:
                raise ValueError(f"Baseline source shape mismatch: {k}")
        self.net.feature.load_state_dict(picked, strict=False)
        return {"path": str(Path(path).resolve()), "sha256": file_sha256(path),
                "encoder_tensors": len(picked), "mode": "original-TAMT-HTTN"}

    def forward(self, episode, shot, query_chunk=4):
        ways, per_class = episode.shape[:2]
        m = self.net
        x, y = m.feature(episode.flatten(0, 1))
        b, n, c = y.shape
        y = y.permute(0, 2, 1).reshape(b, c, n // 7, 7)
        y = m.relu_op(m.layer_reduce_bn1(m.layer_reduce1(y)))
        y = m.relu_op(m.layer_reduce_bn2(m.layer_reduce2(y)))
        b, c, n, h = y.shape
        y = y.reshape(b, c * 8, n // 8, h).view(b, c, 8 // m.num_heads, m.num_heads, n // 8, h)
        y = y.permute(0, 3, 1, 2, 4, 5).reshape(b * m.num_heads, c * (8 // m.num_heads), n // 8, h)
        y = self.covariance.SqrtmLayer(self.covariance.CovpoolLayer(y), 3)
        y = y.reshape(b, m.num_heads, y.shape[-1], y.shape[-1])
        y = m.relu_op(m.layer_reduce_bn3(m.layer_reduce3(y)))
        y = m.relu_op(m.layer_reduce_bn4(m.layer_reduce4(y)))
        z = (x + m.head2(y.flatten(1))).reshape(ways, per_class, -1)
        return tamt_metric(z[:, shot:].flatten(0, 1).float(), z[:, :shot].float().mean(1), shot)

    def episode_loss(self, episode, shot, query_chunk=4):
        logits = self(episode, shot, query_chunk)
        labels = torch.arange(len(episode), device=episode.device).repeat_interleave(
            episode.shape[1] - shot)
        return F.cross_entropy(logits, labels), logits, labels

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
