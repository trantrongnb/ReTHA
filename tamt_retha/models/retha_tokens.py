"""ReTHA for CLS-free VideoMAE tubelets; single-view support fallback."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from ..upstream import retha_core

core = retha_core()
VideoMeta = core.VideoMeta


@dataclass
class ReTHAConfig:
    layers: tuple = (6, 7, 8, 9, 10, 11)
    mode: str = "full"
    rho: float = 0.1
    gamma: float = 0.1
    kappa: int = 5
    tube: str = "match"
    tube_radius: int = 1
    tube_mu: float = 0.5
    lam: float = 0.5
    budget: str = "video"
    head_criterion: str = "margin_motion"
    alpha_layer: int = 8
    alpha_init: float = 0.2
    beta_init: float = 0.05
    chunk: int = 8


def valid_classes(meta, entry):
    """[B,C] independent reference availability; queries use all support."""
    return torch.stack([(meta.vid[:, None] != entry.vid[ix][None]).any(1)
                        for ix in entry.class_index], dim=1)


def build_bank(z, zn, meta, motion, cfg, norm):
    if meta.label is None or (meta.vid < 0).any():
        raise ValueError("Bank construction requires labeled support with nonnegative video IDs")
    labels = meta.label
    count = int(labels.max().item()) + 1
    indices = [torch.where(labels == c)[0] for c in range(count)]
    if count < 2 or any(len(ix) == 0 for ix in indices):
        raise ValueError("Support labels must be contiguous 0..N-1 with N >= 2")
    entry = core.BankEntry(zn, meta.vid, meta.view, labels, indices)
    scores = core.recurrence_scores(zn, meta.vid, meta.view, entry, cfg.kappa,
                                    False, motion, True, cfg.chunk)
    top = scores.topk(2, dim=-1).values
    margin = (top[..., 0] - top[..., 1]).clamp_min(0)
    margin = margin / (margin.max() + 1e-6)
    valid = valid_classes(meta, entry)
    own_valid = valid.gather(1, labels[:, None])
    own = (scores.argmax(-1) == labels[:, None]) & own_valid
    anchors = []
    for ix in indices:
        values = z[ix].flatten(0, 1)
        m, ok = margin[ix].flatten(), own[ix].flatten()
        if ok.any():
            weights = (m / cfg.anchor_tau).masked_fill(~ok, -torch.inf).softmax(0)
        elif motion[ix].sum() > 0:
            weights = motion[ix].flatten() / motion[ix].sum()
        else:
            weights = torch.full_like(m, 1 / m.numel())
        anchors.append((weights[:, None] * values).sum(0))
    raw = torch.stack(anchors)
    entry.pull_anchor = F.normalize(raw - raw.mean(0, keepdim=True), dim=-1) * norm
    entry.push_anchor = F.normalize(raw, dim=-1) * norm
    return entry


def select_with_validity(scores, motion, meta, entry, cfg):
    valid = valid_classes(meta, entry)
    eligible_video = valid.all(1)
    selection = core.select_tokens(scores, motion, cfg, cfg.lam)
    # Explicitly guard AFTER smoothing: filled missing-class ties may disappear.
    selection.head &= eligible_video[:, None, None, None]
    selection.tail = core._topk_mask(
        (-selection.rel).masked_fill(selection.head, -torch.inf),
        cfg.gamma, cfg.budget
    ) & ~selection.head
    # Never push toward an unavailable class, including all-score ties.
    selection.jminus = scores.masked_fill(
        ~valid[:, None, None, None, :], torch.inf
    ).argmin(-1)
    return selection


class VideoMAEReTHA(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ReTHAConfig()
        c = self.config
        if c.mode not in ("off", "full", "pull_only", "push_only"):
            raise ValueError("Unknown ReTHA mode")
        if len(set(c.layers)) != len(c.layers) or not c.layers:
            raise ValueError("ReTHA needs unique active layer indices")
        if not (0 <= c.rho <= 1 and 0 <= c.gamma <= 1 and 0 <= c.lam <= 1):
            raise ValueError("Ratios and lambda must be in [0,1]")
        if c.kappa < 1 or c.chunk < 1 or c.tube not in ("none", "fixed", "match"):
            raise ValueError("Invalid recurrence/tube configuration")
        if c.tube_radius < 0 or not 0 <= c.tube_mu <= 1:
            raise ValueError("Invalid tube radius/EMA coefficient")
        if c.budget not in ("video", "frame") or c.head_criterion not in (
                "relevance", "margin", "margin_motion"):
            raise ValueError("Invalid token selection configuration")
        self.cfg = core.ReTHAConfig(
            layers=tuple(c.layers), mode=c.mode, rho=c.rho, gamma=c.gamma,
            kappa=c.kappa, tube=c.tube, tube_radius=c.tube_radius, tube_mu=c.tube_mu,
            lam=c.lam, pool=1, budget=c.budget, head_criterion=c.head_criterion,
            chunk=c.chunk, allow_self_view=False, modulate_context=False, head_seed=False)
        self.layer_index = {layer: index for index, layer in enumerate(c.layers)}
        self.alpha = nn.Parameter(torch.tensor(
            [c.alpha_init if layer == c.alpha_layer else 0.0 for layer in c.layers]),
            requires_grad=c.mode in ("full", "pull_only"))
        self.beta = nn.Parameter(torch.full((len(c.layers),), c.beta_init),
                                 requires_grad=c.mode in ("full", "push_only"))

    def forward(self, layer, x, grid, meta, bank, build=False, diagnostics=None):
        if self.config.mode == "off" or layer not in self.layer_index:
            return x
        b, n, d = x.shape
        t, h, w = grid
        if n != t * h * w:
            raise ValueError("Token count does not match tubelet grid")
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            patches = x.detach().float().reshape(b, t, h, w, d)
            zn = F.normalize(patches, dim=-1)
            motion = core.compute_motion(zn, median=True)
            if build:
                if layer in bank:
                    raise ValueError("Support bank must be fresh for each forward")
                bank[layer] = build_bank(
                    patches.reshape(b, n, d), zn.reshape(b, n, d), meta,
                    motion.reshape(b, n), self.cfg, patches.norm(dim=-1).mean())
            if layer not in bank:
                raise ValueError(f"Missing support bank at layer {layer}")
            entry = bank[layer]
            scores = core.recurrence_scores(
                zn.reshape(b, n, d), meta.vid, meta.view, entry,
                self.cfg.kappa, False, motion.reshape(b, n), True, self.cfg.chunk
            ).reshape(b, t, h, w, -1)
            if self.cfg.tube != "none" and t > 1:
                scores = core.tube_smooth(scores, zn, self.cfg.tube,
                                          self.cfg.tube_radius, self.cfg.tube_mu)
            sel = select_with_validity(scores, motion, meta, entry, self.cfg)
            if diagnostics is not None:
                diagnostics[layer] = {"head": sel.head.detach(), "tail": sel.tail.detach()}
        i = self.layer_index[layer]
        delta = torch.zeros_like(patches)
        if self.config.mode in ("full", "pull_only"):
            delta = delta + self.alpha[i] * sel.head[..., None] * entry.pull_anchor[sel.jplus]
        if self.config.mode in ("full", "push_only"):
            delta = delta - self.beta[i] * sel.tail[..., None] * entry.push_anchor[sel.jminus]
        return x + delta.reshape(b, n, d).to(x.dtype)
