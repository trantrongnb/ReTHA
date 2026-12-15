import torch
from torch import nn
from torch.nn import functional as F
from ..models.videomae import VideoMAE, EncoderConfig
from ..models.retha_tokens import VideoMAEReTHA, ReTHAConfig, VideoMeta


def tamt_metric(query, prototypes, shot):
    if shot == 1:
        return query @ prototypes.t()
    return -(query[:, None] - prototypes[None]).square().sum(-1)


class EpisodicReTHA(nn.Module):
    def __init__(self, encoder_cfg=None, retha_cfg=None):
        super().__init__()
        self.encoder = VideoMAE(encoder_cfg or EncoderConfig())
        self.retha = VideoMAEReTHA(retha_cfg or ReTHAConfig())
        if any(layer < 0 or layer >= self.encoder.cfg.depth
               for layer in self.retha.config.layers):
            raise ValueError("ReTHA layer outside encoder depth")

    def encode_support(self, support, labels, diagnostics=None):
        count = len(support)
        if labels.shape != (count,):
            raise ValueError("Support labels must match support batch")
        meta = VideoMeta(torch.arange(count, device=support.device),
                         torch.zeros(count, dtype=torch.long, device=support.device), labels)
        bank = {}
        def hook(layer, tokens, grid):
            return self.retha(layer, tokens, grid, meta, bank, True, diagnostics)
        return self.encoder(support, hook), bank

    def encode_query(self, query, bank):
        meta = VideoMeta.for_query(len(query), query.device)
        def hook(layer, tokens, grid):
            return self.retha(layer, tokens, grid, meta, bank, False)
        return self.encoder(query, hook)

    def forward(self, episode, shot, query_chunk=4):
        if episode.ndim != 6 or episode.shape[0] < 2:
            raise ValueError("Expected [ways,shot+query,3,T,H,W], ways >= 2")
        ways, per_class = episode.shape[:2]
        if not 0 < shot < per_class or query_chunk < 1:
            raise ValueError("Invalid shot/query chunk")
        support = episode[:, :shot].flatten(0, 1)
        query = episode[:, shot:].flatten(0, 1)
        labels = torch.arange(ways, device=episode.device).repeat_interleave(shot)
        feat, bank = self.encode_support(support, labels)
        prototypes = feat.float().reshape(ways, shot, -1).mean(1)
        logits = [tamt_metric(self.encode_query(q, bank).float(), prototypes, shot)
                  for q in query.split(query_chunk)]
        # Bank is local, unregistered state; it never survives an episode.
        return torch.cat(logits)

    def episode_loss(self, episode, shot, query_chunk=4):
        logits = self(episode, shot, query_chunk)
        labels = torch.arange(episode.shape[0], device=episode.device).repeat_interleave(
            episode.shape[1] - shot)
        return F.cross_entropy(logits, labels), logits, labels

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
