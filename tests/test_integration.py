import copy
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.dont_write_bytecode = True
torch.set_num_threads(2)
from tamt_retha.models.videomae import VideoMAE, EncoderConfig
from tamt_retha.models.retha_tokens import ReTHAConfig, VideoMeta, core, select_with_validity
from tamt_retha.methods.episodic_retha import EpisodicReTHA, tamt_metric
from tamt_retha.checkpoint_io import load_source, safe_load, atomic_save, rng_state, restore_rng
from tamt_retha.data.tamt_data import Split, EpisodeDataset, cpu_rng, decode_tamt, read_splits
from tamt_retha.upstream import WORKSPACE, source_module, tamt_dataset

SOURCE = WORKSPACE / 'TAMT/checkpoints/pretrained/112112vit-s-140epoch.pt'


def tiny(checkpoint=False):
    return EpisodicReTHA(
        EncoderConfig(image_size=16, frames=4, patch_size=8, dim=24, depth=3,
                      heads=3, lora_rank=2, lora_dropout=0, drop_path=0,
                      grad_checkpointing=checkpoint),
        ReTHAConfig(layers=(0, 1, 2), alpha_layer=1, rho=.25, gamma=.25))


@pytest.mark.parametrize('shot', [1, 5])
@pytest.mark.parametrize('checkpoint', [False, True])
def test_episode_gradient_and_frozen_weights(shot, checkpoint):
    torch.manual_seed(17)
    model = tiny(checkpoint).train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    episode = torch.randn(5, shot + 2, 3, 4, 16, 16)
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=.001)
    loss, logits, labels = model.episode_loss(episode, shot, 3)
    assert logits.shape == (10, 5) and labels.tolist() == [0,0,1,1,2,2,3,3,4,4]
    loss.backward()
    grads = dict(model.named_parameters())
    for n, p in grads.items():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), n
        else:
            assert p.grad is None, n
    assert model.retha.alpha.grad.abs().sum() > 0
    assert model.retha.beta.grad.abs().sum() > 0
    assert any(p.grad.abs().sum() > 0 for n, p in grads.items() if '.lora.' in n)
    optimizer.step()
    for n, p in grads.items():
        if not p.requires_grad:
            assert torch.equal(p, before[n]), n
    # Zero-initialized B makes A's first gradient zero; after one update it flows.
    optimizer.zero_grad()
    model.episode_loss(episode, shot, 3)[0].backward()
    assert any(p.grad.abs().sum() > 0 for n,p in grads.items() if n.endswith('.lora_A'))


def test_single_shot_guard_after_temporal_smoothing():
    model = tiny().eval()
    support = torch.randn(5, 3, 4, 16, 16)
    diagnostics = {}
    _, bank = model.encode_support(support, torch.arange(5), diagnostics)
    assert all(not d['head'].any() for d in diagnostics.values())
    assert all(d['tail'].any() for d in diagnostics.values())
    assert all(not entry.pull_anchor.requires_grad and not entry.zn.requires_grad
               for entry in bank.values())
    # A changing competitor creates a positive margin after EMA for missing class 0.
    scores = torch.tensor([[[[[.9,.9,.1,.2,.3]]], [[[.9,.1,.9,.2,.3]]]]])
    z = torch.ones(1, 2, 1, 1, 2)
    smoothed = core.tube_smooth(scores, z, 'fixed', 1, .5)
    meta = VideoMeta(torch.tensor([0]), torch.tensor([0]), torch.tensor([0]))
    selection = select_with_validity(smoothed, torch.zeros(1,2,1,1), meta,
                                     bank[0], model.retha.cfg)
    assert not selection.head.any()
    assert (selection.jminus != 0).all()


@pytest.mark.parametrize('shot', [1, 5])
def test_query_chunk_order_bank_isolation_and_inference(shot):
    torch.manual_seed(4)
    model = tiny().eval()
    ep = torch.randn(5, shot + 2, 3, 4, 16, 16)
    with torch.no_grad():
        a = model(ep, shot, 1)
        b = model(ep, shot, 10)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-5)
        _, bank = model.encode_support(ep[:, :shot].flatten(0,1),
                                       torch.arange(5).repeat_interleave(shot))
        query = ep[:, shot:].flatten(0,1)
        permutation = torch.randperm(len(query))
        qa = model.encode_query(query, bank)
        qb = model.encode_query(query[permutation], bank)
        torch.testing.assert_close(qa[permutation], qb)
        model(torch.randn_like(ep), shot)
        torch.testing.assert_close(model(ep, shot), a, rtol=1e-5, atol=2e-5)
    assert not any('bank' in name for name in model.state_dict())
    assert all(p.grad is None for p in model.parameters())


def test_metric_matches_tamt():
    q, p = torch.randn(7, 24), torch.randn(5, 24)
    torch.testing.assert_close(tamt_metric(q,p,1), q @ p.T)
    torch.testing.assert_close(tamt_metric(q,p,5), -torch.cdist(q,p).square())


@pytest.mark.skipif(not SOURCE.is_file(), reason='Source checkpoint not present')
def test_real_source_checkpoint_and_source_encoder_parity():
    adapted = VideoMAE().eval()
    report = load_source(adapted, SOURCE)
    assert report['encoder_tensors'] == 160
    assert sum(p.numel() for p in EpisodicReTHA().parameters() if p.requires_grad) == 442380
    original = source_module('_tamt_parity_source', WORKSPACE / 'TAMT/network/VideoMAE.py')
    original = original.vit_small_patch16_112().eval()
    source = safe_load(SOURCE)['module']
    original.load_state_dict({k:v for k,v in source.items() if not k.startswith('head.')}, strict=False)
    video = torch.randn(1,3,16,112,112)
    with torch.no_grad():
        expected = original.patch_embed(video) + original.pos_embed
        for block in original.blocks:
            # Execute the source pretrained path only, bypassing target TAA.
            expected = expected + block.drop_path(block.attn(block.norm1(expected)))
            expected = expected + block.drop_path(block.mlp(block.norm2(expected)))
        torch.testing.assert_close(adapted.forward_tokens(video), expected, rtol=0, atol=0)
        torch.testing.assert_close(adapted(video), original.fc_norm(expected.mean(1)), rtol=0, atol=0)


def test_checkpoint_rejects_missing_and_foreign_weights(tmp_path):
    model = tiny().encoder
    state = {k:v for k,v in model.state_dict().items() if '.lora.' not in k}
    file = tmp_path / 'source.pt'
    atomic_save({'module': state}, file)
    load_source(model, file)
    state.pop('fc_norm.weight')
    atomic_save({'module': state}, file)
    with pytest.raises(ValueError, match='missing'):
        load_source(model, file)
    atomic_save({'state': state}, file)
    with pytest.raises(ValueError, match='module'):
        load_source(model, file)


def make_video(path):
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 12, (128,128))
    assert writer.isOpened()
    rng = np.random.default_rng(123)
    for _ in range(32):
        writer.write(rng.integers(0,256,(128,128,3),dtype=np.uint8))
    writer.release()


def test_original_preprocessing_exact_and_rng_isolated(tmp_path):
    video = tmp_path / 'sample.avi'
    make_video(video)
    torch.manual_seed(42)
    before = torch.get_rng_state().clone()
    actual = decode_tamt(str(video),112,8)
    assert torch.equal(before, torch.get_rng_state())
    with cpu_rng(8):
        expected = tamt_dataset().VideoClsDataset(112,samples=str(video)).getitem()
    assert actual.shape == (3,16,112,112)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    broken = tmp_path / 'broken.avi'
    broken.write_bytes(b'not a video')
    with pytest.raises(RuntimeError,match='decode'):
        decode_tamt(str(broken),112,8)


def test_split_mapping_sampling_manifest_and_no_substitution(tmp_path):
    path = tmp_path / 'base.json'
    path.write_text(json.dumps({'image_names':[f'/old/{c}/{i}.avi' for c in range(6) for i in range(8)],
                                'image_labels':[c for c in range(6) for _ in range(8)]}))
    split = Split(path,[{'from':'/old','to':str(tmp_path)}])
    with pytest.raises(FileNotFoundError,match='unavailable'):
        split.validate(5,5,2)
    a = EpisodeDataset(split,5,5,2,4,12,'train')
    b = EpisodeDataset(split,5,5,2,4,12,'train')
    assert a.record(0) == b.record(0)
    assert a.record(0) != a.record(1)
    for row in a.record(0)['indices']:
        assert len(row) == len(set(row)) == 7
    manifest = tmp_path / 'episodes.json'
    a.save_manifest(manifest)
    b.save_manifest(manifest)
    with pytest.raises(ValueError,match='differs'):
        EpisodeDataset(split,5,5,2,4,13,'train').save_manifest(manifest)


def test_original_tamt_baseline_parity(monkeypatch):
    from tamt_retha.methods.tamt_baseline import TAMTBaseline
    baseline = TAMTBaseline(5,1,1).eval()
    baseline.load_source(SOURCE)
    video = torch.randn(5,2,3,16,112,112)
    # Original MetaTemplate hardcodes .cuda(); redirect only within this CPU test.
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self,*args,**kwargs:self)
    with torch.no_grad():
        actual = baseline(video,1)
        expected = baseline.net.set_forward(video)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)


def test_checkpoint_rng_roundtrip(tmp_path):
    state = rng_state(torch.device('cpu'))
    atomic_save({'rng':state}, tmp_path/'state.pt')
    expected = torch.rand(3)
    restore_rng(safe_load(tmp_path/'state.pt')['rng'], torch.device('cpu'))
    assert torch.equal(torch.rand(3),expected)


@pytest.mark.parametrize('mode', ['full','lora_only','retha_only','frozen'])
def test_ablation_modes_train_only_expected_parameters(mode):
    from tamt_retha.config import read_config
    from tamt_retha.runner import build_model
    cfg = read_config(WORKSPACE/'TAMT_ReTHA/configs/hmdb51.json', mode=mode)
    cfg['encoder'].update(image_size=16,frames=4,patch_size=8,dim=24,depth=3,heads=3,lora_rank=2)
    cfg['retha'].update(layers=[0,1,2],alpha_layer=1)
    model = build_model(cfg)
    names = [n for n,p in model.named_parameters() if p.requires_grad]
    assert any('.lora.' in n for n in names) == (mode in ('full','lora_only'))
    assert any(n.startswith('retha.') for n in names) == (mode in ('full','retha_only'))
    assert all('.lora.' in n or n.startswith('retha.') for n in names)
    loss = model.episode_loss(torch.randn(5,2,3,4,16,16),1)[0]
    assert torch.isfinite(loss)
    if mode == 'frozen':
        assert not loss.requires_grad and not names
    else:
        loss.backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
