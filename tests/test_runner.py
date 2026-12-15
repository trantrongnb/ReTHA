import json
import os
import torch
import pytest
from test_integration import make_video
from tamt_retha.config import read_config, model_configs
from tamt_retha.checkpoint_io import atomic_save, safe_load
from tamt_retha.models.videomae import VideoMAE
from tamt_retha.data.tamt_data import read_splits, make_loader
from tamt_retha import runner


@pytest.mark.parametrize('shot', [1, 5])
def test_real_decode_train_resume_evaluate(tmp_path, monkeypatch, shot):
    sample = tmp_path / 'sample.avi'
    make_video(sample)
    for stage in ('base', 'val', 'novel'):
        paths, labels = [], []
        for c in range(5):
            for i in range(shot + 1):
                path = tmp_path / f'{stage}_{c}_{i}.avi'
                os.link(sample, path)  # Synthetic fixture only; never a benchmark split.
                paths.append(str(path))
                labels.append(c)
        (tmp_path / f'{stage}.json').write_text(json.dumps(
            {'image_names': paths, 'image_labels': labels}))
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({
        'dataset': 'SYNTHETIC_TEST_ONLY', 'split_dir': str(tmp_path),
        'source_checkpoint': str(tmp_path / 'source.pt'), 'shot': shot, 'query': 1,
        'epochs': 2, 'train_episodes': 1, 'val_episodes': 1, 'test_episodes': 1,
        'test_repeats': 1, 'workers': 0,
        'encoder': {'dim':24,'depth':3,'heads':3,'patch_size':56,'lora_rank':2,
                    'grad_checkpointing':True},
        'retha': {'layers':[0,1,2], 'alpha_layer':1}}))
    cfg = read_config(config_path)
    source = VideoMAE(model_configs(cfg)[0])
    atomic_save({'module':{k:v for k,v in source.state_dict().items() if '.lora.' not in k}},
                cfg['source_checkpoint'])
    continuous = tmp_path / 'continuous'
    runner.train(cfg, continuous, 'cpu')
    # Simulate interruption before epoch 1, after epoch 0's complete checkpoint.
    original = runner.run_epoch
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError('test interruption')
        return original(*args, **kwargs)
    resumed = tmp_path / 'resumed'
    monkeypatch.setattr(runner,'run_epoch', interrupted)
    with pytest.raises(InterruptedError):
        runner.train(cfg, resumed, 'cpu')
    monkeypatch.setattr(runner,'run_epoch', original)
    runner.train(cfg, resumed, 'cpu', resumed / 'last_model.pt')
    a = safe_load(continuous / 'last_model.pt')
    b = safe_load(resumed / 'last_model.pt')
    for key, tensor in a['model'].items():
        torch.testing.assert_close(tensor,b['model'][key],rtol=0,atol=0)
    before = {k:v.clone() for k,v in b['model'].items()}
    report = runner.evaluate(cfg, resumed / 'best_model.pt', tmp_path / 'eval', 'cpu')
    assert report['total_episodes'] == 1
    after = safe_load(resumed / 'last_model.pt')['model']
    assert all(torch.equal(v,after[k]) for k,v in before.items())
    # Worker count must not change sampled videos or augmentations.
    splits = read_splits(cfg)
    _, loader0 = make_loader(cfg,splits['novel'],'test')
    _, loader2 = make_loader(dict(cfg,workers=2),splits['novel'],'test')
    torch.testing.assert_close(next(iter(loader0)),next(iter(loader2)),rtol=0,atol=0)
    with pytest.raises(FileExistsError):
        runner.train(cfg, continuous, 'cpu')
