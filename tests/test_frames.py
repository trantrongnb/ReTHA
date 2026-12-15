import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

from tamt_retha.data.frame_data import frame_files, sample_frame_indices, read_frame_buffer
from tamt_retha.data.tamt_data import Split, EpisodeDataset, cpu_rng, decode_tamt, make_loader
from tamt_retha.config import read_config
from tamt_retha.upstream import WORKSPACE, tamt_dataset


def make_frames(folder, count=5):
    folder.mkdir(parents=True)
    for i in range(count):
        Image.fromarray(np.random.default_rng(i).integers(0,256,(120,160,3),dtype=np.uint8)).save(
            folder / f'{i+1}.jpg')


@pytest.mark.parametrize('length', [1,4,5,15,16,17,32,82,213])
def test_segment_sampling_short_repeat_and_bounds(length):
    with cpu_rng(17):
        a = sample_frame_indices(length)
    with cpu_rng(17):
        assert a == sample_frame_indices(length)
    assert len(a) == 16 and min(a) >= 0 and max(a) < length
    assert a == sorted(a)
    if length < 16:
        assert set(a) == set(range(length))
    else:
        for i,index in enumerate(a):
            assert i*length//16 <= index < (i+1)*length//16


def test_jpg_decode_original_spatial_augmentation_and_order(tmp_path):
    folder = tmp_path/'frames'
    make_frames(folder,12)
    assert [p.name for p in frame_files(folder)][:3] == ['1.jpg','2.jpg','3.jpg']
    assert frame_files(folder)[-1].name == '12.jpg'
    before = torch.get_rng_state().clone()
    actual = decode_tamt(str(folder),112,23,'frames')
    assert torch.equal(before,torch.get_rng_state())
    original = tamt_dataset()
    with cpu_rng(23):
        buffer = read_frame_buffer(folder)
        args = original.Arg2()
        args.input_size = 112
        expected = original.VideoClsDataset(112,samples=str(folder))._aug_frame(buffer,args)
    assert actual.shape == (3,16,112,112) and torch.isfinite(actual).all()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_frame_errors_are_not_silently_skipped(tmp_path):
    empty=tmp_path/'empty'
    empty.mkdir()
    with pytest.raises(ValueError,match='no JPG'):
        frame_files(empty)
    with pytest.raises(FileNotFoundError,match='does not exist'):
        frame_files(tmp_path/'missing')
    broken=tmp_path/'broken'
    broken.mkdir()
    (broken/'1.jpg').write_bytes(b'broken')
    with pytest.raises(RuntimeError,match='Cannot decode JPG'):
        decode_tamt(str(broken),112,1,'frames')


def test_frame_mapping_worker_determinism_and_manifest(tmp_path):
    names,labels=[],[]
    for c in range(5):
        for i in range(2):
            names.append(f'/author/class{c}/video{i}.avi')
            labels.append(c)
            make_frames(tmp_path/'frames'/f'class{c}'/f'video{i}',4)
    path=tmp_path/'base.json'
    path.write_text(json.dumps({'image_names':names,'image_labels':labels}))
    split=Split(path,data_format='frames',frame_root=tmp_path/'frames')
    split.validate(5,1,1)
    assert split.originals == names and split.labels == labels
    assert split.summary()['missing_files'] == 0
    cfg={'train_episodes':1,'seed':1,'ways':5,'shot':1,'query':1,'workers':0,
         'encoder':{'image_size':112}}
    ds,loader0=make_loader(cfg,split,'train')
    _,loader2=make_loader(dict(cfg,workers=2),split,'train')
    torch.testing.assert_close(next(iter(loader0)),next(iter(loader2)),rtol=0,atol=0)
    file=tmp_path/'manifest.json'
    ds.save_manifest(file)
    manifest=json.loads(file.read_text())
    assert manifest['data_format']=='frames' and 'short-repeat' in manifest['preprocessing']
    # The raw-video backend must continue to reject frame-only input.
    with pytest.raises(FileNotFoundError,match='unavailable'):
        Split(path).validate(5,1,1)


def test_hmdb_config_uses_frames_only_when_explicit():
    frames=read_config(WORKSPACE/'TAMT_ReTHA/configs/hmdb51.json')
    video=read_config(WORKSPACE/'TAMT_ReTHA/configs/hmdb51_video.json')
    assert frames['data_format']=='frames'
    assert Path(frames['frame_root']) == WORKSPACE/'data/HMDB51'
    assert video['data_format']=='video' and video['frame_root'] is None
