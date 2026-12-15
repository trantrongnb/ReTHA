import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('ucf_index', Path(__file__).parents[1]/'scripts/prepare_ucf101.py')
index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(index)


def fixture(tmp_path):
    splits, source = tmp_path/'splits', tmp_path/'source'
    splits.mkdir()
    for split, storage in [('base','test'),('val','train'),('novel','val')]:
        relative = Path(f'{split}_class')/f'{split}.avi'
        target = source/storage/relative
        target.parent.mkdir(parents=True)
        target.write_bytes(b'test-index-only')
        (splits/f'{split}.json').write_text(json.dumps(
            {'image_names':['/author/'+relative.as_posix()],'image_labels':[0]}))
    return splits, source


def test_storage_split_does_not_override_tamt_membership(tmp_path):
    splits, source = fixture(tmp_path)
    records, summaries = index.plan_index(splits,source)
    assert summaries['base']['storage_locations'] == {'test':1}
    root = index.build_index(records,tmp_path/'view')
    index.build_index(records,root)  # Safe to rerun, with no data duplication.
    for record in records:
        link = root/record['relative']
        assert link.is_symlink() and link.resolve() == Path(record['target'])
        assert record['relative'].startswith(record['split']+'_class/')


def test_missing_or_ambiguous_video_fails_before_index_creation(tmp_path):
    splits, source = fixture(tmp_path)
    original = source/'test/base_class/base.avi'
    duplicate = source/'train/base_class/base.avi'
    duplicate.parent.mkdir(parents=True)
    duplicate.write_bytes(original.read_bytes())
    with pytest.raises(ValueError,match='exactly one AVI'):
        index.plan_index(splits,source)
    duplicate.unlink()
    original.unlink()
    with pytest.raises(ValueError,match='exactly one AVI'):
        index.plan_index(splits,source)


def test_index_does_not_overwrite_existing_file(tmp_path):
    splits, source = fixture(tmp_path)
    records, _ = index.plan_index(splits,source)
    root = tmp_path/'view'
    existing = root/records[0]['relative']
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b'existing')
    with pytest.raises(FileExistsError,match='conflicts'):
        index.build_index(records,root)
    assert existing.read_bytes() == b'existing'
