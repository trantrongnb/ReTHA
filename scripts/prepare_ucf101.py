#!/usr/bin/env python3
"""Build a symlink view of local AVI files using TAMT's unchanged JSON splits.

The source folder names train/val/test are storage locations only. TAMT JSON
membership determines which clips belong to base/val/novel.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def plan_index(split_dir, source_root):
    records, summaries, seen = [], {}, set()
    for split in ('base', 'val', 'novel'):
        file = Path(split_dir) / f'{split}.json'
        data = json.loads(file.read_text())
        names, labels = data['image_names'], data['image_labels']
        if not names or len(names) != len(labels):
            raise ValueError(f'Invalid split: {file}')
        locations = {}
        for original, label in zip(names, labels):
            p = Path(original)
            relative = Path(p.parent.name) / p.name
            if relative.as_posix() in seen:
                raise ValueError(f'Duplicate class/video identity across splits: {relative}')
            seen.add(relative.as_posix())
            candidates = [Path(source_root) / storage / relative
                          for storage in ('train', 'val', 'test')]
            found = [candidate for candidate in candidates if candidate.is_file()]
            if len(found) != 1:
                raise ValueError(f'Expected exactly one AVI for {relative}; found {found}')
            target = found[0].resolve()
            if target.stat().st_size == 0:
                raise ValueError(f'Empty video: {target}')
            storage = found[0].parents[1].name
            locations[storage] = locations.get(storage, 0) + 1
            records.append({'split': split, 'original': original, 'label': label,
                            'relative': relative.as_posix(), 'target': str(target)})
        summaries[split] = {'classes': len(set(labels)), 'videos': len(names),
                            'split_sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
                            'storage_locations': locations}
    return records, summaries


def build_index(records, index_root):
    index_root = Path(index_root).resolve()
    # Validate existing entries before creating new ones; never overwrite data.
    for record in records:
        link = index_root / record['relative']
        if os.path.lexists(link):
            if not link.is_symlink() or link.resolve() != Path(record['target']):
                raise FileExistsError(f'Index entry conflicts with planned video: {link}')
    for record in records:
        link = index_root / record['relative']
        if not os.path.lexists(link):
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(record['target'])
    return index_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', default='/home/iec/disk2/TrongTV/Manta/ucf101')
    parser.add_argument('--split-dir', default=str(PROJECT.parent/'TAMT/filelist/ucf101-molo'))
    parser.add_argument('--index-root', default=str(PROJECT/'data_indexes/ucf101'))
    parser.add_argument('--report', default=str(PROJECT/'validation/ucf101_data_index.json'))
    args = parser.parse_args()
    records, summaries = plan_index(args.split_dir, args.source_root)
    root = build_index(records, args.index_root)
    report = {'source_root': str(Path(args.source_root).resolve()),
              'index_root': str(root), 'copy_type': 'symlinks to existing AVI files; no video copies',
              'membership': 'unchanged TAMT JSON splits, independent of source storage train/val/test',
              'splits': summaries, 'videos': records}
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({'index_root': str(root), 'splits': summaries,
                      'indexed_videos': len(records)}, indent=2))


if __name__ == '__main__':
    main()
