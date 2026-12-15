#!/usr/bin/env python3
"""Download pinned Hugging Face Diving48 archive, verify, extract and audit IDs."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time

PROJECT = Path(__file__).resolve().parents[1]
REPO = 'bkprocovid19/diving48'
REVISION = '323ba190a22749aacf7f723a28d26be7dfc84823'
ARCHIVE = 'Diving48_rgb.tar.gz'
SIZE = 10287167940
SHA256 = '24e1cf350f2ec16fd1212ed57c90c148aab2c40fe61f43a7c4a68b8b0ae7c3e0'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default=str(PROJECT.parent/'data/Diving48'))
    args = p.parse_args()
    root = Path(args.out).resolve()
    root.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('HF_HOME', str(root/'.hf_home'))
    from huggingface_hub import hf_hub_download
    print(f'Downloading {REPO}@{REVISION}/{ARCHIVE} ({SIZE:,} bytes)',flush=True)
    path = Path(hf_hub_download(REPO, ARCHIVE, repo_type='dataset', revision=REVISION,
                              local_dir=root/'huggingface'))
    print('Download finished; verifying full archive SHA-256...',flush=True)
    if path.stat().st_size != SIZE or digest(path) != SHA256:
        raise ValueError('Archive size/SHA-256 mismatch; refusing extraction')
    print('SHA-256 verified. Extracting...',flush=True)
    extracted = root/'extracted'
    videos, regular_files, last = [], 0, time.monotonic()
    with tarfile.open(path,'r|gz') as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unsafe archive member: {member.name}')
            dest = extracted.joinpath(*relative.parts)
            if member.isdir():
                dest.mkdir(parents=True,exist_ok=True)
                continue
            if not member.isfile() or dest.is_symlink():
                raise ValueError(f'Unsupported archive member: {member.name}')
            if dest.exists():
                # Existing files may belong to an interrupted extraction. Compare
                # bytes before reusing them; never overwrite conflicting data.
                if not dest.is_file() or dest.stat().st_size != member.size:
                    raise FileExistsError(f'Conflicting extracted file: {dest}')
                expected = hashlib.sha256()
                source = archive.extractfile(member)
                for chunk in iter(lambda:source.read(1024*1024),b''):
                    expected.update(chunk)
                if digest(dest)!=expected.hexdigest():
                    raise FileExistsError(f'Conflicting extracted file contents: {dest}')
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                temp = dest.with_name(dest.name+'.download-extract.tmp')
                with archive.extractfile(member) as src, temp.open('wb') as output:
                    shutil.copyfileobj(src,output,1024*1024)
                if temp.stat().st_size!=member.size:
                    raise ValueError(f'Extraction size mismatch: {member.name}')
                temp.replace(dest)
            regular_files+=1
            if dest.suffix.lower()=='.mp4': videos.append(dest)
            if time.monotonic()-last>20:
                print(f'Extracted {regular_files:,} files, {len(videos):,} MP4s',flush=True)
                last=time.monotonic()
    if not videos:
        raise ValueError('Archive contains no MP4 videos')
    ids={v.stem for v in videos}
    if len(ids)!=len(videos):
        raise ValueError('Duplicate video IDs in archive')
    splits={}
    for name in ('base','val','novel'):
        f=PROJECT.parent/'TAMT/filelist/diving48'/f'{name}.json'
        data=json.loads(f.read_text())
        wanted={Path(item).stem for item in data['image_names']}
        missing=sorted(wanted-ids)
        splits[name]={'classes':len(set(data['image_labels'])),
                      'expected_videos':len(wanted),'available':len(wanted&ids),
                      'missing':len(missing),'missing_video_ids':missing,
                      'split_sha256':digest(f)}
    # Read a few actual frames to distinguish valid archive bytes from usable
    # video decoding. This is a sample check, not an exhaustive decode audit.
    from decord import VideoReader, cpu
    samples=[]
    for video in (videos[0],videos[len(videos)//2],videos[-1]):
        reader=VideoReader(str(video),ctx=cpu(0),num_threads=1)
        frame=reader[0].asnumpy()
        samples.append({'path':str(video),'frames':len(reader),'frame_shape':list(frame.shape)})
    report={'repo_id':REPO,'revision':REVISION,'archive':str(path),
            'archive_size':SIZE,'archive_sha256':SHA256,'archive_verified':True,
            'extracted_root':str(extracted),'regular_files':regular_files,
            'videos':len(videos),'video_bytes':sum(v.stat().st_size for v in videos),
            'video_directories':sorted({str(v.parent) for v in videos}),
            'sample_decode':samples,'tamt_splits':splits,
            'complete_for_tamt':all(s['missing']==0 for s in splits.values())}
    (root/'inventory.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('tamt_splits',)},indent=2),flush=True)
    print('TAMT split coverage:',{k:{a:b for a,b in v.items() if a!='missing_video_ids'}
                                   for k,v in splits.items()},flush=True)
    print(f'Finished. Inventory: {root/"inventory.json"}',flush=True)


if __name__=='__main__':
    main()
