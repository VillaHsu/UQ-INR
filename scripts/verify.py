#!/usr/bin/env python3
"""Verify the portable repository without running a detector or changing data."""
import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--hashes',action='store_true');a=p.parse_args()
    manifest=json.loads((ROOT/'reproduction/files.json').read_text())
    for rel, item in manifest.items():
        target=ROOT/rel
        assert target.is_file(), 'Missing file: '+rel
        if a.hashes:assert digest(target)==item['sha256'], 'Changed file: '+rel
    for target in (ROOT/'src').rglob('*.py'):ast.parse(target.read_text())
    assert len(list((ROOT/'weights').glob('*.pth')))==6
    assert (ROOT/'src/swin_transformer_v2/cifar10_swin_t_deformable_best_model_backbone.pt').is_file()
    sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT/'src'))
    for name in ['registration','model','dataset','utils','metrics','baselines','idir_baseline']:
        mod=importlib.import_module(name)
        assert ROOT/'src' in Path(mod.__file__).resolve().parents
    rows=json.loads((ROOT/'reproduction/runs.json').read_text())
    assert len({x['id'] for x in rows})==len(rows)
    for row in rows:
        assert row['seed'] is not None
        assert (ROOT/'src'/row['evaluator']).is_file()
        if row.get('observer'):assert (ROOT/row['observer']).is_file()
        for i, value in enumerate(row['argv']):
            if i and row['argv'][i-1] in {'--test_dir','--model_path','--alignment_model_under','--alignment_model_over','--voxelmorph_model_path'}:
                assert not Path(value).is_absolute() and (ROOT/value).exists(),value
    from PIL import Image
    import numpy as np
    from torchvision.transforms import ToTensor
    from dataset import CavityDataset
    paths={'rigid':('motion_blur_exp',10),'elastic':('elastic',20),'focal':('focal',20),'mixed':('mix',30),
           'real':('20260617_IRP_Over and Underfocus TEM for cavities',5)}
    report={'passed':False,'datasets':{},'recorded_runs':len(rows),'hashes_checked':len(manifest) if a.hashes else 0}
    for name,(folder,n) in paths.items():
        b=ROOT/'data'/folder/'composite_misaligned'
        imgs=sorted((b/'test/images').glob('*.png'));labels=sorted((b/'test/labels').glob('*.txt'))
        assert len(imgs)==len(labels)==n
        assert [x.stem for x in imgs]==[x.stem for x in labels]
        assert len(list((b/'train/images').glob('*.png')))==70
        ds=CavityDataset(str(b/'test/images'),str(b/'test/labels'),transform=ToTensor())
        sample=ds[0];assert tuple(sample[0].shape)==(3,1024,1024)
        objects=0
        for ip,lp in zip(imgs,labels):
            arr=np.asarray(Image.open(ip).convert('RGB'))
            assert arr.shape==(1024,1024,3) and not arr[:,:,0].any()
            for line in lp.read_text().splitlines():
                v=[float(x) for x in line.split()];coords=np.asarray(v[1:]).reshape(-1,2)
                assert v[0]==0 and len(coords)>=3 and np.isfinite(coords).all()
                assert (coords.max(0)>coords.min(0)).all()
                objects+=1
        report['datasets'][name]={'pairs':n,'objects':objects,'normalization_images':70}
    report['passed']=True
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
