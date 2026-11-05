#!/usr/bin/env python3
"""Replay recorded evaluations; default is a dry run. Preserve every attempt."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
PATH_FLAGS = {'--test_dir','--model_path','--alignment_model_under','--alignment_model_over','--voxelmorph_model_path'}
METRICS = ['precision','recall','F1','mAP','TP','FP','FN','mean_drift']

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304), b''): h.update(b)
    return h.hexdigest()

def commands(row, output):
    argv=[row['evaluator']]+list(row['argv'])
    for i, value in enumerate(argv):
        if value=='${RUN_OUTPUT}': argv[i]=str(output)
        elif i and argv[i-1] in PATH_FLAGS:
            target=ROOT/value
            if not target.exists(): raise FileNotFoundError(target)
            argv[i]=str(target.resolve())
    if row.get('observer'):
        command=[sys.executable,str(ROOT/row['observer']),'--variant-dir',str(ROOT),
                 '--output-dir',str(output),'--stage','full','--']+argv
    else:
        command=[sys.executable]+argv
    return argv,command

def summary(rows, stream):
    writer=csv.writer(stream)
    writer.writerow(['group','dataset','method','n','seeds']+[x+'_'+s for x in METRICS for s in ['mean','population_SD']])
    groups={}
    for row in rows: groups.setdefault(row['group'],[]).append(row)
    for group, items in sorted(groups.items()):
        seeds=[x['seed'] for x in items]
        if len(seeds)!=len(set(seeds)): raise ValueError('Duplicate seed in '+group)
        values=[]
        for key in METRICS:
            v=[float(x['expected']['metrics'][key]) for x in items]
            values += [statistics.mean(v), statistics.pstdev(v)]
        writer.writerow([group,items[0]['dataset'],items[0]['method'],len(items),' '.join(map(str,sorted(seeds)))]+values)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list',action='store_true')
    p.add_argument('--dataset',choices=['rigid','elastic','focal','mixed','real'])
    p.add_argument('--method',choices=['geometric','unweighted','entropy','uqinr','no_alignment','sift','voxel','idir'])
    p.add_argument('--study',choices=['0917','0918','0921','baseline'])
    p.add_argument('--seed',type=int)
    p.add_argument('--all',action='store_true',help='Select all recorded runs when no filter is supplied')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--reference-summary',action='store_true',help='Print mean/population-SD CSV from recorded metrics; no inference')
    a=p.parse_args()
    all_rows=json.loads((ROOT/'reproduction/runs.json').read_text())
    rows=[x for x in all_rows if (not a.dataset or x['dataset']==a.dataset)
          and (not a.method or x['method']==a.method) and (a.seed is None or x['seed']==a.seed)
          and (not a.study or x['study']==a.study)]
    if not rows: p.error('No recorded run matches these filters.')
    if a.reference_summary:
        if a.execute:p.error('--reference-summary cannot be combined with --execute')
        summary(rows,sys.stdout);return 0
    if a.list:
        for x in rows:print(x['id'])
        return 0
    if not (a.all or a.dataset or a.method or a.study or a.seed is not None):
        p.error('Choose filters or --all. Use --list to inspect recorded runs.')
    if any(x.get('registration_sha256') and digest(ROOT/'src/registration.py')!=x['registration_sha256'] for x in rows):
        p.error('Registration source differs from the recorded corrected implementation.')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    batch=ROOT/'outputs/reproductions'/stamp
    if not a.execute:
        for x in rows:
            _,cmd=commands(x,batch/x['id'])
            print(x['id']);print('cd '+shlex.quote(str(ROOT/'src'))+' && '+shlex.join(cmd))
        print('Dry run only. Add --execute to run the selected evaluations.')
        return 0
    subprocess.run([sys.executable,str(ROOT/'scripts/verify.py'),'--hashes'],check=True)
    import torch
    if not torch.cuda.is_available():p.error('CUDA is unavailable; no experiments started.')
    batch.mkdir(parents=True,exist_ok=False)
    runtime=ROOT/'.runtime'
    for n in ['tmp','cache','matplotlib']:(runtime/n).mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    overrides=dict(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',MPLBACKEND='Agg',
                   MPLCONFIGDIR=str(runtime/'matplotlib'),XDG_CACHE_HOME=str(runtime/'cache'),
                   TORCH_HOME=str(runtime/'cache/torch'),TMPDIR=str(runtime/'tmp'))
    env.update(overrides)
    completed=[]
    for x in rows:
        out=batch/x['id'];out.mkdir()
        argv,cmd=commands(x,out)
        record={'id':x['id'],'seed':x['seed'],'group':x['group'],'cwd':str(ROOT/'src'),
                'command':cmd,'evaluator_argv':argv,'environment':overrides,
                'started_utc':datetime.now(timezone.utc).isoformat(),'exit_status':None}
        log=out/'execution.json';log.write_text(json.dumps(record,indent=2)+'\n')
        print(shlex.join(cmd),flush=True)
        try:
            with (out/'console.log').open('w') as f:
                proc=subprocess.Popen(cmd,cwd=str(ROOT/'src'),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                for line in proc.stdout: print(line,end='',flush=True);f.write(line);f.flush()
                record['exit_status']=proc.wait()
        except KeyboardInterrupt:
            if 'proc' in locals():
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            record['exit_status']=130
        finally:
            record['ended_utc']=datetime.now(timezone.utc).isoformat()
            log.write_text(json.dumps(record,indent=2)+'\n')
        if record['exit_status']!=0:return record['exit_status']
        result=json.loads((out/'metrics.json').read_text())
        if not result.get('completed'):raise RuntimeError('Incomplete metrics: '+str(out))
        if x.get('observer'):
            obs=json.loads((out/'observation.json').read_text())
            if not obs.get('completed') or not obs.get('passed'):raise RuntimeError('Observer validation failed: '+str(out))
        completed.append(dict(x,expected=result))
    (batch/'selected_attempts.json').write_text(json.dumps([str(batch/x['id']) for x in completed],indent=2)+'\n')
    with (batch/'summary.csv').open('w',newline='') as f:summary(completed,f)
    print('Completed results:',batch)
    return 0

if __name__=='__main__':raise SystemExit(main())
