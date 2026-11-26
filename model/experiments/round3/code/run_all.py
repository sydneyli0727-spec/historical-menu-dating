"""Reproduce all phases in a NEW run directory; never overwrites earlier runs."""
import argparse
import subprocess
import sys
from common import BASE,ROOT,run_path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);a=p.parse_args()
    if run_path(a.run_dir).exists():raise FileExistsError('Choose a new run directory')
    for filename,extra in [('freeze.py',[]),('train.py',['--phase','select']),('train.py',['--phase','refit']),
                           ('evaluate.py',[]),('report.py',[]),('verify.py',[])]:
        subprocess.run([sys.executable,str(BASE/'code'/filename),'--run-dir',a.run_dir,*extra],cwd=ROOT,check=True)
