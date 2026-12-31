"""Reproduce numerical selection and frozen benchmarks from the two validation-selected weights."""
from pathlib import Path
import argparse,subprocess,sys,os
ROOT=Path(__file__).resolve().parents[1]
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--s-checkpoint',type=Path)
    p.add_argument('--m-checkpoint',type=Path)
    p.add_argument('--mode',choices=['s','m','select','score','fresh','test','all'],default='all')
    a=p.parse_args()
    os.environ['CAMPUS_MTMCT_ROOT']=str(ROOT)
    os.environ['YOLO_OFFLINE']='true'
    def step(script,*args):
        cmd=[sys.executable,'-u',str(ROOT/'scripts'/script),*map(str,args)]
        print('>',*cmd[2:],flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
    for fam,folder in [('s',a.s_checkpoint),('m',a.m_checkpoint)]:
        if a.mode in (fam,'all'):
            extra=['--source',folder/'weights/best.pt','--history',folder/'results.csv'] if folder else []
            step('b7_select.py','screen','--families',fam,*extra)
    if a.mode in ('select','all'):
        step('b7_select.py','choose')
        step('b7_select.py','track')
        step('b7_freeze.py')
    if a.mode in ('score','fresh','test','all'):
        step('b7_test.py','--source',a.source,'--split',a.mode if a.mode in ('test','fresh') else 'both')
if __name__=='__main__':run()
