"""Keep a reproduction separate from published evaluation and production settings."""
from pathlib import Path
import os,re

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'experiments/b6'
CONFIG=ROOT/'configs/b6_selected.yaml'
run_id=os.environ.get('CAMPUS_B6_RUN_ID','')
if run_id:
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}',run_id):
        raise ValueError('Use a plain alphanumeric run ID, hyphens or underscores.')
    E=E/'reproductions'/run_id
    CONFIG=E/'b6_selected.yaml'
