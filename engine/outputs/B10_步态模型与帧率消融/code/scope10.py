"""Read the locked experiment and isolate all post-hoc derived data from its release."""
import os,sys
from pathlib import Path
ADIR=Path(__file__).resolve().parents[1]
EVID=ADIR/'evidence'
EVID.mkdir(exist_ok=True,parents=True)
SBOX=Path(os.environ.get('B10_CAUSE_SCRATCH',ADIR.parents[1]/'work/b10/modelstudy/scratch')).resolve()
SBOX.mkdir(exist_ok=True,parents=True)
TEN=ADIR.parent/'Campus_B10'
sys.path.insert(0,str(TEN/'code'))
import common10 as core
core.TEMP=SBOX
original=core.tracks_path
def track_path(v,s,c):
    return core.B9/f'base/fit_{c}.json' if s=='fit' and v=='B8' else original(v,s,c)
core.tracks_path=track_path
from common10 import *
def validate_release():
    check_lock()
    for k,v in read(TEN/'MANIFEST.json')['sha256'].items():require(TEN/k,v)
