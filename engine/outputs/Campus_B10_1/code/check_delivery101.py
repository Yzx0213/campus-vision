"""Check reported results, timing probes, and exported traces with the standard library."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify101 import main
from verify_transfer101 import check
from verify_extra101 import check_all
from verify_distance101 import check_distance
from verify_repeat101 import check_repeat,cohorts
from verify_tiles101 import check_tiles
from verify_release101 import release
from verify_switch101 import switches
from lab101 import check_lab
if __name__=='__main__':
    main()
    check()
    check_all()
    check_distance()
    check_repeat()
    cohorts()
    check_tiles()
    switches()
    check_lab()
    release()
