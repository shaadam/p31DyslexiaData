"""Shim (an earlier run): pyreadstat.read_sav backed by the stdlib reader savreader.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from savreader import read_sav as _rs
def read_sav(path):
    import pandas as pd
    names, rows, meta = _rs(path)
    return pd.DataFrame(rows, columns=names), meta
