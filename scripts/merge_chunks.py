"""Merge chunked simulation outputs into one file per table.
Usage: python merge_chunks.py full    (reads data/sims/full/chunks/chunkXX_*.parquet)"""
import os
import sys
from pathlib import Path
import pandas as pd

run = sys.argv[1] if len(sys.argv) > 1 else "full"
AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root ($AGN or this file's parent folder)
d = AGN / "data/sims" / run
for table in ["params", "lc"]:
    files = sorted((d / "chunks").glob(f"chunk*_{table}.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df.to_parquet(d / f"{table}.parquet")
    print(f"{table}: {len(files)} chunks -> {len(df)} rows, {df.object_id.nunique()} objects")
assert df.object_id.nunique() == df.groupby("object_id").ngroups  # no duplicated ids across chunks
