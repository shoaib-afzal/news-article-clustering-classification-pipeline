"""Copy existing summaries onto the newly cleaned articles (no model is loaded).
Run from the Project folder: python sync.py
"""
import shutil
from pathlib import Path

import pandas as pd

path = Path("Processed_Data/processed_data.csv")
backup = Path("Processed_Data/processed_data_backup.csv")
if not backup.exists():
    shutil.copy(path, backup)

# --features-only rewrites summary.json, so keep the original summarisation statistics.
stats = Path("Processed_Data/summary.json")
stats_backup = Path("Processed_Data/summary_backup.json")
if stats.exists() and not stats_backup.exists():
    shutil.copy(stats, stats_backup)

old = pd.read_csv(path, low_memory=False)
clean = pd.read_csv("Clean_Data/clean_data.csv", low_memory=False)

summaries = dict(zip(old["article_id"].astype(str), old["summary"]))
clean["summary"] = clean["article_id"].astype(str).map(summaries)

clean.to_csv(path, index=False)
print("rows:", len(clean), "| without summary:", clean["summary"].isna().sum())
