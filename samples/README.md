# Sample datasets

Small samples only — the original datasets are git-ignored and are NOT in this repo.
Regenerate with: `python3 scripts/make_samples.py` (seed 42).

| Sample file | Rows sampled | Rows in original | Size |
|---|---|---|---|
| `samples/Clean_Data/clean_data_sample.csv` | 500 | 57,057 | 315 KiB |
| `samples/Processed_Data/processed_data_sample.csv` | 500 | 57,057 | 650 KiB |
| `samples/Cluster_Data/cluster_data_sample.csv` | 500 | 57,057 | 387 KiB |
| `samples/Scraper_Data/scrapped_data_sample.csv` | 500 | 60,000 | 312 KiB |
| `samples/Train-Test_Data/train_sample.csv` | 200 | 21,777 | 63 KiB |
| `samples/Train-Test_Data/val_sample.csv` | 50 | 4,666 | 16 KiB |
| `samples/Train-Test_Data/test_sample.csv` | 50 | 4,667 | 16 KiB |

Stages 1-7 samples share one cohort of `article_id`s (stratified by cluster
category, seed 42), so articles can be traced scraped -> clean -> processed ->
clustered. Train/Test/Val samples are stratified by `label` (20/5/5 per class).
Column schemas are identical to the original files.
