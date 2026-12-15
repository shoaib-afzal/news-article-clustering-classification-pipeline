# End-to-End News Article Processing, Clustering & Classification Pipeline

An end-to-end applied AI/ML pipeline (per `News_Article_Processing_Clustering_Classification_PRD.docx`)
that collects 60,000 real news articles, cleans and deduplicates them, summarizes every article
with **DistilBART-CNN-12-6 only** (`sshleifer/distilbart-cnn-12-6`, local open-weights — no LLM API
is used for summarization), converts title+summary text into semantic numerical features,
discovers topic clusters with unsupervised learning, assigns human-readable labels to clusters,
and fine-tunes a transformer classifier (`distilbert-base-uncased`) that predicts a news category
from an article's title and summary.

> **Datasets: samples only.** The original datasets (60,000 scraped / 57,057 processed rows,
> 35-76 MB each) and the 256 MB model checkpoints are **not** in this repo — they are
> git-ignored. Small stratified samples with identical schemas are under [`samples/`](samples/README.md)
> (500-row cohort shared across stages 1-7; 200/50/50 per-class train/val/test samples).
> Regenerate them locally from originals with `python3 scripts/make_samples.py`.
> To run the full pipeline, re-scrape (Stage 1) or supply your own CSVs at the
> paths in each stage's `config.json`.

## Project structure (exactly as specified in the PRD, §7.1)

```
root_folder/
├── Scraper_Data/        scrapped_data.csv, summary.json            (Stage 1, completed earlier)
├── Clean_Data/          clean_data.csv, summary.json               (Stage 2)
├── Processed_Data/      processed_data.csv, summary.json           (Stages 3-5)
├── Cluster_Data/        cluster_data.csv, summary.json             (Stages 6-7)
├── Train-Test_Data/     train.csv, test.csv, val.csv, summary.json (Stage 8 preparation)
├── Model_Result/        train.log, test.log, test_report.txt,
│                        checkpoint/ckpkt_00N.pt, best_model.pt     (Stages 8-9)
├── Scraping/            main.py, utils.py, feeds.py, selenium_scraper.py, request_scraper.py, config.json
├── Data_Clean/          main.py, utils.py, config.json
├── Preprocessing/       main.py, summarizer.py, features.py, split.py, config.json
├── Clustering/          main.py, cluster.py, eval_cluster.py, label_cluster.py, utils.py, config.json
├── Model/               main.py, model.py, dataset.py, eval.py, train.py, test.py
└── samples/             *_sample.csv per stage (500-row cohort; schemas = originals) + README.md
```

Visuals: every stage embeds its most relevant chart(s) **inside that stage's existing
`summary.json` / `test_report.txt`** as base64 PNGs (plus the underlying data tables), so the
folder structure above is preserved exactly with no extra visual files:
cleaning funnel + missingness (Stage 2) · summary-length distributions + PCA variance curve
(Stages 3-5) · cluster sizes, silhouette-vs-k curve and PCA scatter map (Stages 6-7) ·
class distribution by split + split proportions (Stage 8 prep) · confusion-matrix heatmap,
per-class F1 and training curves (Stage 9). Stage 1 images (articles per publisher,
missing-field rate) are embedded in `Scraper_Data/summary.json`.

## Pipeline stages

| Stage | Module | Input | Output | Key method |
|---|---|---|---|---|
| 1 Scraping (done) | `Scraping/` | publisher sitemaps (Fundus) | `Scraper_Data/scrapped_data.csv` (60,000), `summary.json` | multi-publisher crawling |
| 2 Cleaning | `Data_Clean/` | `scrapped_data.csv` | `Clean_Data/clean_data.csv`, `summary.json` | validation, dedup by URL/title, normalization, ISO dates, stable `article_id` |
| 3 Summarization | `Preprocessing/summarizer.py` | cleaned title+content | summaries in `processed_data.csv` | **DistilBART-CNN-12-6 only**, ≤5 sentences, CTranslate2-int8 CPU inference |
| 4 Save | `Preprocessing/main.py` | clean + summaries | `Processed_Data/processed_data.csv` | separate raw/clean/processed datasets preserved |
| 5 Features | `Preprocessing/features.py` | title+summary | `pca_001..064` columns | all-MiniLM-L6-v2 embeddings (384d) → PCA-64 |
| 6 Clustering | `Clustering/` | PCA features | `cluster_data.csv` (`cluster_id`) | K-Means sweep + HDBSCAN comparison; silhouette/DB/CH + size checks |
| 7 Labeling | `Clustering/label_cluster.py` | representatives + keywords | `cluster_label` per article | centroid-nearest samples → LLM gateway label, keyword fallback, manual review via `label_overrides` |
| 8 Split + Train | `Preprocessing/split.py`, `Model/` | labeled articles | `Train-Test_Data/*`, `Model_Result/*` | stratified 70/15/15, per-class cap; DistilBERT fine-tune, early stopping |
| 9 Evaluation | `Model/test.py` | held-out test set | `test_report.txt` | accuracy, P/R/F1, confusion matrix, error inspection |

## Setup

```bash
python3 -m venv --system-site-packages .venv   # or use the system python3
pip install pandas numpy scikit-learn matplotlib transformers torch sentence-transformers
pip install ctranslate2   # optional CPU accelerator for Stage 3 (same DistilBART weights; PyTorch fallback is automatic)
```

- **Summarization needs no API keys**: DistilBART-CNN-12-6 weights are downloaded from Hugging
  Face once and converted to a local CTranslate2 cache (`~/.cache/news_pipeline/distilbart-ct2-int8`).
- **Optional cluster-label LLM**: Stage 7 reads `CUSTOM_LLM_BASE_URL`, `CUSTOM_LLM_MODEL`,
  `CUSTOM_LLM_API_KEY` from `.env` (see `.env.example`). Keys are never written to outputs.
  If the gateway is unavailable, deterministic keyword labels are generated and can be
  corrected manually in `Clustering/config.json` → `label_overrides`.
- All parameters live in each stage's `config.json` (for `Model/`, in `Model/model.py`
  `MODEL_CONFIG`, recorded verbatim in `Model_Result/train.log`/`test_report.txt`).
  Random seeds are fixed (42) for reproducible splits, PCA, clustering and training.

## Running the pipeline (each stage is independently runnable)

```bash
python Scraping/main.py            # Stage 1 (already completed for this submission)
python Data_Clean/main.py          # Stage 2  -> Clean_Data/
python Preprocessing/main.py       # Stages 3-5 -> Processed_Data/   (resumable; very slow on CPU, see below)
python Clustering/main.py          # Stages 6-7 -> Cluster_Data/     (--compare-only for the k sweep only)
python Preprocessing/split.py      # Stage 8 prep -> Train-Test_Data/
python Model/main.py               # Stages 8-9 -> Model_Result/     (train | test subcommands also available)
```

Single-article prediction after training:

```bash
python -c "import sys; sys.path.insert(0,'Model'); from test import predict_one; \
print(predict_one('Markets rally after rate decision', 'Stocks rose after the central bank held rates steady.'))"
```

## Design decisions & limitations (honest notes)

- **Content length**: the scraped `content` field is a ~200-character lead snippet per article,
  so summaries are necessarily short (generation capped at 24 tokens). DistilBART was trained on
  long news articles; on truncated leads it occasionally paraphrases loosely. Summaries are
  constrained to ≤5 complete sentences and counted in `Processed_Data/summary.json`.
- **Features**: semantic MiniLM embeddings + PCA-64 were chosen over TF-IDF because the PRD asks
  for meaning-preserving representations; TF-IDF is retained for cluster keyword extraction.
- **Clustering**: K-Means is final (assigns every article); HDBSCAN is compared on a sample and
  its noise fraction reported. Final k is chosen by silhouette subject to cluster-size
  constraints, then verified by inspecting top terms/representatives and overriding labels
  in `Clustering/config.json` if needed.
- **CPU cost**: on a CPU-only laptop (i5-8365U, 8 threads) Stage 3 takes ≈4.8 docs/s
  (≈3.5–4 h for 58.6k articles) and one DistilBERT epoch over ≈20k rows takes ≈1.5 h.
  The per-class cap in the split (`max_per_class_total`) balances classes and keeps training
  feasible; raise it if a GPU is available.
- **Labels are discovered, not ground truth**: classifier accuracy measures consistency with
  the clustered topic structure (see `Model_Result/test_report.txt` error analysis).

## Results

After training completes, the following metrics are obtained on the held-out test set:

| Metric | Value |
|--------|-------|
| Accuracy | 0.7227 |
| Macro Precision | 0.7257 |
| Macro Recall | 0.7227 |
| Macro F1 | 0.7235 |
| Weighted F1 | 0.7236 |

Per-class F1-scores:
- Sports: 0.8341
- Crime & Courts: 0.8071
- World Conflicts & Diplomacy: 0.7539
- Health & Medicine: 0.7155
- Business & Money: 0.7095
- AI & Technology: 0.7078
- Politics: 0.7012
- Entertainment, Culture & Royals: 0.6854
- Weather & Incidents: 0.6627
- Lifestyle & Consumer: 0.6581

Most confused pairs (true → predicted):
1. Entertainment, Culture & Royals → Lifestyle & Consumer: 43
2. Business & Money → AI & Technology: 41
3. World Conflicts & Diplomacy → Politics: 38
4. Lifestyle & Consumer → Entertainment, Culture & Royals: 34
5. Politics → World Conflicts & Diplomacy: 34

Training history (best checkpoint, epoch 3):
- Epoch 1: train_loss=1.1474, val_acc=0.6987, val_macroF1=0.6966
- Epoch 2: train_loss=0.5790, val_acc=0.7165, val_macroF1=0.7152
- Epoch 3: train_loss=0.1851, val_acc=0.7197, val_macroF1=0.7200

Final test evaluation: accuracy=0.7227, macro_f1=0.7235

Artifacts generated:
- `Model_Result/best_model.pt` (epoch 3 checkpoint)
- `Model_Result/checkpoint/ckpkt_001.pt`, `ckpkt_002.pt`, `ckpkt_003.pt`
- `Model_Result/train.log`, `test.log`, `test_report.txt` (with embedded confusion matrix heatmap, per-class F1 bars, and training curves as base64 PNGs)
