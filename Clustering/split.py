"""
Preprocessing/split.py  (Stage 8 preparation: Train/Validation/Test split)
===========================================================================
Reads Cluster_Data/cluster_data.csv (articles with human-readable cluster
labels), excludes unassigned/noise rows and classes below the minimum
size, caps each class at a maximum total (class balancing for CPU
training efficiency, documented in the summary), and writes a stratified
70/15/15 split to Train-Test_Data/{train,val,test}.csv plus
Train-Test_Data/summary.json (statistics + embedded visuals).

Run:  python Preprocessing/split.py
(typically executed after Clustering, before Model training)
"""

import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NOISE_LABELS = {"", "unassigned_noise", "noise", "unassigned", "-1", "nan", "None", "Other"}
OUTPUT_COLUMNS = ["article_id", "title", "summary", "source", "origin", "time", "cluster_id", "label"]


def load_config():
    with open(Path(__file__).resolve().parent / "config.json", encoding="utf-8") as f:
        return json.load(f)


def resolve(rel):
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def fig_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def visual_class_distribution(per_class: dict):
    labels = list(per_class.keys())
    train = [per_class[l]["train"] for l in labels]
    val = [per_class[l]["val"] for l in labels]
    test = [per_class[l]["test"] for l in labels]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = range(len(labels))
    w = 0.27
    ax.bar([i - w for i in x], train, width=w, label="train")
    ax.bar(x, val, width=w, label="val")
    ax.bar([i + w for i in x], test, width=w, label="test")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Articles")
    ax.set_title("Class distribution across train / val / test splits")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    total = sum(train) + sum(val) + sum(test)
    fig2, ax2 = plt.subplots(figsize=(5.2, 4.2))
    ax2.pie([sum(train), sum(val), sum(test)], labels=["train", "val", "test"],
            autopct=lambda p: f"{p:.1f}%\n({int(round(p*total/100)):,})", startangle=90)
    ax2.set_title("Split proportions")
    return [
        {
            "title": "Class distribution by split",
            "description": "Grouped bars showing how many articles of each cluster-label class fall into train, validation and test sets (stratified split preserves class proportions).",
            "format": "png;base64",
            "image_png_base64": fig_b64(fig),
            "data": per_class,
        },
        {
            "title": "Train/val/test proportions",
            "description": "Donut-style pie of the final split sizes.",
            "format": "png;base64",
            "image_png_base64": fig_b64(fig2),
            "data": {"train": sum(train), "val": sum(val), "test": sum(test)},
        },
    ]


def main():
    cfg = load_config()["split"]
    cluster_path = resolve(cfg["cluster_csv"])
    out_dir = resolve(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))

    df = pd.read_csv(cluster_path, low_memory=False).fillna("")
    total_input = len(df)
    df["label"] = df["category"].astype(str).str.strip()
    df["cluster_id"] = df["event_cluster_id"]
    usable = df[~df["label"].isin(NOISE_LABELS)].copy()
    excluded_noise = int(total_input - len(usable))

    counts = usable["label"].value_counts()
    min_total = int(cfg.get("min_class_total", 150))
    too_small = counts[counts < min_total].index.tolist()
    usable = usable[~usable["label"].isin(too_small)].copy()
    counts_after_exclusion = usable["label"].value_counts()

    # Class balancing: undersample every larger category down to the size of
    # the smallest category (config balancing=undersample_to_min_class), so
    # all categories are exactly equal. Excess rows are deleted from the
    # split datasets only; the full clustered dataset in Cluster_Data/ is
    # preserved unchanged. Deterministic seeded shuffle + head(n) sampling.
    balancing = str(cfg.get("balancing", "undersample_to_min_class"))
    if balancing == "undersample_to_min_class":
        balance_target = int(counts_after_exclusion.min())
    else:
        balance_target = int(cfg.get("max_per_class_total", 2000))
    usable = usable.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    capped = usable.groupby("label", group_keys=False).head(balance_target)
    capped_rows_removed_by_cap = int(len(usable) - len(capped))
    removed_per_class = {
        str(label): int(counts_after_exclusion[label] - min(int(counts_after_exclusion[label]), balance_target))
        for label in counts_after_exclusion.index
    }

    train_ratio = float(cfg.get("train_ratio", 0.7))
    val_ratio = float(cfg.get("val_ratio", 0.15))
    test_ratio = float(cfg.get("test_ratio", 0.15))
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-9
    train_df, rest_df = train_test_split(
        capped, train_size=train_ratio, random_state=seed, stratify=capped["label"])
    val_df, test_df = train_test_split(
        rest_df, train_size=val_ratio / (val_ratio + test_ratio), random_state=seed, stratify=rest_df["label"])

    splits = {"train": train_df, "val": val_df, "test": test_df}
    per_class = {}
    for label in sorted(capped["label"].unique()):
        per_class[label] = {
            split: int((d["label"] == label).sum()) for split, d in splits.items()
        }
        per_class[label]["total"] = int(sum(per_class[label].values()))

    for name, d in splits.items():
        path = out_dir / f"{name}.csv"
        d.sort_values(["label", "article_id"])[OUTPUT_COLUMNS].to_csv(path, index=False, encoding="utf-8")
        print(f"[split] {name}: {len(d):,} -> {path}")

    summary = {
        "stage": "Stage 8 preparation: Train/Validation/Test split",
        "input_file": cfg["cluster_csv"],
        "input_records": int(total_input),
        "excluded_unassigned_noise": excluded_noise,
        "excluded_classes_below_min_total": {str(c): int(counts[c]) for c in too_small},
        "class_counts_before_balancing": {str(k): int(v) for k, v in counts_after_exclusion.items()},
        "balancing": balancing,
        "balance_target_per_class": int(balance_target),
        "rows_deleted_by_balancing_per_class": removed_per_class,
        "rows_deleted_by_balancing_total": int(capped_rows_removed_by_cap),
        "rows_removed_by_per_class_cap": capped_rows_removed_by_cap,
        "note": f"Balancing deletes excess rows only from these split files; all {total_input:,} clustered articles remain preserved in Cluster_Data/cluster_data.csv.",
        "split_records": {name: int(len(d)) for name, d in splits.items()},
        "classes_in_splits": int(capped["label"].nunique()),
        "class_distribution": per_class,
        "config": cfg,
        "method": (
            "Excluded noise/unassigned rows and classes with fewer than min_class_total articles; "
            "balanced classes by undersampling every category down to the smallest category size "
            "(balance_target_per_class, seeded deterministic deletion of the excess rows from the "
            "split files only) so all categories are exactly equal; then a stratified split by label "
            "with fixed seed so the same configuration reproduces the same splits. "
            "Model input is title+summary; target is the directly assigned category (Other excluded)."
        ),
        "visuals": visual_class_distribution(per_class),
    }
    chart_dir = out_dir / "visuals"
    chart_dir.mkdir(exist_ok=True)
    for name, visual in zip(["class_distribution", "split_proportions"], summary["visuals"]):
        (chart_dir / f"{name}.png").write_bytes(base64.b64decode(visual["image_png_base64"]))
    print(f"[split] wrote charts -> {chart_dir}")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[split] wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
