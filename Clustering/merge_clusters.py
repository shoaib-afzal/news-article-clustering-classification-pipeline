"""Name the 20 clusters and merge them into 9 groups (no re-clustering).
Run from the Project folder: python merge_clusters.py
Cluster numbers belong to your current run; re-check names after re-clustering.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

names = {
    0: "Ice Hockey", 1: "British Royals", 2: "Medical Research",
    3: "Christmas, Home & Shopping", 4: "Israel-Gaza War",
    5: "Film, Books & Theatre", 6: "US Democrats & Senate",
    7: "Celebrities & People", 8: "Deaths & Fatal Incidents", 9: "NFL",
    10: "UK Politics", 11: "Russia, Ukraine & Iran",
    12: "Football, Cups & Leagues", 13: "AI, Tech & China",
    14: "Children & Parenting", 15: "Business & Markets",
    16: "Trump Presidency", 17: "Police, ICE & Protests",
    18: "Crime & Arrests", 19: "Reviews & Best Picks",
}

groups = {
    "Sports": [0, 9, 12],
    "Politics": [6, 10, 16],
    "World Conflicts": [4, 11],
    "Business & Money": [15],
    "Entertainment & Royals": [1, 5, 7],
    "Lifestyle & Consumer": [3, 14, 19],
    "Crime & Incidents": [8, 17, 18],
    "Health & Medicine": [2],
    "AI & Technology": [13],
}

df = pd.read_csv("Cluster_Data/cluster_data.csv", low_memory=False)
df["cluster_name"] = df["event_cluster_id"].map(names)
df["cluster_group"] = df["event_cluster_id"].map(
    {i: g for g, ids in groups.items() for i in ids})

for group, ids in groups.items():
    print(f"\n{group}: {(df['cluster_group'] == group).sum():,} articles")
    for i in ids:
        print(f"   {i:>2}  {names[i]}: {(df['event_cluster_id'] == i).sum():,}")

df.to_csv("Cluster_Data/cluster_data_merged.csv", index=False)
print("\nSaved Cluster_Data/cluster_data_merged.csv")

counts = df["cluster_group"].value_counts().sort_values()
fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.barh(counts.index, counts.values, color="#4C72B0")
ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=4)
ax.set_xlim(0, counts.max() * 1.15)
ax.set_xlabel("Articles")
ax.set_title("Articles per merged cluster group")
Path("Cluster_Data/visuals").mkdir(parents=True, exist_ok=True)
fig.savefig("Cluster_Data/visuals/merged_groups.png", dpi=150, bbox_inches="tight")
print("Saved Cluster_Data/visuals/merged_groups.png")
