"""
Part 6: Tracker Ecosystem Analysis
ENGR-UH 4323 Web Privacy Project

Constructs a bipartite graph of websites <-> tracking domains, then analyzes:
  - Tracker concentration (are a few trackers dominant?)
  - Co-occurrence of trackers across sites
  - Clusters of sites with similar tracking configurations

Methodology:
  1. Build a site x tracker binary matrix from http_requests
     (using the same fast vectorized EasyList/EasyPrivacy matching as Part 5)
  2. Compute tracker prevalence (how many sites each tracker appears on)
  3. Compute tracker co-occurrence (how often two trackers appear together)
  4. Cluster sites by tracking profile using hierarchical clustering
  5. Visualize with heatmap + dendrogram and tracker prevalence bar chart

Outputs (./results/):
  - ecosystem_tracker_prevalence.csv
  - ecosystem_site_tracker_matrix.csv
  - ecosystem_tracker_cooccurrence.csv
  - ecosystem_site_clusters.csv
  - ecosystem_tracker_prevalence.png
  - ecosystem_cooccurrence_heatmap.png
  - ecosystem_site_cluster_heatmap.png
"""

import re
import sqlite3
import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from urllib.parse import urlparse

import tldextract
from adblockparser import AdblockRule
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

 
# Config
 

DB_PATH    = "./datadir_custom/crawl-data.sqlite"
OUTPUT_DIR = Path("./results")
FILTER_DIR = Path("./filter_lists")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_SITES_FOR_TRACKER = 2   # drop trackers seen on fewer than this many sites
TOP_N_TRACKERS        = 30  # for heatmaps
CHUNK_SIZE            = 300 # patterns per compiled regex chunk

 
# Step 1: Build vectorized matcher (same approach as Part 5)
 

def extract_patterns(list_names: list) -> list:
    """
    Parse filter list files using AdblockRule and extract URL regex patterns.
    Skips comments, element-hiding rules, exception rules, and option-heavy rules.
    """
    patterns = []
    for name in list_names:
        path = FILTER_DIR / f"{name}.txt"
        if not path.exists():
            print(f"  ⚠  Missing {path} — run Part 5 first to download lists")
            continue
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        print(f"  Parsing {name}: {len(lines):,} lines …", flush=True)
        for line in lines:
            line = line.strip()
            if not line or line.startswith("!"):
                continue
            if "##" in line or "#@#" in line:
                continue
            if line.startswith("@@"):
                continue
            try:
                rule = AdblockRule(line)
                if rule.regex:
                    opts = rule.options if hasattr(rule, "options") else {}
                    other_opts = {k for k in opts if k not in ("third-party", "~third-party")}
                    if not other_opts:
                        patterns.append(rule.regex)
            except Exception:
                continue
    print(f"  → {len(patterns):,} URL patterns extracted")
    return patterns


def compile_chunks(patterns: list) -> list:
    """Compile patterns into chunks of CHUNK_SIZE joined regex objects."""
    print(f"  Compiling {len(patterns):,} patterns in chunks of {CHUNK_SIZE} …",
          flush=True)
    t0 = time.time()
    chunks = []
    for i in range(0, len(patterns), CHUNK_SIZE):
        batch = patterns[i:i + CHUNK_SIZE]
        try:
            chunks.append(re.compile("|".join(batch), re.IGNORECASE))
        except re.error:
            for pat in batch:
                try:
                    chunks.append(re.compile(pat, re.IGNORECASE))
                except re.error:
                    pass
    print(f"  → {len(chunks):,} compiled chunks  ({time.time()-t0:.1f}s)")
    return chunks


def classify_vectorized(df: pd.DataFrame, chunks: list,
                         label: str = "") -> pd.DataFrame:
    """Vectorized URL matching — no row-by-row loop."""
    print(f"\n  Classifying [{label}] — {len(df):,} rows, {len(chunks)} chunks …",
          flush=True)
    t0 = time.time()
    urls = df["request_url"].astype(str)
    matched = pd.Series(False, index=df.index)
    for i, chunk in enumerate(chunks):
        if i % 50 == 0:
            print(f"    chunk {i+1}/{len(chunks)} …", flush=True)
        try:
            matched |= urls.str.contains(chunk, na=False, regex=True)
        except Exception:
            pass
    df = df.copy()
    df["is_tracking"] = matched
    print(f"  → {matched.sum():,} tracking rows flagged  ({time.time()-t0:.1f}s)")
    return df

 
# Step 2: Domain helpers
 

def get_reg_domain(url: str) -> str:
    try:
        ext = tldextract.extract(str(url))
        return ext.registered_domain or ""
    except Exception:
        return ""

 
# Step 3: Load HTTP requests
 

def load_http_requests(conn: sqlite3.Connection) -> pd.DataFrame:
    print("\n  Loading http_requests …")
    query = """
        SELECT
            hr.visit_id,
            hr.url          AS request_url,
            sv.site_url,
            sv.site_rank
        FROM http_requests hr
        JOIN site_visits sv ON hr.visit_id = sv.visit_id
    """
    df = pd.read_sql_query(query, conn)
    print(f"  → {len(df):,} rows loaded")

    df["site_reg_domain"]    = df["site_url"].apply(get_reg_domain)
    df["request_reg_domain"] = df["request_url"].apply(get_reg_domain)
    df["is_third_party"] = (
        (df["request_reg_domain"] != df["site_reg_domain"]) &
        df["request_reg_domain"].ne("") &
        df["site_reg_domain"].ne("")
    )
    return df

 
# Step 4: Build site × tracker binary matrix
 

def build_site_tracker_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rows = crawled sites, Cols = third-party tracking domains.
    Values = 1 if tracker seen on site, 0 otherwise.
    """
    tracking_3p = df[df["is_tracking"] & df["is_third_party"]].copy()

    pivot = (
        tracking_3p
        .groupby(["site_reg_domain", "request_reg_domain"])
        .size()
        .unstack(fill_value=0)
    )
    binary = (pivot > 0).astype(int)

    # Drop trackers seen on fewer than MIN_SITES_FOR_TRACKER sites
    tracker_counts = binary.sum(axis=0)
    binary = binary.loc[:, tracker_counts >= MIN_SITES_FOR_TRACKER]

    print(f"\n  Site × tracker matrix: {binary.shape[0]} sites × {binary.shape[1]} trackers")
    return binary

 
# Step 5: Tracker prevalence
 

def compute_tracker_prevalence(binary: pd.DataFrame, total_sites: int) -> pd.DataFrame:
    prevalence = (
        binary.sum(axis=0)
        .reset_index()
        .rename(columns={"request_reg_domain": "tracker", 0: "site_count"})
        .sort_values("site_count", ascending=False)
        .reset_index(drop=True)
    )
    prevalence["pct_of_sites"] = (100 * prevalence["site_count"] / total_sites).round(1)
    return prevalence

 
# Step 6: Tracker co-occurrence
 

def compute_cooccurrence(binary: pd.DataFrame,
                          top_n: int = TOP_N_TRACKERS) -> pd.DataFrame:
    top_trackers = binary.sum(axis=0).nlargest(top_n).index
    sub = binary[top_trackers]
    cooc = pd.DataFrame(
        sub.values.T @ sub.values,
        index=top_trackers,
        columns=top_trackers,
    )
    return cooc

 
# Step 7: Site clustering
 

def cluster_sites(binary: pd.DataFrame, n_clusters: int = 5) -> pd.Series:
    """Hierarchical clustering using Jaccard distance on binary tracker vectors."""
    if binary.shape[0] < 2:
        return pd.Series(dtype=int)
    dist_matrix = pdist(binary.values, metric="jaccard")
    Z = linkage(dist_matrix, method="ward")
    labels = fcluster(Z, t=n_clusters, criterion="maxclust")
    return pd.Series(labels, index=binary.index, name="cluster")

 
# Step 8: Plots
 

def plot_tracker_prevalence(prevalence: pd.DataFrame, top_n: int = 25) -> None:
    top = prevalence.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top["tracker"][::-1], top["site_count"][::-1], color="steelblue")
    ax.set_xlabel("Number of sites")
    ax.set_title(f"Top {top_n} Tracking Domains by Site Prevalence")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    for bar, pct in zip(bars, top["pct_of_sites"][::-1]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{pct}%", va="center", fontsize=8)
    plt.tight_layout()
    out = OUTPUT_DIR / "ecosystem_tracker_prevalence.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"     {out}")


def plot_cooccurrence_heatmap(cooc: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cooc, ax=ax, cmap="YlOrRd",
        xticklabels=True, yticklabels=True,
        linewidths=0.3, linecolor="white",
    )
    ax.set_title("Tracker Co-occurrence (number of shared sites)")
    plt.xticks(fontsize=7, rotation=45, ha="right")
    plt.yticks(fontsize=7, rotation=0)
    plt.tight_layout()
    out = OUTPUT_DIR / "ecosystem_cooccurrence_heatmap.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"     {out}")


def plot_site_cluster_heatmap(binary: pd.DataFrame, clusters: pd.Series,
                               top_n: int = TOP_N_TRACKERS) -> None:
    if clusters.empty:
        return
    top_trackers = binary.sum(axis=0).nlargest(top_n).index
    sub = binary[top_trackers].copy()
    sub["cluster"] = clusters
    sub = sub.sort_values("cluster")
    cluster_col = sub.pop("cluster")

    fig, ax = plt.subplots(figsize=(16, 10))
    sns.heatmap(sub, ax=ax, cmap="Blues",
                xticklabels=True, yticklabels=True,
                linewidths=0, cbar=False)
    ax.set_title("Site × Tracker Matrix (sorted by cluster)")
    ax.set_xlabel("Tracker domain")
    ax.set_ylabel("Site")
    plt.xticks(fontsize=7, rotation=45, ha="right")
    plt.yticks(fontsize=6)

    boundaries = [0]
    prev = cluster_col.iloc[0]
    for i, c in enumerate(cluster_col):
        if c != prev:
            boundaries.append(i)
            prev = c
    boundaries.append(len(sub))
    for b in boundaries[1:-1]:
        ax.axhline(b, color="red", linewidth=1.5)

    plt.tight_layout()
    out = OUTPUT_DIR / "ecosystem_site_cluster_heatmap.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"     {out}")

 
# Step 9: Print ecosystem summary
 

def print_ecosystem_summary(prevalence: pd.DataFrame,
                             cooc: pd.DataFrame,
                             clusters: pd.Series,
                             binary: pd.DataFrame,
                             total_sites: int) -> None:
    print(f"\n{'='*60}")
    print("  TRACKER ECOSYSTEM SUMMARY")
    print(f"{'='*60}")
    print(f"  Total sites crawled              : {total_sites}")
    print(f"  Sites with ≥1 3rd-party tracker  : {binary.shape[0]}")
    print(f"  Unique tracking domains          : {len(prevalence)}")

    top5 = prevalence.head(5)
    print(f"\n  Top 5 trackers and their reach:")
    print(f"  {'Tracker':<35} {'Sites':>6} {'%':>6}")
    print(f"  {'─'*35} {'─'*6} {'─'*6}")
    for _, row in top5.iterrows():
        print(f"  {row['tracker']:<35} {int(row['site_count']):>6} {row['pct_of_sites']:>5.1f}%")

    print(f"\n  Trackers on exactly 1 site   : {(prevalence['site_count'] == 1).sum()}")
    print(f"  Trackers on 10+ sites        : {(prevalence['site_count'] >= 10).sum()}")
    print(f"  Trackers on 50+ sites        : {(prevalence['site_count'] >= 50).sum()}")

    if not clusters.empty:
        print(f"\n  Site clusters (hierarchical, Jaccard distance):")
        for cid, count in clusters.value_counts().sort_index().items():
            cluster_sites = clusters[clusters == cid].index
            cluster_vec = binary.loc[cluster_sites].sum(axis=0)
            top_tracker = cluster_vec.idxmax() if not cluster_vec.empty else "—"
            print(f"    Cluster {cid}: {count:>3} sites  (dominant tracker: {top_tracker})")

 
# Main
 

def main():
    print(f"\n{'='*60}")
    print("  Part 6: Tracker Ecosystem Analysis")
    print(f"{'='*60}")

    # Build vectorized matcher
    print(f"\n{'─'*60}")
    print("  Building filter patterns (EasyList + EasyPrivacy) …")
    patterns = extract_patterns(["easylist", "easyprivacy"])
    chunks   = compile_chunks(patterns)

    # Load data
    print(f"\n{'─'*60}")
    conn = sqlite3.connect(DB_PATH)
    total_sites = pd.read_sql_query(
        "SELECT COUNT(DISTINCT site_rank) AS n FROM site_visits", conn
    )["n"].iloc[0]
    print(f"  Total sites: {total_sites}")

    df = load_http_requests(conn)
    conn.close()

    # Classify
    df = classify_vectorized(df, chunks, label="EasyList + EasyPrivacy")

    # Build matrix
    binary = build_site_tracker_matrix(df)
    if binary.empty:
        print("  ⚠  No tracking data found.")
        return

    # Analysis
    prevalence = compute_tracker_prevalence(binary, total_sites)
    cooc       = compute_cooccurrence(binary, top_n=min(TOP_N_TRACKERS, binary.shape[1]))
    clusters   = cluster_sites(binary)

    print_ecosystem_summary(prevalence, cooc, clusters, binary, total_sites)

    # Plots
    print(f"\n{'─'*60}")
    print("  Generating plots …")
    plot_tracker_prevalence(prevalence, top_n=min(25, len(prevalence)))
    plot_cooccurrence_heatmap(cooc)
    plot_site_cluster_heatmap(binary, clusters)

    # Save CSVs
    print(f"\n{'─'*60}")
    print("  Saving CSV outputs …")

    files = {
        "ecosystem_tracker_prevalence.csv":   prevalence,
        "ecosystem_site_tracker_matrix.csv":  binary,
        "ecosystem_tracker_cooccurrence.csv": cooc,
    }
    for fname, frame in files.items():
        out = OUTPUT_DIR / fname
        frame.to_csv(out)
        print(f"     {out}")

    if not clusters.empty:
        out = OUTPUT_DIR / "ecosystem_site_clusters.csv"
        clusters.reset_index().rename(
            columns={"site_reg_domain": "site", "cluster": "cluster"}
        ).to_csv(out, index=False)
        print(f"     {out}")

    print(f"\n{'='*60}")
    print("  Done! Results saved to ./results/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()