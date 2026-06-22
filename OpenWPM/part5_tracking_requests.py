"""
Part 5: Tracking Requests Analysis
ENGR-UH 4323 Web Privacy Project

Uses EasyList + EasyPrivacy + regional lists to detect tracking requests.
adblockparser is still used to PARSE the filter rules (extracting the URL
patterns from each rule), but matching is done via pandas vectorized

Outputs (all saved to ./results/):
  - tracking_summary.csv
  - tracking_per_site_baseline.csv
  - tracking_per_site_regional.csv
  - top_trackers_baseline.csv
  - top_trackers_regional.csv
  - regional_only_detections.csv
  - tracking_raw_baseline.csv
  - tracking_raw_regional.csv
"""

import re
import sqlite3
import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import requests as req_lib
import pandas as pd
from pathlib import Path
from urllib.parse import urlparse

import tldextract
from adblockparser import AdblockRule

 
# Config
 

DB_PATH    = "./datadir_custom/crawl-data.sqlite"
OUTPUT_DIR = Path("./results")
FILTER_DIR = Path("./filter_lists")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FILTER_DIR.mkdir(parents=True, exist_ok=True)

FILTER_LISTS = {
    "easylist":            "https://easylist.to/easylist/easylist.txt",
    "easyprivacy":         "https://easylist.to/easylist/easyprivacy.txt",
    "easylist_portuguese": "https://easylist-downloads.adblockplus.org/easylistportuguese.txt",
    "easylist_spanish":    "https://easylist-downloads.adblockplus.org/easylistspanish.txt",
    "easylist_italian":    "https://easylist-downloads.adblockplus.org/easylistitaly.txt",
}


CHUNK_SIZE = 300

 
# Step 1: Download filter lists
 

def download_filter_lists() -> None:
    print(f"\n{'='*60}")
    print("  Downloading filter lists")
    print(f"{'='*60}")
    for name, url in FILTER_LISTS.items():
        path = FILTER_DIR / f"{name}.txt"
        if path.exists() and path.stat().st_size > 1000:
            print(f"     {name} (cached)")
            continue
        print(f"  ↓  Downloading {name} …", end=" ", flush=True)
        try:
            resp = req_lib.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            path.write_text(resp.text, encoding="utf-8", errors="ignore")
            print(f"done  ({len(resp.text) // 1024} KB)")
        except Exception as exc:
            print(f"FAILED: {exc}")

 
# Step 2: Parse filter rules → extract URL regex patterns
 

def extract_patterns(list_names: list) -> list:
    """
    Uses adblockparser's AdblockRule to parse each filter line and extract
    its compiled regex pattern string. We skip:
      - comment lines (start with !)
      - element-hiding rules (contain ##)
      - exception rules (start with @@)
      - rules with options other than third-party (too complex to vectorize)
    Returns a list of raw regex pattern strings.
    """
    patterns = []
    skipped = 0

    for name in list_names:
        path = FILTER_DIR / f"{name}.txt"
        if not path.exists():
            print(f"  ⚠  Skipping missing list: {path}")
            continue
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        print(f"  Parsing {name}: {len(lines):,} lines …", flush=True)

        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("!"):
                continue   # comment
            if "##" in line or "#@#" in line:
                continue   # element hiding
            if line.startswith("@@"):
                continue   # exception/whitelist rule

            try:
                rule = AdblockRule(line)
                if rule.regex:
                    # Only keep if no options OR only third-party option
                    opts = rule.options if hasattr(rule, "options") else {}
                    other_opts = {k for k in opts if k not in ("third-party", "~third-party")}
                    if not other_opts:
                        patterns.append(rule.regex)
            except Exception:
                skipped += 1
                continue

    print(f"  → {len(patterns):,} URL patterns extracted  ({skipped:,} skipped)")
    return patterns


def compile_chunks(patterns: list) -> list:
    """
    Splits patterns into chunks of CHUNK_SIZE and compiles each chunk
    into one combined regex using | (OR). Returns list of compiled regexes.
    """
    print(f"  Compiling {len(patterns):,} patterns in chunks of {CHUNK_SIZE} …",
          flush=True)
    t0 = time.time()
    chunks = []
    for i in range(0, len(patterns), CHUNK_SIZE):
        batch = patterns[i:i + CHUNK_SIZE]
        try:
            combined = re.compile("|".join(batch), re.IGNORECASE)
            chunks.append(combined)
        except re.error:
            # If a chunk still fails, split it further
            for pat in batch:
                try:
                    chunks.append(re.compile(pat, re.IGNORECASE))
                except re.error:
                    pass
    print(f"  → {len(chunks):,} compiled chunks  ({time.time()-t0:.1f}s)")
    return chunks

 
# Step 3: Domain helpers
 

def get_netloc(url: str) -> str:
    try:
        return urlparse(str(url)).netloc.replace("www.", "").strip()
    except Exception:
        return ""

def get_reg_domain(url: str) -> str:
    try:
        ext = tldextract.extract(str(url))
        return ext.registered_domain or ""
    except Exception:
        return ""

 
# Step 4: Load HTTP requests
 

def load_http_requests(conn: sqlite3.Connection) -> pd.DataFrame:
    print("\n  Querying http_requests …")
    query = """
        SELECT
            hr.visit_id,
            hr.url          AS request_url,
            hr.top_level_url,
            sv.site_url,
            sv.site_rank
        FROM http_requests hr
        JOIN site_visits sv ON hr.visit_id = sv.visit_id
    """
    df = pd.read_sql_query(query, conn)
    print(f"  → {len(df):,} HTTP request rows loaded")

    df["site_reg_domain"]    = df["site_url"].apply(get_reg_domain)
    df["site_domain"]        = df["site_url"].apply(get_netloc)
    df["request_reg_domain"] = df["request_url"].apply(get_reg_domain)
    df["request_domain"]     = df["request_url"].apply(get_netloc)

    df["is_third_party"] = (
        (df["request_reg_domain"] != df["site_reg_domain"]) &
        df["request_reg_domain"].ne("") &
        df["site_reg_domain"].ne("")
    )
    return df

 
# Step 5: Vectorized classification
 

def classify_requests(df: pd.DataFrame, chunks: list,
                      label: str = "") -> pd.DataFrame:
    """
    Matches all URLs at once using pandas str.contains() per chunk.
    This is vectorized (C-speed) — no Python loop over rows.
    """
    print(f"\n  Classifying [{label}] — {len(df):,} rows, {len(chunks)} chunks …",
          flush=True)
    t0 = time.time()

    urls = df["request_url"].astype(str)
    matched = pd.Series(False, index=df.index)

    for i, chunk in enumerate(chunks):
        if i % 50 == 0:
            print(f"    chunk {i+1}/{len(chunks)} …", flush=True)
        try:
            matched |= urls.str.contains(chunk, na=False)
        except Exception:
            pass

    df = df.copy()
    df["is_tracking"] = matched
    elapsed = time.time() - t0
    print(f"  → {matched.sum():,} tracking rows flagged  ({elapsed:.1f}s)")
    return df

 
# Step 6: Compute metrics
 

def compute_metrics(df: pd.DataFrame, label: str, total_sites: int) -> dict:
    tracking = df[df["is_tracking"]].copy()

    sites_any = tracking["site_reg_domain"].nunique()
    sites_1p  = tracking[~tracking["is_third_party"]]["site_reg_domain"].nunique()
    sites_3p  = tracking[ tracking["is_third_party"]]["site_reg_domain"].nunique()

    pct_any = 100 * sites_any / total_sites if total_sites else 0
    pct_1p  = 100 * sites_1p  / total_sites if total_sites else 0
    pct_3p  = 100 * sites_3p  / total_sites if total_sites else 0

    trackers_per_site = (
        tracking[tracking["is_third_party"]]
        .groupby("site_reg_domain")["request_reg_domain"]
        .nunique()
    )
    if trackers_per_site.empty:
        dist = pd.Series({"count": 0, "mean": 0.0, "min": 0,
                          "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0})
    else:
        dist = trackers_per_site.describe()

    top_raw = (
        tracking[tracking["is_third_party"]]["request_reg_domain"]
        .value_counts().head(20).reset_index()
    )
    top_raw.columns = ["tracking_domain", "request_count"]

    tracker_site_counts = (
        tracking[tracking["is_third_party"]]
        .groupby("request_reg_domain")["site_reg_domain"]
        .nunique().reset_index()
        .rename(columns={"request_reg_domain": "tracking_domain",
                         "site_reg_domain": "sites_seen_on"})
    )
    top_trackers = top_raw.merge(tracker_site_counts, on="tracking_domain", how="left")
    top_trackers["sites_seen_on"] = top_trackers["sites_seen_on"].fillna(0).astype(int)

    per_site_records = []
    for site, group in tracking.groupby("site_reg_domain"):
        per_site_records.append({
            "site_reg_domain":         site,
            "total_tracking_requests": len(group),
            "tracking_domains_3p":     group.loc[
                group["is_third_party"], "request_reg_domain"].nunique(),
            "has_first_party": (~group["is_third_party"]).any(),
            "has_third_party":  group["is_third_party"].any(),
        })
    per_site = (
        pd.DataFrame(per_site_records)
        .sort_values("total_tracking_requests", ascending=False)
        .reset_index(drop=True)
    )

    print(f"\n{'='*60}")
    print(f"  RESULTS  —  {label}")
    print(f"{'='*60}")
    print(f"  Total crawled sites            : {total_sites}")
    print(f"  Sites with ANY tracking        : {sites_any:>4}  ({pct_any:.1f}%)")
    print(f"  Sites with 1st-party tracking  : {sites_1p:>4}  ({pct_1p:.1f}%)")
    print(f"  Sites with 3rd-party tracking  : {sites_3p:>4}  ({pct_3p:.1f}%)")
    print(f"\n  3rd-party tracking domains per site:")
    print(f"    count  : {int(dist['count'])}")
    print(f"    mean   : {float(dist['mean']):.1f}")
    print(f"    min    : {int(dist['min'])}")
    print(f"    25%    : {float(dist['25%']):.1f}")
    print(f"    median : {float(dist['50%']):.1f}")
    print(f"    75%    : {float(dist['75%']):.1f}")
    print(f"    max    : {int(dist['max'])}")
    print(f"\n  Top 10 tracking domains:")
    print(f"  {'Domain':<35} {'Requests':>9} {'Sites':>7}")
    print(f"  {'─'*35} {'─'*9} {'─'*7}")
    for _, row in top_trackers.head(10).iterrows():
        print(f"  {row['tracking_domain']:<35} "
              f"{int(row['request_count']):>9,} "
              f"{int(row['sites_seen_on']):>7}")

    return {
        "label":              label,
        "total_sites":        total_sites,
        "sites_any":          sites_any,
        "pct_any":            round(pct_any, 1),
        "sites_1p":           sites_1p,
        "pct_1p":             round(pct_1p, 1),
        "sites_3p":           sites_3p,
        "pct_3p":             round(pct_3p, 1),
        "mean_trackers_site": round(float(dist["mean"]), 2),
        "median_trackers":    round(float(dist["50%"]), 1),
        "max_trackers":       int(dist["max"]),
        "top_trackers_df":    top_trackers,
        "per_site_df":        per_site,
        "tracking_df":        tracking,
    }

 
# Step 7: Compare and save
 

def compare_and_save(metrics_base: dict, metrics_reg: dict) -> None:
    print(f"\n{'='*60}")
    print("  COMPARISON  —  Baseline vs. +Regional Lists")
    print(f"{'='*60}")
    print(f"  {'Metric':<42} {'Baseline':>10} {'+ Regional':>10}")
    print(f"  {'─'*42} {'─'*10} {'─'*10}")

    comparison_rows = [
        ("Sites w/ any tracking (%)",
            metrics_base["pct_any"],            metrics_reg["pct_any"]),
        ("Sites w/ 1st-party tracking (%)",
            metrics_base["pct_1p"],             metrics_reg["pct_1p"]),
        ("Sites w/ 3rd-party tracking (%)",
            metrics_base["pct_3p"],             metrics_reg["pct_3p"]),
        ("Mean tracking domains/site",
            metrics_base["mean_trackers_site"], metrics_reg["mean_trackers_site"]),
        ("Median tracking domains/site",
            metrics_base["median_trackers"],    metrics_reg["median_trackers"]),
        ("Max tracking domains/site",
            metrics_base["max_trackers"],       metrics_reg["max_trackers"]),
    ]

    summary_records = []
    for label, v_base, v_reg in comparison_rows:
        delta = v_reg - v_base
        delta_str = f"+{delta:.1f}" if delta >= 0 else f"{delta:.1f}"
        print(f"  {label:<42} {v_base:>10} {v_reg:>10}  ({delta_str})")
        summary_records.append({
            "metric":   label,
            "baseline": v_base,
            "regional": v_reg,
            "delta":    round(delta, 2),
        })

    base_urls = set(metrics_base["tracking_df"]["request_url"])
    reg_urls  = set(metrics_reg["tracking_df"]["request_url"])
    new_urls  = reg_urls - base_urls
    print(f"\n  Requests newly caught by regional lists: {len(new_urls):,}")

    new_det_df = metrics_reg["tracking_df"][
        metrics_reg["tracking_df"]["request_url"].isin(new_urls)
    ].copy()

    if not new_det_df.empty:
        print(f"\n  Top new tracking domains (regional-only):")
        for dom, cnt in new_det_df["request_reg_domain"].value_counts().head(10).items():
            print(f"    {dom:<40} {cnt:>6} requests")

    print(f"\n{'─'*60}")
    print("  Saving output files …")
    files = {
        "tracking_summary.csv":           pd.DataFrame(summary_records),
        "tracking_per_site_baseline.csv": metrics_base["per_site_df"],
        "tracking_per_site_regional.csv": metrics_reg["per_site_df"],
        "top_trackers_baseline.csv":      metrics_base["top_trackers_df"],
        "top_trackers_regional.csv":      metrics_reg["top_trackers_df"],
        "regional_only_detections.csv":   new_det_df,
        "tracking_raw_baseline.csv":      metrics_base["tracking_df"],
        "tracking_raw_regional.csv":      metrics_reg["tracking_df"],
    }
    for filename, frame in files.items():
        out = OUTPUT_DIR / filename
        frame.to_csv(out, index=False)
        print(f"     {out}  ({len(frame):,} rows)")

 
# Main
 

def main() -> None:
    print(f"\n{'='*60}")
    print("  Part 5: Tracking Requests Analysis")
    print(f"{'='*60}")

    download_filter_lists()

    # Parse rules and compile into chunked regexes
    print(f"\n{'─'*60}")
    print("  Building BASELINE patterns (EasyList + EasyPrivacy) …")
    baseline_patterns = extract_patterns(["easylist", "easyprivacy"])
    baseline_chunks   = compile_chunks(baseline_patterns)

    print(f"\n{'─'*60}")
    print("  Building REGIONAL patterns (+Portuguese, Spanish, Italian) …")
    regional_patterns = extract_patterns([
        "easylist", "easyprivacy",
        "easylist_portuguese", "easylist_spanish", "easylist_italian",
    ])
    regional_chunks = compile_chunks(regional_patterns)

    # Load data
    print(f"\n{'─'*60}")
    conn = sqlite3.connect(DB_PATH)
    total_sites = pd.read_sql_query(
        "SELECT COUNT(DISTINCT site_rank) AS n FROM site_visits", conn
    )["n"].iloc[0]
    print(f"  Total sites in crawl: {total_sites}")
    requests_df = load_http_requests(conn)
    conn.close()

    # Classify
    df_baseline = classify_requests(requests_df, baseline_chunks, label="Baseline")
    df_regional = classify_requests(requests_df, regional_chunks,  label="+Regional")

    # Metrics
    metrics_base = compute_metrics(
        df_baseline, "EasyList + EasyPrivacy (Baseline)", total_sites)
    metrics_reg  = compute_metrics(
        df_regional, "EasyList + EasyPrivacy + Regional Lists", total_sites)

    compare_and_save(metrics_base, metrics_reg)

    print(f"\n{'='*60}")
    print("  Done! All results saved to ./results/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()