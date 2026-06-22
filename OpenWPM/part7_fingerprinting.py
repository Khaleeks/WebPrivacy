"""
Part 7: Fingerprinting Analysis
ENGR-UH 4323 Web Privacy Project

Detects Canvas and AudioContext fingerprinting from OpenWPM's javascript table.

Detection methodology follows prior academic work (Englehardt & Narayanan 2016,
Acar et al. 2014):

  Canvas fingerprinting heuristics:
    - CanvasRenderingContext2D.fillText or strokeText called  (draws text)
    - HTMLCanvasElement.toDataURL called                      (reads pixel data)
    Both must appear in the same visit to be classified as fingerprinting.
    Additionally flag: getImageData (alternative read-back method)

  AudioContext fingerprinting heuristics:
    - AudioContext or OfflineAudioContext constructor called
    - AnalyserNode or OscillatorNode methods called
    - AudioBuffer.getChannelData or AnalyserNode.getFloatFrequencyData called
    At least one write (oscillator/source) AND one read must appear.
    
Outputs (./results/):
  - fingerprinting_canvas_sites.csv     (sites with canvas FP)
  - fingerprinting_audio_sites.csv      (sites with audio FP)
  - fingerprinting_canvas_scripts.csv   (scripts responsible)
  - fingerprinting_audio_scripts.csv    (scripts responsible)
  - fingerprinting_summary.csv          (high-level counts)
  - fingerprinting_canvas_examples.csv  (raw JS rows for inspection)
  - fingerprinting_symbol_probe.csv     (distinct symbols seen — for debugging)
"""

import sqlite3
import pandas as pd
from pathlib import Path

import tldextract
from adblockparser import AdblockRules

 
# Config
 

DB_PATH    = "./datadir_custom/crawl-data.sqlite"
OUTPUT_DIR = Path("./results")
FILTER_DIR = Path("./filter_lists")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set to True only after Part 5 has finished — adds ~60s compile time
ENABLE_TRACKER_CHECK = False

 
# Helpers
 

def get_registered_domain(url: str) -> str:
    try:
        ext = tldextract.extract(str(url))
        return ext.registered_domain or ""
    except Exception:
        return ""

def get_script_domain(script_url: str) -> str:
    """Extract domain from script URL; return 'inline' if no URL."""
    if not script_url or str(script_url).strip() in ("", "None", "null"):
        return "inline"
    return get_registered_domain(str(script_url))

def load_tracker_rules() -> "AdblockRules | None":
    """Load EasyList+EasyPrivacy to check if fingerprinting scripts are known trackers."""
    if not ENABLE_TRACKER_CHECK:
        print("  ℹ  Tracker cross-check disabled (ENABLE_TRACKER_CHECK=False)")
        return None
    raw_rules: list[str] = []
    for name in ["easylist", "easyprivacy"]:
        path = FILTER_DIR / f"{name}.txt"
        if not path.exists():
            print(f"  ⚠  {path} not found — tracker cross-check will be skipped")
            return None
        raw_rules.extend(path.read_text(encoding="utf-8", errors="ignore").splitlines())
    print(f"  Compiling {len(raw_rules):,} rules for tracker cross-check …", flush=True)
    rules = AdblockRules(
        raw_rules,
        use_re2=False,
        supported_options=["third-party", "domain", "script"],
        skip_unsupported_rules=True,
    )
    print("  Rules compiled  ")
    return rules

 
# Step 1: SQL probe — see actual symbol names before full analysis
 

def probe_symbols(conn: sqlite3.Connection) -> None:
    """
    Run a quick SQL query to print the actual symbol names OpenWPM recorded
    for Canvas and Audio APIs. This lets you verify regex patterns match
    before running the full analysis.
    """
    print("\n  Probing symbol names in javascript table …")
    query = """
        SELECT DISTINCT symbol
        FROM javascript
        WHERE symbol LIKE '%Canvas%'
           OR symbol LIKE '%canvas%'
           OR symbol LIKE '%toDataURL%'
           OR symbol LIKE '%getImageData%'
           OR symbol LIKE '%AudioContext%'
           OR symbol LIKE '%OscillatorNode%'
           OR symbol LIKE '%getChannelData%'
           OR symbol LIKE '%getFloatFrequency%'
        ORDER BY symbol
        LIMIT 200
    """
    probe_df = pd.read_sql_query(query, conn)
    if probe_df.empty:
        print("  ⚠  No Canvas/Audio symbols found at all — check js_instrument=True in crawler")
    else:
        print(f"  Found {len(probe_df)} distinct Canvas/Audio symbol(s):")
        for sym in probe_df["symbol"].tolist():
            print(f"    {sym}")
        out = OUTPUT_DIR / "fingerprinting_symbol_probe.csv"
        probe_df.to_csv(out, index=False)
        print(f"     Saved → {out}")

 
# Step 2: Load javascript table
 

def load_javascript(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Load the javascript table joined with site_visits.
    Key columns:
      - visit_id        : links to site_visits
      - script_url      : URL of the script that made the call
      - symbol          : the API called, e.g. 'CanvasRenderingContext2D.prototype.fillText'
      - operation       : 'get', 'set', or 'call'
      - site_url        : the top-level page being crawled
      - site_rank       : the rank of the crawled site
    """
    print("\n  Loading javascript table …")
    query = """
        SELECT
            j.visit_id,
            j.script_url,
            j.symbol,
            j.operation,
            sv.site_url,
            sv.site_rank
        FROM javascript j
        JOIN site_visits sv ON j.visit_id = sv.visit_id
    """
    df = pd.read_sql_query(query, conn)
    print(f"  → {len(df):,} JavaScript call rows loaded")
    df["site_reg_domain"]   = df["site_url"].apply(get_registered_domain)
    df["script_domain"]     = df["script_url"].apply(get_script_domain)
    df["is_third_party_script"] = (
        (df["script_domain"] != df["site_reg_domain"]) &
        (df["script_domain"] != "inline") &
        (df["script_domain"] != "")
    )
    return df

 
# Step 3: Detect Canvas fingerprinting
 

def detect_canvas_fingerprinting(js_df: pd.DataFrame) -> dict:
    """
    A site is classified as using canvas fingerprinting if, within a single
    visit_id, there is at least one canvas WRITE call AND one canvas READ call.
    This mirrors the Englehardt & Narayanan (2016) methodology.

    FIX: Uses regex str.contains() instead of exact isin().
    OpenWPM records symbols as e.g. "CanvasRenderingContext2D.prototype.fillText"
    — the ".prototype." part would cause exact matching to miss these entirely.
    """
    print("\n  Detecting Canvas fingerprinting …")

    js_df = js_df.copy()
    symbol = js_df["symbol"].fillna("").astype(str)

    # FIX: regex matching — catches both "X.fillText" and "X.prototype.fillText"
    js_df["is_canvas_write"] = symbol.str.contains(
        r"fillText|strokeText|fillRect|\.arc\b|\.fill\b",
        case=False, regex=True
    )
    js_df["is_canvas_read"] = symbol.str.contains(
        r"toDataURL|toBlob|getImageData|readPixels",
        case=False, regex=True
    )

    # Restrict to canvas-related rows only (avoid false positives from SVG etc.)
    js_df["is_canvas_any"] = symbol.str.contains(
        r"Canvas|CanvasRenderingContext|HTMLCanvasElement",
        case=False, regex=True
    )
    js_df["is_canvas_write"] = js_df["is_canvas_write"] & (
        js_df["is_canvas_any"] | symbol.str.contains(r"Canvas", case=False)
    )
    js_df["is_canvas_read"] = js_df["is_canvas_read"] & (
        js_df["is_canvas_any"] | symbol.str.contains(r"Canvas", case=False)
    )

    canvas_calls = js_df[js_df["is_canvas_write"] | js_df["is_canvas_read"]]

    if canvas_calls.empty:
        print("  → No canvas API calls found")
        return {"fp_sites": pd.DataFrame(), "fp_scripts": pd.DataFrame(), "raw": pd.DataFrame()}

    # Per visit: does it have BOTH a write and a read?
    per_visit = canvas_calls.groupby("visit_id").agg(
        has_write=("is_canvas_write", "any"),
        has_read =("is_canvas_read",  "any"),
        site_url =("site_url",        "first"),
        site_reg_domain=("site_reg_domain", "first"),
    ).reset_index()

    fp_visits = per_visit[per_visit["has_write"] & per_visit["has_read"]]
    fp_site_domains = set(fp_visits["site_reg_domain"])

    print(f"  → Canvas FP detected on {len(fp_site_domains)} sites")

    # Which scripts are responsible? (only from fingerprinting visits)
    fp_js = canvas_calls[canvas_calls["visit_id"].isin(fp_visits["visit_id"])]
    script_counts = (
        fp_js[fp_js["is_canvas_read"] | fp_js["is_canvas_write"]]
        .groupby("script_domain")
        .agg(
            api_calls=("symbol", "count"),
            sites=("site_reg_domain", "nunique"),
            example_symbol=("symbol", "first"),
        )
        .reset_index()
        .sort_values("sites", ascending=False)
        .reset_index(drop=True)
    )

    # Site-level summary
    fp_sites = (
        fp_visits[["site_reg_domain", "site_url"]]
        .drop_duplicates("site_reg_domain")
        .reset_index(drop=True)
    )

    return {
        "fp_sites":   fp_sites,
        "fp_scripts": script_counts,
        "raw":        fp_js,
    }

 
# Step 4: Detect AudioContext fingerprinting
 

def detect_audio_fingerprinting(js_df: pd.DataFrame) -> dict:
    """
    A site is classified as using audio fingerprinting if, within a single
    visit_id, there is at least one audio WRITE call AND one audio READ call.

    FIX: Uses regex str.contains() instead of exact isin().
    """
    print("\n  Detecting AudioContext fingerprinting …")

    js_df = js_df.copy()
    symbol = js_df["symbol"].fillna("").astype(str)

    # FIX: regex matching covers prototype variants and subclasses
    js_df["is_audio_write"] = symbol.str.contains(
        r"AudioContext|OfflineAudioContext|OscillatorNode|BiquadFilterNode|AudioBufferSourceNode",
        case=False, regex=True
    )
    js_df["is_audio_read"] = symbol.str.contains(
        r"getFloatFrequencyData|getByteFrequencyData|getChannelData|startRendering|sampleRate",
        case=False, regex=True
    )

    audio_calls = js_df[js_df["is_audio_write"] | js_df["is_audio_read"]]

    if audio_calls.empty:
        print("  → No AudioContext API calls found")
        return {"fp_sites": pd.DataFrame(), "fp_scripts": pd.DataFrame(), "raw": pd.DataFrame()}

    per_visit = audio_calls.groupby("visit_id").agg(
        has_write=("is_audio_write", "any"),
        has_read =("is_audio_read",  "any"),
        site_url =("site_url",       "first"),
        site_reg_domain=("site_reg_domain", "first"),
    ).reset_index()

    fp_visits = per_visit[per_visit["has_write"] & per_visit["has_read"]]
    fp_site_domains = set(fp_visits["site_reg_domain"])

    print(f"  → Audio FP detected on {len(fp_site_domains)} sites")

    fp_js = audio_calls[audio_calls["visit_id"].isin(fp_visits["visit_id"])]
    script_counts = (
        fp_js
        .groupby("script_domain")
        .agg(
            api_calls=("symbol", "count"),
            sites=("site_reg_domain", "nunique"),
            example_symbol=("symbol", "first"),
        )
        .reset_index()
        .sort_values("sites", ascending=False)
        .reset_index(drop=True)
    )

    fp_sites = (
        fp_visits[["site_reg_domain", "site_url"]]
        .drop_duplicates("site_reg_domain")
        .reset_index(drop=True)
    )

    return {
        "fp_sites":   fp_sites,
        "fp_scripts": script_counts,
        "raw":        fp_js,
    }

 
# Step 5: Cross-check scripts against EasyList/EasyPrivacy
 

def cross_check_with_tracker_lists(script_domains: list[str],
                                    rules: "AdblockRules | None") -> dict[str, bool]:
    """Returns {domain: is_known_tracker} for each script domain."""
    if rules is None:
        return {d: False for d in script_domains}

    result = {}
    for domain in script_domains:
        if not domain or domain == "inline":
            result[domain] = False
            continue
        test_url = f"https://{domain}/fp.js"
        try:
            result[domain] = rules.should_block(test_url, {"third-party": True, "script": True})
        except Exception:
            result[domain] = False
    return result

 
# Step 6: Print results
 

def print_results(canvas: dict, audio: dict, total_sites: int,
                  tracker_check_canvas: dict, tracker_check_audio: dict) -> None:
    print(f"\n{'='*60}")
    print("  FINGERPRINTING ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"  Total sites crawled: {total_sites}")

    n_canvas = len(canvas["fp_sites"]) if not canvas["fp_sites"].empty else 0
    n_audio  = len(audio["fp_sites"])  if not audio["fp_sites"].empty  else 0

    print(f"\n  Canvas fingerprinting:")
    print(f"    Sites affected : {n_canvas} / {total_sites}  ({100*n_canvas/total_sites:.1f}%)")
    if not canvas["fp_scripts"].empty:
        print(f"    Top responsible scripts:")
        print(f"    {'Script domain':<35} {'Sites':>6} {'Known tracker':>14}")
        print(f"    {'─'*35} {'─'*6} {'─'*14}")
        for _, row in canvas["fp_scripts"].head(10).iterrows():
            is_tracker = tracker_check_canvas.get(row["script_domain"], False)
            print(f"    {row['script_domain']:<35} {int(row['sites']):>6} {'YES' if is_tracker else 'no':>14}")

    print(f"\n  AudioContext fingerprinting:")
    print(f"    Sites affected : {n_audio} / {total_sites}  ({100*n_audio/total_sites:.1f}%)")
    if not audio["fp_scripts"].empty:
        print(f"    Top responsible scripts:")
        print(f"    {'Script domain':<35} {'Sites':>6} {'Known tracker':>14}")
        print(f"    {'─'*35} {'─'*6} {'─'*14}")
        for _, row in audio["fp_scripts"].head(10).iterrows():
            is_tracker = tracker_check_audio.get(row["script_domain"], False)
            print(f"    {row['script_domain']:<35} {int(row['sites']):>6} {'YES' if is_tracker else 'no':>14}")

 
# Main
 

def main():
    print(f"\n{'='*60}")
    print("  Part 7: Fingerprinting Analysis")
    print(f"{'='*60}")

    # Optionally load tracker rules for cross-check (slow — disabled by default)
    print("\n  Loading tracker rules for cross-check …")
    rules = load_tracker_rules()

    # Load data
    conn = sqlite3.connect(DB_PATH)
    total_sites = pd.read_sql_query(
        "SELECT COUNT(DISTINCT site_rank) AS n FROM site_visits", conn
    )["n"].iloc[0]
    print(f"  Total sites: {total_sites}")

    # Probe first — lets you verify regex patterns against actual symbol names
    probe_symbols(conn)

    js_df = load_javascript(conn)
    conn.close()

    if js_df.empty:
        print("  ⚠  No JavaScript data found — ensure js_instrument=True in your crawler.")
        return

    # Detect fingerprinting
    canvas = detect_canvas_fingerprinting(js_df)
    audio  = detect_audio_fingerprinting(js_df)

    # Cross-check scripts against tracker lists
    canvas_script_domains = (
        canvas["fp_scripts"]["script_domain"].tolist()
        if not canvas["fp_scripts"].empty else []
    )
    audio_script_domains = (
        audio["fp_scripts"]["script_domain"].tolist()
        if not audio["fp_scripts"].empty else []
    )
    tracker_check_canvas = cross_check_with_tracker_lists(canvas_script_domains, rules)
    tracker_check_audio  = cross_check_with_tracker_lists(audio_script_domains, rules)

    # Print results
    print_results(canvas, audio, total_sites, tracker_check_canvas, tracker_check_audio)

    # Add is_known_tracker column to script tables
    if not canvas["fp_scripts"].empty:
        canvas["fp_scripts"]["is_known_tracker"] = canvas["fp_scripts"]["script_domain"].map(
            tracker_check_canvas
        )
    if not audio["fp_scripts"].empty:
        audio["fp_scripts"]["is_known_tracker"] = audio["fp_scripts"]["script_domain"].map(
            tracker_check_audio
        )

    # Summary CSV
    n_canvas = len(canvas["fp_sites"]) if not canvas["fp_sites"].empty else 0
    n_audio  = len(audio["fp_sites"])  if not audio["fp_sites"].empty  else 0
    summary = pd.DataFrame([
        {"type": "Canvas",       "sites_with_fp": n_canvas, "pct": round(100*n_canvas/total_sites, 1)},
        {"type": "AudioContext", "sites_with_fp": n_audio,  "pct": round(100*n_audio/total_sites,  1)},
    ])

    # Save outputs
    print(f"\n{'─'*60}")
    print("  Saving outputs …")

    files = {
        "fingerprinting_summary.csv":        summary,
        "fingerprinting_canvas_sites.csv":   canvas["fp_sites"],
        "fingerprinting_audio_sites.csv":    audio["fp_sites"],
        "fingerprinting_canvas_scripts.csv": canvas["fp_scripts"],
        "fingerprinting_audio_scripts.csv":  audio["fp_scripts"],
        "fingerprinting_canvas_examples.csv": canvas["raw"].head(500),
    }
    for filename, frame in files.items():
        out = OUTPUT_DIR / filename
        if frame is not None and not (hasattr(frame, "empty") and frame.empty):
            frame.to_csv(out, index=False)
            print(f"     {out}")
        else:
            print(f"  –  {filename} (no data)")

    print(f"\n{'='*60}")
    print("  Done! Results saved to ./results/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()