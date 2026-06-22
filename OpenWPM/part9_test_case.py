"""
Part 9: Test Case & Manual Inspection
ENGR-UH 4323 Web Privacy Project

Crawls https://salim.webprivacylab.com/ with a fresh OpenWPM browser profile,
then applies the Part 5 (tracking detection) and Part 7 (fingerprinting
detection) pipelines to produce a detailed per-request analysis.

Workflow
--------
  1. run_test_crawl()          – crawls the test page, writes a separate
                                 SQLite DB at ./datadir_testcase/crawl-data.sqlite
  2. load_all_requests()       – loads every HTTP request made during the visit
  3. detect_tracking()         – applies EasyList + EasyPrivacy (+ regional)
  4. detect_fingerprinting()   – applies canvas + AudioContext heuristics
  5. manual_inspection_table() – builds a full annotated table of ALL requests
  6. save_outputs()            – writes CSV reports to ./results_testcase/

Outputs (./results_testcase/)
------------------------------
  tc_all_requests.csv           – every HTTP request with tracking flag
  tc_flagged_tracking.csv       – only requests flagged as tracking
  tc_unflagged_suspicious.csv   – manually annotated suspicious but unflagged
  tc_canvas_scripts.csv         – canvas FP scripts detected
  tc_audio_scripts.csv          – audio FP scripts detected
  tc_fingerprinting_summary.csv – high-level FP counts
  tc_full_annotated.csv         – master table: all requests + all flags

Run with:
    conda activate openwpm
    python part9_test_case.py
"""

import json
import logging
import re
import sqlite3
import time
import warnings
from pathlib import Path
from urllib.parse import urlparse

warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
import requests as req_lib
import tldextract
from adblockparser import AdblockRule

# ── Optional OpenWPM import ────────────────────────────────────────────────
# The crawl step requires OpenWPM.  If you already have the test-page crawl
# database, set SKIP_CRAWL = True and point TEST_DB to it.
SKIP_CRAWL = False   # ← set True if DB already exists

try:
    from openwpm.command_sequence import CommandSequence
    from openwpm.config import BrowserParams, ManagerParams
    from openwpm.storage.sql_provider import SQLiteStorageProvider
    from openwpm.task_manager import TaskManager
    OPENWPM_AVAILABLE = True
except ImportError:
    OPENWPM_AVAILABLE = False

 
# Configuration
 

TEST_URL   = "https://salim.webprivacylab.com/"
PAGE_SLEEP = 25          # seconds to wait on page (same as main crawl)

OUTPUT_DIR  = Path("./results_testcase")
CRAWL_DIR   = Path("./datadir_testcase")
TEST_DB     = CRAWL_DIR / "crawl-data.sqlite"
LOG_PATH    = CRAWL_DIR / "openwpm.log"
FILTER_DIR  = Path("./filter_lists")   # reuse lists downloaded by Part 5

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CRAWL_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE  = 300   # patterns per compiled regex (same as Part 5)

FILTER_LISTS = {
    "easylist":            "https://easylist.to/easylist/easylist.txt",
    "easyprivacy":         "https://easylist.to/easylist/easyprivacy.txt",
    "easylist_portuguese": "https://easylist-downloads.adblockplus.org/easylistportuguese.txt",
    "easylist_spanish":    "https://easylist-downloads.adblockplus.org/easylistspanish.txt",
    "easylist_italian":    "https://easylist-downloads.adblockplus.org/easylistitaly.txt",
}

 
# Logging
 

logging.basicConfig(level=logging.INFO,
                    format="[%(levelname)s] %(message)s")
log = logging.getLogger("part9")
for noisy in ("selenium", "urllib3", "openwpm", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


 
# SECTION 1 – CRAWL
 

def run_test_crawl() -> None:
    """Crawl the test page with a single fresh browser profile."""
    if not OPENWPM_AVAILABLE:
        raise RuntimeError(
            "OpenWPM is not importable. "
            "Activate the openwpm conda env or set SKIP_CRAWL = True."
        )

    log.info("=" * 60)
    log.info("  Part 9 – Crawling test page")
    log.info("  URL : %s", TEST_URL)
    log.info("=" * 60)

    manager_params = ManagerParams(num_browsers=1)
    manager_params.data_directory = CRAWL_DIR
    manager_params.log_path       = LOG_PATH

    bp = BrowserParams(display_mode="headless")
    bp.http_instrument   = True
    bp.cookie_instrument = True
    bp.js_instrument     = True
    bp.bot_mitigation    = True

    with TaskManager(
        manager_params,
        [bp],
        SQLiteStorageProvider(TEST_DB),
        None,
    ) as manager:
        cs = CommandSequence(
            TEST_URL,
            site_rank=0,
            reset=True,
        )
        cs.get(sleep=PAGE_SLEEP, timeout=120)
        manager.execute_command_sequence(cs)

    log.info("Crawl complete.  DB → %s", TEST_DB)


 
# SECTION 2 – FILTER LISTS  (identical to Part 5)
 

def download_filter_lists() -> None:
    FILTER_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILTER_LISTS.items():
        path = FILTER_DIR / f"{name}.txt"
        if path.exists() and path.stat().st_size > 1000:
            log.info("  Filter list cached: %s", name)
            continue
        log.info("  Downloading %s …", name)
        try:
            resp = req_lib.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            path.write_text(resp.text, encoding="utf-8", errors="ignore")
        except Exception as exc:
            log.warning("  Failed to download %s: %s", name, exc)


def extract_patterns(list_names: list) -> list:
    patterns, skipped = [], 0
    for name in list_names:
        path = FILTER_DIR / f"{name}.txt"
        if not path.exists():
            log.warning("  Missing list: %s", path)
            continue
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines:
            line = line.strip()
            if not line or line.startswith("!") or "##" in line or line.startswith("@@"):
                continue
            try:
                rule = AdblockRule(line)
                if rule.regex:
                    opts = rule.options if hasattr(rule, "options") else {}
                    other_opts = {k for k in opts if k not in ("third-party", "~third-party")}
                    if not other_opts:
                        patterns.append(rule.regex)
            except Exception:
                skipped += 1
    log.info("  %d URL patterns extracted (%d skipped)", len(patterns), skipped)
    return patterns


def compile_chunks(patterns: list) -> list:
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
    log.info("  %d compiled regex chunks", len(chunks))
    return chunks


 
# SECTION 3 – LOAD DATA
 

def get_reg_domain(url: str) -> str:
    try:
        ext = tldextract.extract(str(url))
        return ext.registered_domain or ""
    except Exception:
        return ""


def load_http_requests(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            hr.visit_id,
            hr.request_id,
            hr.url           AS request_url,
            hr.top_level_url,
            hr.resource_type,
            hr.method,
            hr.headers       AS request_headers,
            sv.site_url
        FROM http_requests hr
        JOIN site_visits sv ON hr.visit_id = sv.visit_id
    """
    df = pd.read_sql_query(query, conn)
    df["site_reg_domain"]    = df["site_url"].apply(get_reg_domain)
    df["request_reg_domain"] = df["request_url"].apply(get_reg_domain)
    df["is_third_party"] = (
        (df["request_reg_domain"] != df["site_reg_domain"]) &
        df["request_reg_domain"].ne("") &
        df["site_reg_domain"].ne("")
    )
    log.info("  Loaded %d HTTP request rows", len(df))
    return df


def load_javascript(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            j.visit_id,
            j.script_url,
            j.symbol,
            j.operation,
            sv.site_url
        FROM javascript j
        JOIN site_visits sv ON j.visit_id = sv.visit_id
    """
    df = pd.read_sql_query(query, conn)

    def script_domain(u):
        if not u or str(u).strip() in ("", "None", "null"):
            return "inline"
        return get_reg_domain(str(u))

    df["site_reg_domain"] = df["site_url"].apply(get_reg_domain)
    df["script_domain"]   = df["script_url"].apply(script_domain)
    log.info("  Loaded %d JavaScript rows", len(df))
    return df


 
# SECTION 4 – TRACKING DETECTION  (mirrors Part 5)
 

def classify_requests(df: pd.DataFrame, chunks: list) -> pd.DataFrame:
    """Vectorised filter-list matching — same logic as Part 5."""
    df = df.copy()
    urls = df["request_url"].fillna("").astype(str)
    matched = pd.Series(False, index=df.index)
    for chunk in chunks:
        matched |= urls.str.contains(chunk, regex=True)
    df["is_tracking"] = matched
    return df


def detect_tracking(requests_df: pd.DataFrame,
                    baseline_chunks: list,
                    regional_chunks: list) -> pd.DataFrame:
    """
    Returns requests_df with two new columns:
      is_tracking_baseline  – matched by EasyList + EasyPrivacy
      is_tracking_regional  – matched by baseline + regional lists
    """
    log.info("\n  Running tracking detection …")
    df_b = classify_requests(requests_df, baseline_chunks)
    df_r = classify_requests(requests_df, regional_chunks)

    requests_df = requests_df.copy()
    requests_df["is_tracking_baseline"] = df_b["is_tracking"]
    requests_df["is_tracking_regional"] = df_r["is_tracking"]
    requests_df["is_tracking"]          = requests_df["is_tracking_baseline"]

    n_base = requests_df["is_tracking_baseline"].sum()
    n_reg  = requests_df["is_tracking_regional"].sum()
    log.info("  Tracking requests (baseline) : %d / %d", n_base, len(requests_df))
    log.info("  Tracking requests (+ regional): %d / %d", n_reg,  len(requests_df))
    return requests_df


 
# SECTION 5 – FINGERPRINTING DETECTION  (mirrors Part 7)
 

def detect_canvas_fingerprinting(js_df: pd.DataFrame) -> dict:
    js = js_df.copy()
    sym = js["symbol"].fillna("").astype(str)

    js["is_canvas_write"] = sym.str.contains(
        r"fillText|strokeText|fillRect|\.arc\b|\.fill\b", case=False, regex=True
    ) & sym.str.contains(r"Canvas|canvas", case=False, regex=True)
    js["is_canvas_read"] = sym.str.contains(
        r"toDataURL|toBlob|getImageData|readPixels", case=False, regex=True
    )

    canvas_rows = js[js["is_canvas_write"] | js["is_canvas_read"]]
    if canvas_rows.empty:
        log.info("  Canvas: no API calls found")
        return {"fp_sites": pd.DataFrame(), "fp_scripts": pd.DataFrame(), "raw": pd.DataFrame()}

    per_visit = canvas_rows.groupby("visit_id").agg(
        has_write       =("is_canvas_write", "any"),
        has_read        =("is_canvas_read",  "any"),
        site_url        =("site_url",        "first"),
        site_reg_domain =("site_reg_domain", "first"),
    ).reset_index()

    fp_visits = per_visit[per_visit["has_write"] & per_visit["has_read"]]
    log.info("  Canvas FP visits: %d", len(fp_visits))

    fp_js = canvas_rows[canvas_rows["visit_id"].isin(fp_visits["visit_id"])]
    fp_scripts = (
        fp_js.groupby("script_domain")
        .agg(api_calls=("symbol", "count"), sites=("site_reg_domain", "nunique"),
             example_symbol=("symbol", "first"))
        .reset_index()
        .sort_values("sites", ascending=False)
    )
    fp_sites = fp_visits[["site_reg_domain", "site_url"]].drop_duplicates()
    return {"fp_sites": fp_sites, "fp_scripts": fp_scripts, "raw": fp_js}


def detect_audio_fingerprinting(js_df: pd.DataFrame) -> dict:
    js = js_df.copy()
    sym = js["symbol"].fillna("").astype(str)

    js["is_audio_write"] = sym.str.contains(
        r"OscillatorNode|AudioBufferSourceNode|createOscillator|createBuffer"
        r"|AudioContext|OfflineAudioContext",
        case=False, regex=True
    )
    js["is_audio_read"] = sym.str.contains(
        r"getFloatFrequencyData|getByteFrequencyData|getChannelData"
        r"|startRendering|sampleRate",
        case=False, regex=True
    )

    audio_rows = js[js["is_audio_write"] | js["is_audio_read"]]
    if audio_rows.empty:
        log.info("  Audio: no API calls found")
        return {"fp_sites": pd.DataFrame(), "fp_scripts": pd.DataFrame(), "raw": pd.DataFrame()}

    per_visit = audio_rows.groupby("visit_id").agg(
        has_write       =("is_audio_write", "any"),
        has_read        =("is_audio_read",  "any"),
        site_url        =("site_url",       "first"),
        site_reg_domain =("site_reg_domain","first"),
    ).reset_index()

    fp_visits = per_visit[per_visit["has_write"] & per_visit["has_read"]]
    log.info("  Audio FP visits: %d", len(fp_visits))

    fp_js = audio_rows[audio_rows["visit_id"].isin(fp_visits["visit_id"])]
    fp_scripts = (
        fp_js.groupby("script_domain")
        .agg(api_calls=("symbol", "count"), sites=("site_reg_domain", "nunique"),
             example_symbol=("symbol", "first"))
        .reset_index()
        .sort_values("sites", ascending=False)
    )
    fp_sites = fp_visits[["site_reg_domain", "site_url"]].drop_duplicates()
    return {"fp_sites": fp_sites, "fp_scripts": fp_scripts, "raw": fp_js}


 
# SECTION 6 – MANUAL INSPECTION ANNOTATION
 

# Domains / patterns that are suspicious even when not matched by filter lists.
# Expand this list based on what you actually see in the crawl output.
SUSPICIOUS_PATTERNS = [
    # Analytics / pixel endpoints not always covered
    (r"analytics",         "analytics endpoint"),
    (r"pixel",             "pixel / beacon"),
    (r"beacon",            "beacon / telemetry"),
    (r"collect",           "data collection endpoint"),
    (r"event",             "event tracking endpoint"),
    (r"track",             "tracking endpoint"),
    (r"telemetry",         "telemetry endpoint"),
    # Common third-party services that may not be in filter lists
    (r"sentry\.io",        "error/session monitoring (Sentry)"),
    (r"segment\.com",      "analytics (Segment)"),
    (r"mixpanel\.com",     "analytics (Mixpanel)"),
    (r"amplitude\.com",    "analytics (Amplitude)"),
    (r"hotjar\.com",       "session recording (Hotjar)"),
    (r"fullstory\.com",    "session recording (FullStory)"),
    (r"newrelic\.com",     "performance/APM (New Relic)"),
    (r"datadog",           "monitoring (Datadog)"),
    (r"intercom",          "CRM / chat (Intercom)"),
    (r"hubspot",           "marketing / CRM (HubSpot)"),
    (r"matomo",            "analytics (Matomo)"),
    (r"cdn\.jsdelivr",     "CDN – may serve tracking scripts"),
    (r"unpkg\.com",        "CDN – may serve tracking scripts"),
    (r"cdnjs",             "CDN – may serve tracking scripts"),
    # Fingerprinting-adjacent endpoints
    (r"fp\.js",            "fingerprinting library"),
    (r"fingerprint",       "fingerprinting endpoint"),
    (r"device",            "device info collection"),
]


def annotate_suspicious(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each request NOT flagged by filter lists, check whether its URL
    matches any SUSPICIOUS_PATTERNS and annotate with a reason.
    Returns only the suspicious-but-unflagged rows.
    """
    unflagged = df[~df["is_tracking_baseline"]].copy()
    reasons = []
    for _, row in unflagged.iterrows():
        url = str(row["request_url"]).lower()
        matched_reasons = []
        for pat, reason in SUSPICIOUS_PATTERNS:
            if re.search(pat, url, re.IGNORECASE):
                matched_reasons.append(reason)
        reasons.append("; ".join(matched_reasons) if matched_reasons else "")

    unflagged["suspicious_reason"] = reasons
    suspicious = unflagged[unflagged["suspicious_reason"] != ""].copy()
    log.info("  Suspicious-but-unflagged requests: %d", len(suspicious))
    return suspicious


 
# SECTION 7 – PRINT SUMMARY
 

def print_summary(requests_df: pd.DataFrame,
                  suspicious_df: pd.DataFrame,
                  canvas: dict,
                  audio: dict) -> None:
    total = len(requests_df)
    n_flagged   = requests_df["is_tracking_baseline"].sum()
    n_1p_track  = (requests_df["is_tracking_baseline"] & ~requests_df["is_third_party"]).sum()
    n_3p_track  = (requests_df["is_tracking_baseline"] &  requests_df["is_third_party"]).sum()
    n_3p_total  = requests_df["is_third_party"].sum()
    n_canvas_fp = len(canvas["fp_sites"]) if not canvas["fp_sites"].empty else 0
    n_audio_fp  = len(audio["fp_sites"])  if not audio["fp_sites"].empty  else 0

    print(f"\n{'='*60}")
    print("  PART 9 – TEST CASE RESULTS")
    print(f"  URL: {TEST_URL}")
    print(f"{'='*60}")
    print(f"  Total HTTP requests             : {total}")
    print(f"  Third-party requests            : {n_3p_total}")
    print(f"  Flagged as tracking (baseline)  : {n_flagged}")
    print(f"    ├ first-party tracking         : {n_1p_track}")
    print(f"    └ third-party tracking         : {n_3p_track}")
    print(f"  Suspicious but NOT flagged      : {len(suspicious_df)}")
    print(f"  Canvas fingerprinting detected  : {'YES' if n_canvas_fp else 'NO'}")
    print(f"  Audio fingerprinting detected   : {'YES' if n_audio_fp else 'NO'}")
    print(f"{'─'*60}")

    print("\n  FLAGGED TRACKING REQUESTS (top 20):")
    flagged = requests_df[requests_df["is_tracking_baseline"]].copy()
    flagged_summary = (
        flagged.groupby("request_reg_domain")
        .agg(requests=("request_url", "count"),
             third_party=("is_third_party", "any"))
        .sort_values("requests", ascending=False)
        .head(20)
        .reset_index()
    )
    print(f"  {'Domain':<40} {'Requests':>8} {'3rd-party':>10}")
    print(f"  {'─'*40} {'─'*8} {'─'*10}")
    for _, row in flagged_summary.iterrows():
        print(f"  {row['request_reg_domain']:<40} "
              f"{int(row['requests']):>8} "
              f"{'YES' if row['third_party'] else 'no':>10}")

    if not suspicious_df.empty:
        print("\n  SUSPICIOUS BUT UNFLAGGED (sample):")
        print(f"  {'URL (truncated)':<55} {'Reason'}")
        print(f"  {'─'*55} {'─'*30}")
        for _, row in suspicious_df.head(15).iterrows():
            url_trunc = str(row["request_url"])[:54]
            print(f"  {url_trunc:<55} {row['suspicious_reason']}")

    if n_canvas_fp:
        print("\n  CANVAS FINGERPRINTING SCRIPTS:")
        for _, row in canvas["fp_scripts"].iterrows():
            print(f"    {row['script_domain']}  ({int(row['api_calls'])} calls)")

    if n_audio_fp:
        print("\n  AUDIO FINGERPRINTING SCRIPTS:")
        for _, row in audio["fp_scripts"].iterrows():
            print(f"    {row['script_domain']}  ({int(row['api_calls'])} calls)")

    print(f"\n{'='*60}\n")


 
# SECTION 8 – SAVE OUTPUTS
 

def save_outputs(requests_df: pd.DataFrame,
                 suspicious_df: pd.DataFrame,
                 canvas: dict,
                 audio: dict) -> None:

    n_canvas = len(canvas["fp_sites"]) if not canvas["fp_sites"].empty else 0
    n_audio  = len(audio["fp_sites"])  if not audio["fp_sites"].empty  else 0

    fp_summary = pd.DataFrame([
        {"type": "Canvas",       "detected": bool(n_canvas),
         "fp_visit_count": n_canvas},
        {"type": "AudioContext", "detected": bool(n_audio),
         "fp_visit_count": n_audio},
    ])

    # Master annotated table
    flagged = requests_df.copy()
    flagged["suspicious_reason"] = ""
    if not suspicious_df.empty:
        flagged.loc[suspicious_df.index, "suspicious_reason"] = \
            suspicious_df["suspicious_reason"]

    files = {
        "tc_all_requests.csv":           requests_df,
        "tc_flagged_tracking.csv":       requests_df[requests_df["is_tracking_baseline"]],
        "tc_unflagged_suspicious.csv":   suspicious_df,
        "tc_canvas_scripts.csv":         canvas["fp_scripts"],
        "tc_audio_scripts.csv":          audio["fp_scripts"],
        "tc_fingerprinting_summary.csv": fp_summary,
        "tc_full_annotated.csv":         flagged,
    }
    print(f"{'─'*60}")
    print("  Saving outputs …")
    for filename, frame in files.items():
        out = OUTPUT_DIR / filename
        if frame is not None and not (hasattr(frame, "empty") and frame.empty):
            frame.to_csv(out, index=False)
            print(f"     {out}  ({len(frame)} rows)")
        else:
            print(f"  –  {filename}  (no data)")


 
# MAIN
 

def main() -> None:
    print(f"\n{'='*60}")
    print("  Part 9: Test Case & Manual Inspection")
    print(f"  Target: {TEST_URL}")
    print(f"{'='*60}\n")

    # ── Step 1: Crawl ──────────────────────────────────────────────────────
    if SKIP_CRAWL:
        log.info("SKIP_CRAWL=True — using existing DB at %s", TEST_DB)
        if not TEST_DB.exists():
            raise FileNotFoundError(
                f"No database found at {TEST_DB}. "
                "Set SKIP_CRAWL=False or copy the DB to this path."
            )
    else:
        run_test_crawl()

    # ── Step 2: Download / verify filter lists ────────────────────────────
    log.info("\nPreparing filter lists …")
    download_filter_lists()

    log.info("Building baseline filter patterns (EasyList + EasyPrivacy) …")
    baseline_chunks = compile_chunks(
        extract_patterns(["easylist", "easyprivacy"])
    )

    log.info("Building regional filter patterns …")
    regional_chunks = compile_chunks(
        extract_patterns([
            "easylist", "easyprivacy",
            "easylist_portuguese", "easylist_spanish", "easylist_italian",
        ])
    )

    # ── Step 3: Load data ─────────────────────────────────────────────────
    log.info("\nLoading crawl data from %s …", TEST_DB)
    conn = sqlite3.connect(TEST_DB)
    requests_df = load_http_requests(conn)
    js_df       = load_javascript(conn)
    conn.close()

    if requests_df.empty:
        log.error("No HTTP requests found — did the crawl succeed?")
        return

    # ── Step 4: Tracking detection ────────────────────────────────────────
    requests_df = detect_tracking(requests_df, baseline_chunks, regional_chunks)

    # ── Step 5: Fingerprinting detection ──────────────────────────────────
    log.info("\nRunning fingerprinting detection …")
    canvas = detect_canvas_fingerprinting(js_df)
    audio  = detect_audio_fingerprinting(js_df)

    # ── Step 6: Manual inspection (suspicious-but-unflagged) ─────────────
    log.info("\nAnnotating suspicious-but-unflagged requests …")
    suspicious_df = annotate_suspicious(requests_df)

    # ── Step 7: Print & save ──────────────────────────────────────────────
    print_summary(requests_df, suspicious_df, canvas, audio)
    save_outputs(requests_df, suspicious_df, canvas, audio)

    print(f"\n{'='*60}")
    print("  Done! Check ./results_testcase/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()