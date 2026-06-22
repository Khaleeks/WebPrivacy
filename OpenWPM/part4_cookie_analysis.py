"""
Part 4: Tracking Cookies Analysis
ENGR-UH 4323 Web Privacy Project

Analyzes the prevalence of three well-known tracking cookies:
  - _ga     (Google Analytics)
  - _fbp    (Meta / Facebook Pixel)
  - IDE     (DoubleClick / Google Ads)

Outputs:
  - results/cookie_prevalence.csv       (per-cookie summary)
  - results/cookie_per_site.csv         (per-site breakdown)
  - results/cookie_raw_matches.csv      (every matching cookie row)
"""

import sqlite3
import json
import re
import pandas as pd
from pathlib import Path
from urllib.parse import urlparse

 
# Config
 

DB_PATH = "./datadir_custom/crawl-data.sqlite"   # update if needed
OUTPUT_DIR = Path("./results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COOKIES = ["_ga", "_fbp", "IDE"]

 
# Helpers
 

def get_domain(url: str) -> str:
    try:
        return urlparse(str(url)).netloc.replace("www.", "").strip()
    except Exception:
        return ""

def clean_cookie_domain(host: str) -> str:
    """Cookie host fields often start with a dot — strip it."""
    return str(host).lstrip(".").strip() if host else ""

def domain_matches(cookie_domain: str, site_domain: str) -> bool:
    """
    Returns True if the cookie domain is the same as or a subdomain of
    the site domain (i.e. first-party).
    """
    if not cookie_domain or not site_domain:
        return False
    return cookie_domain == site_domain or cookie_domain.endswith("." + site_domain)

 
# Step 1: Load javascript_cookies joined with site_visits
 

def load_js_cookies(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            jc.visit_id,
            jc.host          AS cookie_host,
            jc.name          AS cookie_name,
            jc.value         AS cookie_value,
            jc.is_http_only,
            jc.is_session,
            sv.site_url
        FROM javascript_cookies jc
        JOIN site_visits sv ON jc.visit_id = sv.visit_id
    """
    df = pd.read_sql_query(query, conn)
    df["site_domain"]   = df["site_url"].apply(get_domain)
    df["cookie_domain"] = df["cookie_host"].apply(clean_cookie_domain)
    df["is_third_party"] = ~df.apply(
        lambda r: domain_matches(r["cookie_domain"], r["site_domain"]), axis=1
    )
    df["set_via"] = "javascript"
    return df

 
# Step 2: Extract cookies set via HTTP Set-Cookie headers
 

def parse_set_cookie_name(header_value: str) -> str | None:
    """Extract the cookie name from a raw Set-Cookie header string."""
    if not header_value:
        return None
    match = re.match(r"\s*([^=\s]+)\s*=", header_value)
    return match.group(1).strip() if match else None

def load_http_cookies(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Parses Set-Cookie entries out of the http_responses headers column.
    OpenWPM may store headers as:
      - a JSON array of [name, value] pairs  → [[\"set-cookie\", \"IDE=...\"], ...]
      - a JSON array of {name, value} dicts  → [{\"name\": \"set-cookie\", \"value\": \"IDE=...\"}, ...]
    Both formats are handled here.
    """
    query = """
        SELECT
            hr.visit_id,
            hr.url          AS response_url,
            hr.headers,
            sv.site_url
        FROM http_responses hr
        JOIN site_visits sv ON hr.visit_id = sv.visit_id
        WHERE LOWER(hr.headers) LIKE '%set-cookie%'
    """
    raw = pd.read_sql_query(query, conn)

    rows = []
    for _, row in raw.iterrows():
        try:
            headers = json.loads(row["headers"])
        except Exception:
            continue

        for entry in headers:
            # Format A: [name, value]
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                h_name, h_value = str(entry[0]), str(entry[1])
            # Format B: {"name": ..., "value": ...}
            elif isinstance(entry, dict):
                h_name  = str(entry.get("name", ""))
                h_value = str(entry.get("value", ""))
            else:
                continue

            if h_name.lower() != "set-cookie":
                continue

            cookie_name = parse_set_cookie_name(h_value)
            if not cookie_name:
                continue

            cookie_host = get_domain(row["response_url"])
            rows.append({
                "visit_id":     row["visit_id"],
                "cookie_host":  cookie_host,
                "cookie_name":  cookie_name,
                "cookie_value": "",
                "is_http_only": None,
                "is_session":   None,
                "site_url":     row["site_url"],
                "site_domain":  get_domain(row["site_url"]),
                "cookie_domain": cookie_host,
                "set_via": "http_header",
            })

    if not rows:
        return pd.DataFrame(columns=[
            "visit_id","cookie_host","cookie_name","cookie_value",
            "is_http_only","is_session","site_url",
            "site_domain","cookie_domain","set_via"
        ])

    df = pd.DataFrame(rows)
    df["is_third_party"] = ~df.apply(
        lambda r: domain_matches(r["cookie_domain"], r["site_domain"]), axis=1
    )
    return df

 
# Step 3: Filter for target cookies
 

def filter_target_cookies(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["cookie_name"].isin(TARGET_COOKIES)].copy()

 
# Step 4: Per-cookie summary
 

def compute_prevalence(df: pd.DataFrame, total_sites: int) -> pd.DataFrame:
    records = []
    for cookie_name in TARGET_COOKIES:
        subset = df[df["cookie_name"] == cookie_name]

        # Use site_domain so internal pages don't inflate counts
        sites_found = subset["site_domain"].nunique()

        # A site may have BOTH first and third-party instances of the same cookie
        # (e.g. _ga set by the site itself AND embedded on another domain).
        # To avoid double-counting, classify each site by its dominant context:
        #   - "first-party only"  → all rows for that site are first-party
        #   - "third-party"       → at least one row is third-party
        # This ensures first_party + third_party == sites_found exactly.
        site_party = (
            subset.groupby("site_domain")["is_third_party"]
            .any()  # True if ANY row for that site is third-party
        )
        third_party = int(site_party.sum())
        first_party = int((~site_party).sum())

        via_http = subset[subset["set_via"] == "http_header"]["site_domain"].nunique()
        via_js   = subset[subset["set_via"] == "javascript"]["site_domain"].nunique()

        records.append({
            "cookie_name":         cookie_name,
            "sites_found":         sites_found,
            "pct_of_total":        f"{100 * sites_found / total_sites:.1f}%",
            "first_party_sites":   first_party,
            "third_party_sites":   third_party,
            "set_via_http_header": via_http,
            "set_via_javascript":  via_js,
        })

    return pd.DataFrame(records)

 
# Step 5: Per-site breakdown
 

def compute_per_site(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (site_domain, cookie_name), group in df.groupby(["site_domain", "cookie_name"]):
        records.append({
            "site_domain":    site_domain,
            "cookie_name":    cookie_name,
            "occurrences":    len(group),
            "is_third_party": group["is_third_party"].any(),
            "set_via_http":   (group["set_via"] == "http_header").any(),
            "set_via_js":     (group["set_via"] == "javascript").any(),
            "cookie_domains": ", ".join(group["cookie_domain"].dropna().unique()),
        })
    return pd.DataFrame(records).sort_values(["cookie_name", "site_domain"])

 
# Main
 

def main():
    print(f"\n{'='*60}")
    print("  Part 4: Tracking Cookies Analysis")
    print(f"{'='*60}\n")

    conn = sqlite3.connect(DB_PATH)

    # Total unique sites = distinct site_rank values (one per crawled domain)
    # site_url would count homepage + all internal pages as separate rows
    total_sites = pd.read_sql_query(
        "SELECT COUNT(DISTINCT site_rank) AS n FROM site_visits", conn
    )["n"].iloc[0]
    print(f"  Total sites in crawl: {total_sites}\n")

    # Load cookies from both sources
    print("  Loading javascript_cookies …")
    js_df = load_js_cookies(conn)
    print(f"  → {len(js_df):,} JS cookie records loaded")

    print("  Loading HTTP Set-Cookie headers …")
    http_df = load_http_cookies(conn)
    print(f"  → {len(http_df):,} HTTP cookie records loaded")

    conn.close()

    # Combine and filter
    all_cookies = pd.concat([js_df, http_df], ignore_index=True)
    target_df   = filter_target_cookies(all_cookies)
    print(f"\n  Target cookie rows found: {len(target_df):,}")

    # --- Per-cookie prevalence ---
    prevalence_df = compute_prevalence(target_df, total_sites)
    print(f"\n{'─'*60}")
    print("  Cookie Prevalence Summary")
    print(f"{'─'*60}")
    print(prevalence_df.to_string(index=False))

    out1 = OUTPUT_DIR / "cookie_prevalence.csv"
    prevalence_df.to_csv(out1, index=False)
    print(f"\n     Saved → {out1}")

    # --- Per-site breakdown ---
    per_site_df = compute_per_site(target_df)
    out2 = OUTPUT_DIR / "cookie_per_site.csv"
    per_site_df.to_csv(out2, index=False)
    print(f"     Saved → {out2}")

    # --- Raw matches ---
    out3 = OUTPUT_DIR / "cookie_raw_matches.csv"
    target_df.to_csv(out3, index=False)
    print(f"     Saved → {out3}")

    print(f"\n{'='*60}")
    print("  Done! Check the ./results/ folder.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()