import argparse, time, os, re
from datetime import datetime, timezone
import pandas as pd
from google_play_scraper import reviews, Sort

APPS = [
    {"package": "com.gojek.app",            "name": "Gojek"},
    {"package": "com.shopee.id",            "name": "Shopee"},
    {"package": "com.tokopedia.tkpd",       "name": "Tokopedia"},
    {"package": "com.grabtaxi.passenger",   "name": "Grab"},
    {"package": "com.traveloka.android",    "name": "Traveloka"},
    {"package": "com.bukalapak.android",    "name": "Bukalapak"},
    {"package": "com.lazada.android",       "name": "Lazada"},
    {"package": "blibli.mobile.commerce",   "name": "Blibli"},
]


def sanitize_text(s):
    if not isinstance(s, str): return ""
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def fetch_reviews_one_app(package, lang="id", country="id", per_app_target=4000, sleep_ms=500):
    all_rows, token = [], None
    while True:
        chunk, token = reviews(
            package,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=200,                 # batch kecil, aman
            continuation_token=token
        )
        for r in chunk:
            all_rows.append({
                "package": package,
                "reviewId": r.get("reviewId"),
                "userName": r.get("userName"),
                "score": r.get("score"),
                "content": sanitize_text(r.get("content")),
                "thumbsUpCount": r.get("thumbsUpCount"),
                "at": r.get("at"),
            })
        if token is None or len(all_rows) >= per_app_target:
            break
        time.sleep(sleep_ms/1000.0)
    df = pd.DataFrame(all_rows)
    # kebersihan dasar
    df.dropna(subset=["content", "score"], inplace=True)
    df["content_len"] = df["content"].str.len()
    df = df[df["content_len"] >= 10].drop_duplicates(subset=["package","content"])
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="id")
    parser.add_argument("--country", default="id")
    parser.add_argument("--per_app_target", type=int, default=4000)
    args = parser.parse_args()

    os.makedirs("data/raw", exist_ok=True)
    frames = []
    for app in APPS:
        print(f"Scraping {app['name']} ({app['package']}) ...")
        df = fetch_reviews_one_app(
            app["package"], args.lang, args.country, args.per_app_target
        )
        fn = f"data/raw/{app['package'].replace('.', '_')}.csv"
        df.to_csv(fn, index=False)
        frames.append(df)
        print(f"  >> saved {len(df)} rows -> {fn}")

    if frames:
        merged = pd.concat(frames, ignore_index=True)
        merged["scraped_at"] = datetime.now(timezone.utc).isoformat()
        out = "data/raw/all_apps_merged.csv"
        merged.to_csv(out, index=False)
        print(f"\nTOTAL: {len(merged)} rows -> {out}")
    else:
        print("Tidak ada APP pada daftar APPS. Edit list APPS dulu ya!")

if __name__ == "__main__":
    main()
