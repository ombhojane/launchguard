"""Social / news features from token metadata (fetched JSON) plus the launch tool (metadata host), point in time.
Tweet time comes from the tweet ID (Twitter snowflake: ms = (id >> 22) + 1288834974657)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duckdb, numpy as np, pandas as pd

from config import ROOT as R; L = R / "raw" / "launch"
NEWS = ("news", "article", "reuters", "bloomberg", "cnn", "bbc", "foxnews", "nytimes", "dailymail", "theguardian", "cnbc", "coindesk",
        "cointelegraph", "theblock", "decrypt", "yahoo", "apnews", "nbcnews", "washingtonpost", "wsj", "forbes", "tmz", "independent")
TW = re.compile(r"(?:x|twitter)\.com/([A-Za-z0-9_]{1,30})(?:/status(?:es)?/(\d{6,25}))?", re.I)


def parse(body):
    try:
        j = json.loads(body)
        return j if isinstance(j, dict) else {}
    except Exception:
        return {}


def build():
    M = pd.read_parquet(L / "meta_json.parquet")
    if (L / "meta_json_ipfs.parquet").exists():          # re-fetched through other IPFS gateways
        M2 = pd.read_parquet(L / "meta_json_ipfs.parquet")
        M = pd.concat([M2[M2.status == 200], M]).drop_duplicates("mint")
    C = duckdb.connect().execute(f"""SELECT mint, ctime, uri, regexp_extract(uri, 'https?://([^/]+)/', 1) AS uri_host
        FROM read_parquet('{L / 'cmeta.parquet'}')""").df()
    J = M[M.status == 200].assign(j=lambda d: d.body.map(parse))
    g = lambda k: J.j.map(lambda x: str(x.get(k) or "").strip())
    F = pd.DataFrame({"mint": J.mint, "twitter": g("twitter"), "telegram": g("telegram"), "website": g("website"),
                      "description": g("description"), "image": g("image")})
    m = F.twitter.str.extract(TW)
    F["tw_handle"] = m[0].str.lower(); F["tw_status"] = m[1].where(m[1].notna(), None)
    F["has_twitter"] = (F.twitter != "").astype(int); F["tw_is_status"] = F.tw_status.notna().astype(int)
    F["has_telegram"] = (F.telegram != "").astype(int); F["has_website"] = (F.website != "").astype(int)
    F["web_is_news"] = F.website.str.lower().map(lambda w: int(any(k in w for k in NEWS))).astype(int)
    F["web_is_x"] = F.website.str.contains(r"(?:x|twitter)\.com/", case=False, regex=True).astype(int)
    F["desc_len"] = F.description.str.len(); F["desc_has_url"] = F.description.str.contains("http", case=False).astype(int)
    F["img_host"] = F.image.str.extract(r"https?://([^/]+)/")[0]
    F = C.merge(F, on="mint", how="inner")
    tw_ms = F.tw_status.map(lambda x: ((int(x) >> 22) + 1288834974657) if isinstance(x, str) and 15 <= len(x) <= 20 and 1.2e12 < ((int(x) >> 22) + 1288834974657) < 1.9e12 else np.nan)
    F["tweet_time"] = pd.to_datetime(tw_ms, unit="ms", utc=True)
    F["tweet_age_s"] = (F.ctime - F.tweet_time).dt.total_seconds()
    F = F.sort_values("ctime")
    # crowding: earlier launches on the same tweet / same handle (point in time; all fetched tokens = sample + graduated, so counts are
    # relative, not absolute)
    F["same_tweet_before"] = F.groupby("tw_status").cumcount().where(F.tw_status.notna(), np.nan)
    F["same_handle_before"] = F.groupby("tw_handle").cumcount().where(F.tw_handle.notna(), np.nan)
    F["first_on_tweet"] = (F.same_tweet_before == 0).astype(int)
    keep = ["mint", "uri_host", "img_host", "tw_handle", "has_twitter", "tw_is_status", "has_telegram", "has_website", "web_is_news", "web_is_x",
            "desc_len", "desc_has_url", "tweet_age_s", "same_tweet_before", "same_handle_before", "first_on_tweet"]
    F["tw_author"] = F.tw_handle.astype("category").cat.codes      # -1: none; handles themselves are not stored
    keep = ["tw_author" if k == "tw_handle" else k for k in keep]
    F[keep].to_parquet(R / "period2" / "meta_features.parquet")
    print("tokens with metadata", len(F), "| twitter", F.has_twitter.mean().round(3), "| tweet link", F.tw_is_status.mean().round(3),
          "| website", F.has_website.mean().round(3), "| news site", F.web_is_news.mean().round(3), "| telegram", F.has_telegram.mean().round(3))
    print("tweet age at launch (min), quantiles:", (F.tweet_age_s / 60).quantile([.1, .25, .5, .75, .9]).round(1).to_dict())
    print("top launch tools:", F.uri_host.value_counts().head(8).to_dict())
    return F[keep]


if __name__ == "__main__":
    build()
