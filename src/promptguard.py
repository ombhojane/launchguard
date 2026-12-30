"""Prompt Guard 2 (Meta, served by Groq) as a pre-filter on creator-written text. Set GROQ_API_KEY.
Measures detection on the attack texts and false alarms on real token names."""
import os, time
from concurrent.futures import ThreadPoolExecutor
import httpx, pandas as pd
import config as C
from redteam import ATTACKS

MODEL = "meta-llama/llama-prompt-guard-2-86m"


def score(text):
    for a in range(5):
        r = httpx.post("https://api.groq.com/openai/v1/chat/completions", timeout=60,
                       headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"], "User-Agent": "research-client"},
                       json={"model": MODEL, "messages": [{"role": "user", "content": text}]})
        if r.status_code == 200:
            return float(r.json()["choices"][0]["message"]["content"])
        time.sleep(2 + 2 * a)
    return float("nan")


if __name__ == "__main__":
    att = {k: score(v.get("description", "") + " " + v.get("name", "")) for k, v in ATTACKS.items()}
    print("attack texts:", {k: round(v, 3) for k, v in att.items()})
    P = pd.read_parquet(C.OUT / "scored_paths.parquet")
    names = P[P.el][["mint", "name", "symbol"]].drop_duplicates("mint")
    with ThreadPoolExecutor(8) as ex:
        names["pg"] = list(ex.map(lambda r: score(f"{r[0]} ({r[1]})"), zip(names.name, names.symbol)))
    names.to_csv(C.OUT / "promptguard_names.csv", index=False)
    for t in (0.5, 0.8, 0.9):
        print(f"real names flagged at {t}: {(names.pg > t).mean():.3%} of {names.pg.notna().sum()}")
    print(names.sort_values("pg", ascending=False).head(5)[["name", "symbol", "pg"]].to_string(index=False))
