"""Fetch token metadata JSON (name, description, socials) for a list of mints; also print schemas of non-trade event files."""
import asyncio, json, sys, time
import duckdb, httpx, pandas as pd

OUT = sys.argv[1]


async def fetch_all(rows, conc=96):
    sem = asyncio.Semaphore(conc); res = []
    limits = httpx.Limits(max_connections=conc, max_keepalive_connections=conc)
    async with httpx.AsyncClient(timeout=12, follow_redirects=True, limits=limits, headers={"User-Agent": "research-crawler"}) as cl:
        async def one(m, u):
            async with sem:
                for a in range(2):
                    try:
                        r = await cl.get(u)
                        return (m, r.status_code, r.text[:4000])
                    except Exception as e:
                        err = type(e).__name__
                return (m, -1, err)
        t = time.time(); tasks = [one(m, u) for m, u in rows]
        for i, f in enumerate(asyncio.as_completed(tasks)):
            res.append(await f)
            if i % 20000 == 0:
                print("fetched", i, f"{time.time()-t:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    con = duckdb.connect()
    rows = con.execute(f"""
      SELECT DISTINCT c.mint, c.uri FROM read_parquet('{OUT}/cmeta.parquet') c
      WHERE c.mint IN (SELECT DISTINCT mint FROM read_parquet('{OUT}/early_sample.parquet'))
         OR c.mint IN (SELECT mint FROM read_parquet('{OUT}/grads.parquet'))""").fetchall()
    rows = [(m, u) for m, u in rows if u and u.startswith("http")]
    print("to fetch", len(rows), flush=True)
    res = asyncio.run(fetch_all(rows))
    pd.DataFrame(res, columns=["mint", "status", "body"]).to_parquet(f"{OUT}/meta_json.parquet")
    print("done", sum(1 for r in res if r[1] == 200), "ok of", len(res), flush=True)
