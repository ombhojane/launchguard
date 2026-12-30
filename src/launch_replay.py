"""Launch-phase replay on the Pump.fun bonding curve (period 2 sample, every token, graduated or not).

For each token and decision time t_d after creation, features use only trades with t <= t_d (and wallet / creator history from
earlier days or earlier tokens). The buy executes against the curve state after the last trade at or before t_d + LAT; the
exit after hold H sells against the curve state at t_d + LAT + H, or, if the token graduated by then, into the PumpSwap pool
snapshot (SOL-quoted graduations only). Returns are in SOL on a fixed position, after fees and a per-transaction cost.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duckdb, numpy as np, pandas as pd

from config import ROOT as R
L = R / "raw" / "launch"
T_DEC = (10, 30, 60, 120, 300, 600)
HOLDS = (60, 300, 900, 1800)
LAT = 2.0            # seconds between decision and execution
SIZE = 0.25          # SOL per position
FEE = 0.0125         # per side, curve and pool (conservative: observed curve fees are 0.95-1.25%)
TX = 0.001           # SOL per transaction (base + priority fee)
SPLIT = ("2026-09-10", "2026-09-24")


def con_with(L: Path):
    con = duckdb.connect(); con.execute("SET preserve_insertion_order = false")
    con.execute(f"CREATE VIEW e AS SELECT * FROM read_parquet('{L / 'early_sample.parquet'}')")
    con.execute(f"CREATE VIEW c AS SELECT * FROM read_parquet('{L / 'cmeta.parquet'}')")
    con.execute(f"""CREATE VIEW gr AS SELECT mint, min(block_time) AS gtime, arg_min(sol_amount, block_time) / 1e9 AS gsol
                    FROM read_parquet('{L / 'graduates.parquet'}') GROUP BY mint""")
    return con


def wallet_prior(con, L: Path):
    """Per wallet and day: cumulative stats over strictly earlier days."""
    con.execute(f"""CREATE TABLE wp AS
      SELECT w, day, sum(n_tok) OVER x AS p_tok, sum(sol_in) OVER x AS p_in, sum(sol_out) OVER x AS p_out,
             sum(n_snipe) OVER x AS p_snipe, sum(n_win) OVER x AS p_win, sum(n_bought) OVER x AS p_bought,
             sum(n_tok) OVER y AS c_tok, sum(sol_in) OVER y AS c_in, sum(sol_out) OVER y AS c_out,
             sum(n_snipe) OVER y AS c_snipe, sum(n_win) OVER y AS c_win, sum(n_bought) OVER y AS c_bought,
             min(day) OVER (PARTITION BY w) AS first_day
      FROM read_parquet('{L / 'wallet_day.parquet'}')
      WINDOW x AS (PARTITION BY w ORDER BY day ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
             y AS (PARTITION BY w ORDER BY day ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)""")
    # history strictly before the token's day: the wallet's last row on or before that day, exclusive if same day
    con.execute("""CREATE TABLE wq AS SELECT w, day, first_day, p_tok, p_in, p_out, p_snipe, p_win, p_bought,
                          c_tok, c_in, c_out, c_snipe, c_win, c_bought FROM wp ORDER BY w, day""")


def creator_prior(con):
    # Known issue, kept so the paper's tables reproduce: cr_past_grad compares each token's OWN graduation with its creation, so it is
    # always 0. The released panel also has the correct count (cr_grad_before); creator_history.py shows it changes no conclusion.
    con.execute("""CREATE TABLE cp AS
      SELECT c.mint, count(*) OVER x AS cr_past, sum(CASE WHEN g.gtime IS NOT NULL AND g.gtime < c.ctime THEN 1 ELSE 0 END) OVER x AS cr_past_grad,
             count(*) OVER (PARTITION BY c.creator ORDER BY c.ctime RANGE BETWEEN INTERVAL 1 DAY PRECEDING AND CURRENT ROW) - 1 AS cr_24h,
             count(*) OVER (ORDER BY c.ctime RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND CURRENT ROW) AS mkt_creates_1h,
             count(*) OVER (PARTITION BY lower(trim(c.symbol)) ORDER BY c.ctime ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS copy_sym,
             count(*) OVER (PARTITION BY lower(trim(c.name)) ORDER BY c.ctime ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS copy_name,
             count(*) OVER (PARTITION BY lower(trim(c.symbol)) ORDER BY c.ctime RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND CURRENT ROW) - 1 AS copy_sym_1h
      FROM c LEFT JOIN gr g USING (mint)
      WINDOW x AS (PARTITION BY c.creator ORDER BY c.ctime ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)""")
    con.execute("CREATE TABLE gcum AS SELECT gtime, row_number() OVER (ORDER BY gtime) AS k FROM gr ORDER BY gtime")
    con.execute("""CREATE TABLE gp AS
      WITH q AS (SELECT mint, ctime FROM c WHERE mint IN (SELECT DISTINCT mint FROM e)),
           a AS (SELECT q.mint, coalesce(g.k, 0) k1 FROM q ASOF LEFT JOIN gcum g ON q.ctime >= g.gtime),
           b AS (SELECT q.mint, coalesce(g.k, 0) k0 FROM q ASOF LEFT JOIN gcum g ON q.ctime - INTERVAL 1 HOUR >= g.gtime)
      SELECT a.mint, k1 - k0 AS mkt_grads_1h FROM a JOIN b USING (mint)""")


def features(con, td: float) -> pd.DataFrame:
    q = f"""
    WITH tok AS (SELECT c.* FROM c WHERE c.mint IN (SELECT DISTINCT mint FROM e)),
    x AS (SELECT e.*, t.creator, date_trunc('day', t.ctime) AS cday FROM e JOIN tok t USING (mint) WHERE e.t <= {td}),
    agg AS (SELECT mint, count(*) n_tr, sum(is_buy::INT) n_buy, count(DISTINCT CASE WHEN is_buy THEN w END) u_buy,
                   count(DISTINCT CASE WHEN NOT is_buy THEN w END) u_sell,
                   sum(CASE WHEN is_buy THEN sol ELSE 0 END) sol_buy, sum(CASE WHEN NOT is_buy THEN sol ELSE 0 END) sol_sell,
                   arg_max(rsr, slot * 100000 + tx_index) rsr_now, arg_max(vsr / vtr, slot * 100000 + tx_index) px_now,
                   max(vsr / vtr) px_max, max(sol) max_trade,
                   sum(CASE WHEN t > {td} - 30 THEN 1 ELSE 0 END) n_tr_30s,
                   sum(CASE WHEN t > {td} - 30 THEN (CASE WHEN is_buy THEN sol ELSE -sol END) ELSE 0 END) net_30s,
                   min(CASE WHEN rsr >= 5 THEN t END) t_to_5, min(CASE WHEN rsr >= 15 THEN t END) t_to_15,
                   min(CASE WHEN rsr >= 30 THEN t END) t_to_30,
                   avg(CASE WHEN is_buy THEN (ix_name LIKE 'buy_exact%')::INT END) frontend_buy_share,
                   count(DISTINCT CASE WHEN is_buy AND t <= 1.3 AND w <> creator THEN w END) snipe13_n
            FROM x GROUP BY mint),
    rt AS (SELECT mint, count(*) n_wash_wallets FROM (
              SELECT mint, w, slot FROM x GROUP BY mint, w, slot HAVING bool_or(is_buy) AND bool_or(NOT is_buy)) GROUP BY mint),
    dev AS (SELECT mint, sum(CASE WHEN is_buy THEN sol ELSE 0 END) dev_buy_sol, sum(CASE WHEN is_buy THEN tok ELSE 0 END) dev_tok_in,
                   sum(CASE WHEN NOT is_buy THEN tok ELSE 0 END) dev_tok_out, count(*) dev_tr
            FROM x WHERE w = creator GROUP BY mint),
    snip AS (SELECT mint, count(DISTINCT CASE WHEN dslot = 0 THEN w END) bundle_n, sum(CASE WHEN dslot = 0 AND is_buy THEN sol ELSE 0 END) bundle_sol,
                    count(DISTINCT CASE WHEN dslot <= 2 THEN w END) snipe_n, sum(CASE WHEN dslot <= 2 AND is_buy THEN tok ELSE 0 END) snipe_tok
             FROM x WHERE w <> creator GROUP BY mint),
    snipers AS (SELECT DISTINCT mint, w FROM x WHERE w <> creator AND dslot <= 2 AND is_buy),
    snip_sold AS (SELECT x.mint, sum(CASE WHEN NOT x.is_buy THEN x.tok ELSE 0 END) / nullif(sum(CASE WHEN x.is_buy THEN x.tok ELSE 0 END), 0) snipe_sold
                  FROM x JOIN snipers s USING (mint, w) GROUP BY 1),
    hold AS (SELECT mint, w, sum(CASE WHEN is_buy THEN tok ELSE -tok END) net FROM x GROUP BY 1, 2),
    conc AS (SELECT mint, count(*) FILTER (WHERE net > 0) holders,
                    sum(net) FILTER (WHERE rk <= 10 AND net > 0) top10 FROM (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY net DESC) rk FROM hold) GROUP BY 1),
    buyers AS (SELECT x.mint, x.w, sum(x.sol) sol, any_value(x.cday) cday FROM x WHERE is_buy GROUP BY 1, 2),
    bj AS (SELECT b.mint, b.sol, b.cday, q.* EXCLUDE (w) FROM buyers b ASOF LEFT JOIN wq q ON b.w = q.w AND b.cday >= q.day),
    bw AS (SELECT mint, sol,
                  CASE WHEN day = cday THEN p_tok ELSE c_tok END p_tok, CASE WHEN day = cday THEN p_in ELSE c_in END p_in,
                  CASE WHEN day = cday THEN p_out ELSE c_out END p_out, CASE WHEN day = cday THEN p_snipe ELSE c_snipe END p_snipe,
                  CASE WHEN day = cday THEN p_win ELSE c_win END p_win, CASE WHEN day = cday THEN p_bought ELSE c_bought END p_bought,
                  (first_day IS NULL OR first_day >= cday) AS fresh
           FROM bj),
    smart AS (SELECT mint, avg(fresh::INT) fresh_share,
                     sum(CASE WHEN p_bought >= 20 AND p_out >= 1.2 * p_in THEN 1 ELSE 0 END) n_smart,
                     sum(CASE WHEN p_bought >= 20 AND p_out >= 1.2 * p_in THEN sol ELSE 0 END) / nullif(sum(sol), 0) smart_sol_share,
                     sum(CASE WHEN p_tok >= 50 AND p_snipe >= 0.5 * p_tok THEN 1 ELSE 0 END) n_botsnipers,
                     sum(CASE WHEN p_bought >= 5 AND p_out < 0.5 * p_in THEN 1 ELSE 0 END) n_losers,
                     sum(sol * coalesce(p_out / nullif(p_in, 0), 1)) / nullif(sum(sol), 0) buyer_pnl_ratio,
                     median(p_tok) buyer_exp_med
              FROM bw GROUP BY mint)
    SELECT t.mint, t.ctime, t.creator, t.name, t.symbol, t.uri, t.mayhem::INT mayhem, t.vsr0, t.vtr0, t.supply, {td} AS t_dec,
           coalesce(a.n_tr, 0) n_tr, coalesce(a.n_buy, 0) n_buy, coalesce(a.u_buy, 0) u_buy, coalesce(a.u_sell, 0) u_sell,
           coalesce(a.sol_buy, 0) sol_buy, coalesce(a.sol_sell, 0) sol_sell, coalesce(a.rsr_now, 0) rsr_now,
           coalesce(a.px_now, t.vsr0 / t.vtr0) / (t.vsr0 / t.vtr0) px_mult, coalesce(a.px_max / a.px_now, 1) dd_from_max,
           coalesce(a.max_trade, 0) max_trade, a.t_to_5, a.t_to_15, a.t_to_30, a.frontend_buy_share, coalesce(a.snipe13_n, 0) snipe13_n,
           coalesce(rt.n_wash_wallets, 0) n_wash_wallets, a.n_tr / greatest(a.rsr_now, 0.5) trades_per_sol, coalesce(a.n_tr_30s, 0) n_tr_30s, coalesce(a.net_30s, 0) net_30s,
           coalesce(d.dev_buy_sol, 0) dev_buy_sol, coalesce(d.dev_tok_out / nullif(d.dev_tok_in, 0), 0) dev_sold_frac,
           100 * coalesce(d.dev_tok_in - d.dev_tok_out, 0) / t.supply dev_hold_pct,
           coalesce(s.bundle_n, 0) bundle_n, coalesce(s.bundle_sol, 0) bundle_sol, coalesce(s.snipe_n, 0) snipe_n,
           100 * coalesce(s.snipe_tok, 0) / t.supply snipe_pct, least(coalesce(ss.snipe_sold, 0), 1) snipe_sold_frac,
           coalesce(k.holders, 0) holders, 100 * coalesce(k.top10, 0) / t.supply top10_pct,
           m.fresh_share, coalesce(m.n_smart, 0) n_smart, coalesce(m.smart_sol_share, 0) smart_sol_share,
           coalesce(m.n_botsnipers, 0) n_botsnipers, coalesce(m.n_losers, 0) n_losers, m.buyer_pnl_ratio, m.buyer_exp_med,
           cp.cr_past, cp.cr_past_grad, cp.cr_24h, cp.mkt_creates_1h, cp.copy_sym, cp.copy_name, cp.copy_sym_1h, gp.mkt_grads_1h,
           g.gtime, epoch_us(g.gtime) / 1e6 - epoch_us(t.ctime) / 1e6 AS t_grad
    FROM tok t LEFT JOIN agg a USING (mint) LEFT JOIN dev d USING (mint) LEFT JOIN snip s USING (mint) LEFT JOIN snip_sold ss USING (mint) LEFT JOIN rt USING (mint)
         LEFT JOIN conc k USING (mint) LEFT JOIN smart m USING (mint) LEFT JOIN cp USING (mint) LEFT JOIN gp USING (mint)
         LEFT JOIN gr g USING (mint)"""
    return con.execute(q).df()


def curve_states(con, times: list[float]) -> pd.DataFrame:
    """Curve reserves after the last trade at or before each time (per token); NaN when no trade yet (use initial)."""
    vals = ",".join(f"({x})" for x in times)
    return con.execute(f"""
      WITH g AS (SELECT DISTINCT e.mint, v.tt FROM e, (VALUES {vals}) v(tt))
      SELECT g.mint, g.tt, s.vsr, s.vtr FROM g ASOF LEFT JOIN (SELECT mint, t, vsr, vtr FROM e ORDER BY mint, t) s
             ON g.mint = s.mint AND g.tt >= s.t""").df()


def buy_curve(sol, vsr, vtr):
    s = sol * (1 - FEE) - TX
    return vtr - vsr * vtr / (vsr + s)


def sell_curve(tok, vsr, vtr):
    return (vsr - vsr * vtr / (vtr + tok)) * (1 - FEE) - TX


def sell_pool(tok, price, depth):          # depth = SOL side, pool tokens = depth / price
    pt = depth / price
    return (depth - depth * pt / (pt + tok)) * (1 - FEE) - TX


def outcomes(con, F: pd.DataFrame, snaps: pd.DataFrame | None) -> pd.DataFrame:
    tds = sorted(F.t_dec.unique()); times = sorted({td + LAT for td in tds} | {td + LAT + h for td in tds for h in HOLDS})
    S = curve_states(con, times).set_index(["mint", "tt"])
    out = F.copy()
    ent = S.loc[[(m, td + LAT) for m, td in zip(F.mint, F.t_dec)]]
    vsr = np.where(ent.vsr.isna(), F.vsr0, ent.vsr); vtr = np.where(ent.vtr.isna(), F.vtr0, ent.vtr)
    tok = buy_curve(SIZE, vsr, vtr)
    out["entry_graduated"] = F.t_grad.notna() & (F.t_grad <= F.t_dec + LAT)
    for h in HOLDS:
        tx = F.t_dec + LAT + h
        ex = S.loc[[(m, t) for m, t in zip(F.mint, tx)]]
        val = sell_curve(tok, np.where(ex.vsr.isna(), vsr, ex.vsr), np.where(ex.vtr.isna(), vtr, ex.vtr))
        grad = (F.t_grad.notna() & (F.t_grad <= tx)).to_numpy()
        if snaps is not None and grad.any():
            gi = np.where(grad)[0]
            key = pd.DataFrame({"mint": F.mint.values[gi], "tt": np.maximum(20, tx.values[gi] - F.t_grad.values[gi])})
            sn = snaps.assign(t=snaps.t.astype(float)).sort_values("t")
            j = pd.merge_asof(key.sort_values("tt").reset_index(), sn.rename(columns={"t": "tt"}), on="tt", by="mint", direction="backward")
            j = j.set_index("index").reindex(range(len(gi)))
            pv = sell_pool(tok[gi], j.price_sol.values, j.depth_sol.values)
            val[gi] = pv          # NaN where the graduation is not SOL-quoted / no snapshot
        out[f"ret_{h}"] = val / SIZE - 1
        out[f"grad_by_{h}"] = grad
    out["block"] = np.where(out.ctime < pd.Timestamp(SPLIT[0], tz="UTC"), "train", np.where(out.ctime < pd.Timestamp(SPLIT[1], tz="UTC"), "tune", "final"))
    return out


def build(L: Path = L, tds=T_DEC, snaps_path: Path | None = R / "raw" / "period2" / "snaps.parquet", outp: Path = R / "period2" / "launch_panel.parquet"):
    con = con_with(L); wallet_prior(con, L); creator_prior(con)
    snaps = pd.read_parquet(snaps_path, columns=["mint", "t", "price_sol", "depth_sol"]) if snaps_path and snaps_path.exists() else None
    parts = []
    for td in tds:
        fc = outp.parent / f"launch_feat_{td}.parquet"
        if fc.exists() and outp.name == "launch_panel.parquet":
            F = pd.read_parquet(fc)
        else:
            F = features(con, td)
            if outp.name == "launch_panel.parquet":
                F.to_parquet(fc)
        F = F[~(F.t_grad.notna() & (F.t_grad <= td + LAT))]          # still on the curve at entry
        parts.append(outcomes(con, F.reset_index(drop=True), snaps)); print("t_dec", td, len(parts[-1]), flush=True)
    P = pd.concat(parts, ignore_index=True); P.to_parquet(outp); return P


if __name__ == "__main__":
    P = build(); print(P.groupby(["t_dec", "block"]).size())
