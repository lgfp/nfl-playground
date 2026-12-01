"""Is "matchup susceptibility" a real, lasting trait of a player? (some feast on bad defenses and starve against good ones, others barely move)

Matchup quality q = log(what the opponent allowed to the position over its last 8 games / league average), known before kickoff (ml_data def_pos_rel).
A player's sensitivity gamma: the slope of his miss (actual - baseline) on q x baseline, so gamma = 1 is the average proportional matchup effect,
gamma > 1 feast-or-famine, gamma ~ 0 matchup-proof. Two baselines: his own recent average (pts_ew: raw sensitivity) and Sleeper's projection (sl: sensitivity
beyond the matchup Sleeper already prices). Tests:
  1. how much of the spread of gamma across players is more than sampling noise (variance decomposition)
  2. odd vs even weeks of the same season, and season s-1 vs s (does it carry forward?)
  3. whether a player's past gamma predicts how his NEXT game responds to its matchup (the test that matters for projection)

    uv run python -m analysis.matchup_sens
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import ml_data as MD

MIN_GAMES = 8
MIN_BASE = 3.0


def table() -> pd.DataFrame:
    F = pd.read_pickle(MD.OUT)
    F = F[(F.n_hist >= 1) & F.def_pos_rel.notna() & (F.def_pos_rel > 0)].copy()
    F["q"] = np.log(F.def_pos_rel)
    F["q"] -= F.groupby(["season", "position"]).q.transform("mean")       # centered within position-season
    return F


def gammas(d: pd.DataFrame, base: str, by: list[str]) -> pd.DataFrame:
    """Per group: gamma (slope through the origin of miss on q x base), its standard error and the number of games."""
    x = d.q * d[base]
    r = d.pts - d[base]
    g = pd.DataFrame({"xr": x * r, "xx": x * x, "rr": r * r, "n": 1.0}).groupby([d[c] for c in by]).sum()
    g["gamma"] = g.xr / g.xx
    resid_var = (g.rr - g.gamma ** 2 * g.xx) / (g.n - 1)                  # residual variance around the fitted slope
    g["se"] = np.sqrt(resid_var / g.xx)
    return g[g.n >= MIN_GAMES]


def signal_share(g: pd.DataFrame) -> tuple[float, float, float]:
    """(observed sd of gamma, sd expected from noise alone, share of the variance that is real), from inverse-variance weighted moments."""
    w = 1 / g.se ** 2
    m = (w * g.gamma).sum() / w.sum()
    obs = ((g.gamma - m) ** 2).mean()
    noise = (g.se ** 2).mean()
    return float(np.sqrt(obs)), float(np.sqrt(noise)), float(max(obs - noise, 0) / obs)


def pair_corr(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, int]:
    j = a[["gamma"]].join(b[["gamma"]], lsuffix="_a", rsuffix="_b", how="inner").dropna()
    j = j[(j.gamma_a.abs() < 10) & (j.gamma_b.abs() < 10)]                 # drop the few near-zero-denominator blow-ups
    return (float(np.corrcoef(j.gamma_a, j.gamma_b)[0, 1]) if len(j) > 5 else np.nan), len(j)


if __name__ == "__main__":
    pd.options.display.width = 200
    F = table()
    for base, label in (("pts_ew", "own recent average"), ("sl", "Sleeper's projection")):
        d = F[F[base].notna() & (F[base] >= MIN_BASE)]
        pooled = (d.q * d[base] * (d.pts - d[base])).sum() / ((d.q * d[base]) ** 2).sum()
        print(f"\n=== baseline: {label} ({len(d)} player-games)  |  league-wide gamma {pooled:+.2f} "
              f"({'matchups move points beyond this baseline' if abs(pooled) > 0.1 else 'baseline already prices matchups'})")
        rows = []
        for pos in MD.POS:
            p = d[d.position == pos]
            ps = gammas(p, base, ["player_id", "season"])
            sd_obs, sd_noise, share = signal_share(ps)
            odd, even = gammas(p[p.week % 2 == 1].assign(n_ok=1), base, ["player_id", "season"]), gammas(p[p.week % 2 == 0], base, ["player_id", "season"])
            c_half, n_half = pair_corr(odd, even)
            prev = ps.reset_index().assign(season=lambda x: x.season + 1).set_index(["player_id", "season"])
            c_yoy, n_yoy = pair_corr(prev, ps)
            rows.append(dict(pos=pos, player_seasons=len(ps), gamma_median=ps.gamma.median(), sd_observed=sd_obs, sd_from_noise=sd_noise, real_share=share,
                             odd_vs_even=c_half, n_half=n_half, last_vs_this_season=c_yoy, n_yoy=n_yoy))
        print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))

        # 3. does a player's PAST gamma (all his earlier games in seasons s-1 and s, shrunk) predict how his next game reacts to its matchup?
        d = d.sort_values(["player_id", "season", "week"]).copy()
        x, r = d.q * d[base], d.pts - d[base]
        grp = d.player_id
        cxr = (x * r).groupby(grp).cumsum() - x * r                            # sums over earlier games only
        cxx = (x * x).groupby(grp).cumsum() - x * x
        tau = {}
        for pos in MD.POS:
            g = gammas(d[d.position == pos], base, ["player_id", "season"])
            sd_obs, sd_noise, share = signal_share(g)
            tau[pos] = np.sqrt(max(sd_obs ** 2 - sd_noise ** 2, 1e-6))
        pool = d.groupby("position").apply(lambda p: (p.q * p[base] * (p.pts - p[base])).sum() / ((p.q * p[base]) ** 2).sum())
        prior = d.position.map(pool)
        raw = cxr / cxx.replace(0, np.nan)
        se2 = (r.groupby(grp).transform(lambda v: v.shift(1).expanding().var())) / cxx.replace(0, np.nan)
        t2 = d.position.map(tau) ** 2
        k = t2 / (t2 + se2)                                                    # empirical-Bayes shrinkage toward the position's average
        d["gamma_past"] = prior + k.fillna(0) * (raw.fillna(prior) - prior)
        ok = d.gamma_past.notna() & (cxx > 0)
        e = d[ok]
        xe, re = e.q * e[base], e.pts - e[base]
        uniform = (xe * re).sum() / (xe * xe).sum()                            # everyone the same matchup effect
        for lab, pred in (("same effect for everyone", uniform * xe), ("player's past gamma (shrunk)", e.gamma_past * xe)):
            print(f"   next-game miss explained by {lab:30s}: MAE {np.abs(re - pred).mean():.4f} (no matchup term: {np.abs(re).mean():.4f})")
        print(f"   shrinkage weight on a player's own history: median {k[ok].median():.2f}  (0 = no evidence he differs from his position)")


def by_type(F: pd.DataFrame, base: str = "pts_ew") -> pd.DataFrame:
    """Pooled gamma (with a 95% interval) for thirds of each position by player type: TD dependence, target depth, snap share, volume.
    Groups are large, so a real difference between types would show even where individual players cannot be told apart."""
    d = F[F[base].notna() & (F[base] >= MIN_BASE)].copy()
    d["td_dep"] = 1 - d.pts_notd_ew / d.pts_ew.where(d.pts_ew > 0)
    d["volume"] = d.carries_ew.fillna(0) + d.targets_ew.fillna(0)
    rows = []
    for pos in MD.POS:
        p = d[d.position == pos]
        for trait in ("td_dep", "px_adot", "snap_pct_ew", "volume", base):
            if pos == "QB" and trait in ("px_adot", "volume"):
                continue
            t = pd.qcut(p[trait], 3, labels=["low", "mid", "high"], duplicates="drop")
            for lab, g in p.groupby(t, observed=True):
                x, r = g.q * g[base], g.pts - g[base]
                gm = (x * r).sum() / (x * x).sum()
                se = np.sqrt(((r - gm * x) ** 2).sum() / (len(g) - 1) / (x * x).sum())
                rows.append(dict(pos=pos, trait=trait, third=lab, n=len(g), gamma=gm, lo=gm - 1.96 * se, hi=gm + 1.96 * se))
    return pd.DataFrame(rows)


if __name__ == "__main__" and "--types" in __import__("sys").argv:
    T = by_type(table())
    print(T.pivot_table(index=["pos", "trait"], columns="third", values=["gamma"], observed=True).round(2).to_string())
    print("\n95% intervals:")
    print(T.assign(ci=T.apply(lambda r: f"{r.gamma:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)).pivot_table(index=["pos", "trait"], columns="third", values="ci", aggfunc="first", observed=True).to_string())


def features(F: pd.DataFrame, base: str = "pts_ew") -> pd.DataFrame:
    """Black-box inputs (prefix mu_), from the player's earlier games of seasons s-1 and s only: his raw sensitivity, the evidence behind it,
    this game's matchup, and the matchup effect his sensitivity implies for this game."""
    out = []
    G = F.sort_values(["player_id", "season", "week"])
    x_all = (G.q * G[base]).where(G[base] >= MIN_BASE)
    r_all = (G.pts - G[base]).where(G[base] >= MIN_BASE)
    for s in sorted(G.season.unique()):
        m = G.season.isin([s - 1, s])
        x, r, pid = x_all[m].fillna(0), r_all[m].fillna(0), G.player_id[m]
        cxr = (x * r).groupby(pid).cumsum() - x * r
        cxx = (x * x).groupby(pid).cumsum() - x * x
        o = G.loc[m, ["player_id", "season", "week"]].assign(mu_gamma=(cxr / cxx.where(cxx > 0)).clip(-5, 5), mu_evidence=cxx)
        out.append(o[o.season == s])
    o = pd.concat(out)
    R = F.merge(o, on=["player_id", "season", "week"], how="left")
    R["mu_q"], R["mu_x"] = R.q, R.q * R[base]
    R["mu_gx"] = R.mu_gamma.fillna(0) * R.mu_x
    R.index = F.index
    return R


if __name__ == "__main__" and "--model" in __import__("sys").argv:
    import warnings
    warnings.filterwarnings("ignore")
    from analysis.ml_model import ID, POOL_MIN, feature_sets, fit_predict, metrics, vs
    A = pd.read_pickle(MD.OUT)
    A = A[A.n_hist >= 1].reset_index(drop=True)
    base_feats = feature_sets(A)["avail+qb+cal"]
    F = table()
    R = features(F)
    A = A.merge(R[["player_id", "season", "week", "mu_gamma", "mu_evidence", "mu_q", "mu_x", "mu_gx"]], on=["player_id", "season", "week"], how="left")
    mu = ["mu_gamma", "mu_evidence", "mu_q", "mu_x", "mu_gx"]
    tr, te = A[A.season.between(2021, 2025)], A[A.season == 2026].copy()
    P = te[ID].copy()
    for name, feats in (("base", base_feats), ("+susceptibility", base_feats + mu)):
        pr = fit_predict(tr, te, feats)
        P[f"ens|{name}"], P[f"blend|{name}"] = pr["ensemble"], 0.5 * P.sl + 0.5 * pr["ensemble"]
        print("trained", name, flush=True)
    P = P.dropna(subset=["sl"])
    pool = P[P.sl >= POOL_MIN]
    print(f"\n2026 weeks {int(pool.week.min())}-{int(pool.week.max())}, n={len(pool)}")
    for kind in ("ens", "blend"):
        d_, lo, hi = vs(pool, f"{kind}|+susceptibility", f"{kind}|base")
        print(f"   {kind:6s} MAE {metrics(pool.pts.to_numpy(float), pool[f'{kind}|base'].to_numpy(float))['MAE']:.3f} -> "
              f"{metrics(pool.pts.to_numpy(float), pool[f'{kind}|+susceptibility'].to_numpy(float))['MAE']:.3f}   change {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for pos in MD.POS:
        g = pool[pool.position == pos]
        d_, lo, hi = vs(g, "ens|+susceptibility", "ens|base")
        print(f"      {pos}: {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
