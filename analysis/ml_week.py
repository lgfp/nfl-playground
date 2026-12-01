"""Every model we tested, run on one upcoming week for a Sleeper user's roster.

For a week that has not been played, the feature table has no rows, so pre-game rows are created: one per player Sleeper projects who is not ruled out (Out / IR),
with the opponent and kickoff date from the schedule and the team's likely QB taken from Sleeper's projected attempts. Every input is then computed exactly as for a
played game, from earlier games only. Models are trained on 2021-25, as in the backtests.

    uv run python -m analysis.ml_week <username> [week] [--add "Name,Name"] [--ftn-dir PATH | --no-ftn]

FTN's DVOA / DYAR exports are an optional extra input (analysis/ftn.py): used when found in data/ftn/ (or --ftn-dir / FTN_DIR), ignored otherwise.
"""
from __future__ import annotations

import itertools
import sys
import warnings

import numpy as np
import pandas as pd

from analysis import ftn, ml_data as MD
from analysis.ml_model import SL_FEATS, feature_sets, fit_predict, gbm
from nflfp import attribution as A, data, league, sleeper

warnings.filterwarnings("ignore")
SEASON = 2026


def map_to_nflverse(vol: pd.DataFrame, known: pd.DataFrame, dump: dict) -> pd.Series:
    """Sleeper id -> nflverse player_id: Sleeper's gsis id / name + team + position first, then name + position when that is unambiguous."""
    pid = vol.sleeper_id.map(sleeper.map_ids(dump, known, vol.sleeper_id))
    k = known.assign(key=known.player_display_name.map(sleeper.norm))
    uniq = k.groupby(["key", "position"]).player_id.agg(["first", "size"])
    uniq = uniq[uniq["size"] == 1]["first"]
    miss = pid.isna()
    pid[miss] = [uniq.get((sleeper.norm(n), pos)) for n, pos in zip(vol.name[miss], vol.position[miss])]
    return pid


def fallback_qbs(games: pd.DataFrame, v: pd.DataFrame, vol: pd.DataFrame, d: pd.DataFrame, dump: dict, season: int = SEASON) -> pd.DataFrame:
    """Rows for teams that would otherwise have no quarterback: Sleeper projects none who is available (its projected starter was ruled out and no
    backup is projected). Without one, every teammate looks like he has a brand-new QB. The stand-in is the team's most recent main passer (this season
    or last) who is not ruled out, given the ruled-out QB's projected attempts (else the team's average over its last 3 games).
    games: team, opp, gameday of the week; v: the available, mapped rows so far; vol: the full projection feed."""
    avail = vol[(vol.position == "QB") & (vol.attempts > 0) & ~vol.injury_status.isin(sleeper.OUT_STATUSES)]
    have = set(v[(v.position == "QB") & (v.attempts > 0)].team) | set(avail.team)     # incl. projected QBs with no history yet (a debuting rookie)
    status = {}
    for sid, p in dump.items():
        if p.get("position") == "QB":
            status[(sleeper.norm(f'{p.get("first_name", "")} {p.get("last_name", "")}'), sleeper.TEAM.get(p.get("team"), p.get("team")))] = (sid, p.get("injury_status"))
    x = d[d.season.isin([season - 1, season]) & (d.pass_att > 0)].sort_values(["season", "week", "pass_att"])
    starters = x.groupby(["season", "week", "team"]).tail(1).sort_values(["season", "week"], ascending=False)
    rows = []
    for g in games[~games.team.isin(have)].itertuples():
        for r in starters[starters.team == g.team].itertuples():
            sid, st = status.get((sleeper.norm(r.player_display_name), g.team), (None, None))
            if st in sleeper.OUT_STATUSES:
                continue
            out_att = vol[(vol.team == g.team) & (vol.position == "QB")].attempts
            att = float(out_att.max()) if len(out_att) and out_att.max() > 0 else float(starters[starters.team == g.team].pass_att.head(3).mean())
            rows.append(dict(sleeper_id=sid, name=r.player_display_name, position="QB", team=g.team, injury_status=st, attempts=att,
                             player_id=r.player_id, opp=g.opp, gameday=g.gameday))
            print(f"{g.team}: Sleeper projects no available QB; using {r.player_display_name} (main passer in week {r.week} of {r.season}), {att:.0f} attempts")
            break
    return pd.DataFrame(rows)


def pregame_rows(d: pd.DataFrame, week: int, vol: pd.DataFrame, dump: dict):
    """Placeholder rows (all stats zero) for the players expected to play in `week`."""
    sched = pd.read_csv(".cache/games.csv", low_memory=False)
    sched = sched[(sched.season == SEASON) & (sched.week == week) & (sched.game_type == "REG")]
    g = pd.concat([sched.assign(team=sched.home_team, opp=sched.away_team), sched.assign(team=sched.away_team, opp=sched.home_team)])[["team", "opp", "gameday"]]
    known = d[d.season == SEASON].sort_values("week").groupby("player_id")[["player_display_name", "team", "position"]].last().reset_index()
    v = vol.copy()
    v["player_id"] = map_to_nflverse(v, known, dump)
    out_ids = set(v[v.injury_status.isin(sleeper.OUT_STATUSES)].sleeper_id)
    v = v.merge(g, on="team", how="inner")                              # teams on a bye drop out
    unmapped = v[v.player_id.isna() & ~v.sleeper_id.isin(out_ids)]
    v = v[v.player_id.notna() & ~v.sleeper_id.isin(out_ids)].drop_duplicates("player_id")
    fb = fallback_qbs(g, v, vol, d, dump)
    if len(fb):
        v = pd.concat([v, fb], ignore_index=True).drop_duplicates("player_id", keep="first")
    ph = pd.DataFrame(0.0, index=range(len(v)), columns=d.columns)
    ph["player_id"], ph["player_display_name"], ph["position"] = v.player_id.to_numpy(), v.name.to_numpy(), v.position.to_numpy()
    ph["team"], ph["opp"], ph["season"], ph["week"] = v.team.to_numpy(), v.opp.to_numpy(), SEASON, week
    ph["pass_att"] = v.attempts.to_numpy()                              # lets the QB of the game be identified
    ph[["snap_pct", "carry_share"]] = np.nan
    ph["day"] = (pd.to_datetime(v.gameday.to_numpy()) - pd.Timestamp("2020-01-01")).days.astype(float)
    ph["pts"], ph["pts_notd"] = np.nan, np.nan
    return ph, known, unmapped


def reassign_ruled_out(v: pd.DataFrame, d: pd.DataFrame, season: int, week: int, dump: dict, sc=None) -> tuple[pd.DataFrame, list[str]]:
    """Sleeper's feed can keep projecting a player after he is ruled out (early in the week it often does), which leaves his teammates
    under-projected. His projected carries go to available teammates at his position and his targets to the available RB / WR / TE, split the way
    the team split them in the games he missed this season (last 4), else in proportion to Sleeper's own projections; each teammate's extra volume
    is scored at his own projected rate per carry / target (the ruled-out player's rate if the teammate has almost none). Quarterbacks are left to
    the backup fallback (fallback_qbs). v: the feed (A.sleeper_volume) with nflverse `player_id`. Returns (player_id, sl_extra, td_extra,
    carries_extra, targets_extra) and one note per team."""
    from nflfp.model import Scoring
    sc = sc or Scoring()
    v = v[v.player_id.notna()].copy()
    v["out"] = v.injury_status.isin(sleeper.OUT_STATUSES) | v.sleeper_id.map(lambda x: (dump.get(x) or {}).get("injury_status")).isin(sleeper.OUT_STATUSES)
    safe = lambda a, b: a / b if b >= 0.5 else np.nan
    rate = {"carries": lambda r: (safe(sc.yard * r.sl_rush_yds + sc.td * r.sl_rush_tds, r.carries), safe(r.sl_rush_tds, r.carries)),
            "targets": lambda r: (safe(sc.yard * r.sl_rec_yds + sc.ppr * r.sl_receptions + sc.td * r.sl_rec_tds, r.targets), safe(r.sl_rec_tds, r.targets))}
    hist = d[(d.season == season) & (d.week < week)]
    stat_col = {"carries": "carries", "targets": "targets"}
    extra, notes = {}, []
    for o in v[v.out & (v.position != "QB") & ((v.carries >= 1) | (v.targets >= 1))].itertuples():
        team = v[(v.team == o.team) & ~v.out]
        h_team = hist[hist.team == o.team]
        played = set(hist[(hist.player_id == o.player_id) & (hist.team == o.team)].week)
        missed = sorted(set(h_team.week) - played)[-4:] if played else []
        moved = []
        for stat in ("carries", "targets"):
            amount = getattr(o, stat)
            if amount < 0.5:
                continue
            rec = team[team.position == o.position] if stat == "carries" else team[team.position.isin(["RB", "WR", "TE"])]
            if rec.empty:
                continue
            hw = h_team[h_team.week.isin(missed) & h_team.player_id.isin(rec.player_id)].groupby("player_id")[stat_col[stat]].sum()
            if missed and hw.sum() > 0:
                w = rec.player_id.map(hw).fillna(0.0) / hw.sum()
                how = f"as in the {len(missed)} game{'s' if len(missed) > 1 else ''} he missed"
            else:
                w = rec[stat] / rec[stat].sum() if rec[stat].sum() > 0 else pd.Series(1 / len(rec), index=rec.index)
                how = "in proportion to Sleeper's projections"
            o_pts, o_td = rate[stat](o)
            for r, wi in zip(rec.itertuples(), w):
                if wi <= 0:
                    continue
                pts, td = rate[stat](r)
                pts, td = (o_pts if np.isnan(pts) else pts), (o_td if np.isnan(td) else td)
                e = extra.setdefault(r.player_id, dict(sl_extra=0.0, td_extra=0.0, carries_extra=0.0, targets_extra=0.0))
                e["sl_extra"] += amount * wi * (0.0 if np.isnan(pts) else pts)
                e["td_extra"] += amount * wi * (0.0 if np.isnan(td) else td)
                e[f"{stat}_extra"] += amount * wi
                moved.append((r.name, amount * wi * (0.0 if np.isnan(pts) else pts)))
        if moved:
            tot = pd.DataFrame(moved, columns=["who", "pts"]).groupby("who").pts.sum().sort_values(ascending=False)   # a player can get carries and targets
            notes.append(f"{o.team}: Sleeper still projects ruled-out {o.name} ({o.carries:.1f} carries, {o.targets:.1f} targets); moved {how}: "
                         + ", ".join(f"{n} +{x:.1f}" for n, x in tot.items() if x >= 0.3))
    out = pd.DataFrame([{"player_id": k, **x} for k, x in extra.items()], columns=["player_id", "sl_extra", "td_extra", "carries_extra", "targets_extra"])
    return out, notes


def pregame_features(week: int, vol: pd.DataFrame, dump: dict):
    d = MD.raw_table()
    ph, known, unmapped = pregame_rows(d, week, vol, dump)
    d2 = pd.concat([d, ph], ignore_index=True).sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    base = ph[["player_id", "player_display_name", "position", "season", "week", "team", "opp", "pts", "pts_notd"]]
    f = base.merge(MD._player_features(d2, SEASON), on=["player_id", "season", "week"], how="left")
    f = f.merge(MD._team_context(d2, SEASON).drop(columns=["team", "opp", "position"]), on=["player_id", "season", "week"], how="left")
    f = f.merge(MD._availability(d2, SEASON).drop(columns="team"), on=["player_id", "season", "week"], how="left")
    f = f.merge(MD._quarterback(d2, SEASON), on=["player_id", "season", "week"], how="left")
    form = f[f.player_id == f.qb_id][["season", "week", "team"] + MD.QB_FORM].rename(columns={c: f"qbs_{c}" for c in MD.QB_FORM}).drop_duplicates(["season", "week", "team"])
    f = f.merge(form, on=["season", "week", "team"], how="left").drop(columns="qb_id")
    sched = pd.read_csv(".cache/games.csv", low_memory=False)
    sched = sched[(sched.season == SEASON) & (sched.week == week) & (sched.game_type == "REG")]
    h = sched.assign(team=sched.home_team, home=1.0, fav=sched.spread_line, implied=sched.total_line / 2 + sched.spread_line / 2)
    a = sched.assign(team=sched.away_team, home=0.0, fav=-sched.spread_line, implied=sched.total_line / 2 - sched.spread_line / 2)
    veg = pd.concat([h, a])[["season", "week", "team", "home", "fav", "implied", "total_line"]]
    f = f.merge(veg, on=["season", "week", "team"], how="left")
    sl = MD.sleeper_points(SEASON, week, known, dump)
    f = f.merge(sl, on=["player_id", "season", "week"], how="left")
    vm = vol.assign(player_id=map_to_nflverse(vol, known, dump))
    fix, notes = reassign_ruled_out(vm, d, SEASON, week, dump)          # Sleeper projections that still count ruled-out players
    for n in notes:
        print(n)
    f = f.merge(fix, on="player_id", how="left")
    f["sl_raw"] = f.sl
    has = f.sl.notna()
    for c, e in (("sl", "sl_extra"), ("sl_tds", "td_extra"), ("sl_carries", "carries_extra"), ("sl_targets", "targets_extra")):
        f.loc[has, c] = f.loc[has, c] + f.loc[has, e].fillna(0.0)
    f = f.drop(columns=["sl_extra", "td_extra", "carries_extra", "targets_extra"])
    f = pd.concat([f, pd.DataFrame({f"is_{p}": (f.position == p).astype(float) for p in MD.POS})], axis=1)
    return f, unmapped


def best_lineup(df: pd.DataFrame, col: str):
    """QB, RB, RB, WR, WR, TE, FLEX, FLEX with the highest total of `col`; returns (total, set of names)."""
    pos = {p: df[df.position == p].sort_values(col, ascending=False) for p in MD.POS}
    best = (-1.0, None)
    qb = pos["QB"].head(1)
    if qb.empty:
        return best
    skill = df[df.position.isin(["RB", "WR", "TE"]) & df[col].notna()].sort_values(col, ascending=False).head(11)
    for combo in itertools.combinations(skill.index, 7):
        c = skill.loc[list(combo)]
        if (c.position == "RB").sum() >= 2 and (c.position == "WR").sum() >= 2 and (c.position == "TE").sum() >= 1:
            tot = c[col].sum() + float(qb[col].iloc[0])
            if tot > best[0]:
                best = (tot, set(c.name_) | set(qb.name_))
    return best


def week_rows(week: int, refresh: bool = False, max_age_h: float = 6.0) -> pd.DataFrame:
    """Pre-game rows for every projected player of the week with the ensemble's and Sleeper's projections (cached for a few hours)."""
    import time
    from pathlib import Path
    cache = Path(f".cache/ml_week_{SEASON}_{week}{ftn.tag()}.pkl")
    if cache.exists() and not refresh and (time.time() - cache.stat().st_mtime) / 3600 < max_age_h:
        return pd.read_pickle(cache)
    dump = sleeper.load_players()
    vol = A.sleeper_volume(SEASON, week)
    F, _ = pregame_features(week, vol, dump)
    hist = pd.read_pickle(MD.OUT)
    hist = hist[hist.n_hist >= 1].reset_index(drop=True)
    feats = feature_sets(hist)["avail+qb+cal"]
    te = F[F.n_hist >= 1].copy()
    feats, (hist, te), note = ftn.add(feats, hist, te)                  # optional proprietary inputs: unchanged when not found
    print(note)
    pr = fit_predict(hist[hist.season.between(2021, 2025)], te, feats)
    for c in pr:
        te[c] = pr[c]
    te["blend"] = np.where(te.sl.notna(), 0.5 * te.sl + 0.5 * te.ensemble, np.nan)
    pw = data.load_player_weeks(SEASON)
    known = pw[pw.position.isin(MD.POS)].sort_values("week").groupby("player_id")[["player_display_name", "team", "position"]].last().reset_index()
    te["sleeper_id"] = te.player_id.map(dict(zip(map_to_nflverse(vol, known, dump), vol.sleeper_id)))
    te.to_pickle(cache)
    return te


if __name__ == "__main__":
    pd.options.display.width = 250
    sys.argv = ftn.from_argv(sys.argv)
    sys.argv, add = sleeper.pop_option(sys.argv, "--add")                # free agents to compare with the roster: --add "Name,Name"
    user = sys.argv[1]
    week = int(sys.argv[2]) if len(sys.argv) > 2 else sleeper.get("state/nfl")["week"]
    uid = sleeper.user_id(user)
    lg = sleeper.get(f"user/{uid}/leagues/nfl/{SEASON}")[0]
    scoring, _ = league.scoring_from_league(lg["scoring_settings"])
    dump = sleeper.load_players()
    vol = A.sleeper_volume(SEASON, week)
    F, unmapped = pregame_features(week, vol, dump)
    print(f"week {week}: {len(F)} pre-game rows built (players Sleeper projects who are not Out/IR); {len(unmapped)} projected players could not be matched to nflverse")
    hist = pd.read_pickle(MD.OUT)
    hist = hist[hist.n_hist >= 1].reset_index(drop=True)
    feats = feature_sets(hist)["avail+qb+cal"]
    miss = [c for c in feats if c not in F.columns]
    assert not miss, f"missing inputs: {miss}"
    feats, (hist, F), note = ftn.add(feats, hist, F)                    # optional proprietary inputs: unchanged when not found
    print(note)
    print("inputs:", len(feats), "| rows with at least one earlier game since last season:", int((F.n_hist >= 1).sum()), "of", len(F))
    tr = hist[hist.season.between(2021, 2025)]
    te = F[F.n_hist >= 1].copy()
    pr = fit_predict(tr, te, feats)
    for c in pr:
        te[c] = pr[c]
    te["blend"] = np.where(te.sl.notna(), 0.5 * te.sl + 0.5 * te.ensemble, np.nan)
    trs = tr[tr.sl.notna()]
    sf = feats + SL_FEATS
    ok = te.sl.notna()
    te.loc[ok, "stacked"] = np.mean([gbm("squared_error", s).fit(trs[sf], trs.pts).predict(te.loc[ok, sf]) for s in range(3)], axis=0).clip(min=0)
    te.to_pickle("/tmp/ml_week_rows.pkl")

    # the hand-built modules 1-4
    from analysis.week_players import project
    hb, _ = project(SEASON, week, scoring, active_only=False)
    hb2, _ = project(SEASON, week, scoring, active_only=True)
    hb_map = dict(zip(hb.sleeper_id, hb.total_pts))
    hb2_map = dict(zip(hb2.sleeper_id, hb2.total_pts))
    vm = vol.assign(player_id=map_to_nflverse(vol, MD.raw_table().query("season == @SEASON").sort_values("week").groupby("player_id")[["player_display_name", "team", "position"]].last().reset_index(), dump))
    sid_of = dict(zip(vm.player_id, vm.sleeper_id))
    te["sleeper_id"] = te.player_id.map(sid_of)
    te["modules"] = te.sleeper_id.map(hb_map)
    te["modules_active"] = te.sleeper_id.map(hb2_map)
    te.to_pickle("/tmp/ml_week_rows.pkl")

    # roster
    rosters = sleeper.get(f"league/{lg['league_id']}/rosters")
    me = next(r for r in rosters if r["owner_id"] == uid)
    extra = []
    if add:
        extra, notes = sleeper.find_players(dump, add.split(","))
        owner = {u["user_id"]: u["metadata"].get("team_name") or u["display_name"] for u in sleeper.get(f"league/{lg['league_id']}/users")}
        held = {pid: owner.get(r["owner_id"], "another team") for r in rosters for pid in (r["players"] or []) + (r.get("taxi") or [])}
        print("added:", "; ".join(n + ("" if i is None else f" - on {held[i]}'s roster" if i in held and i not in me["players"] else " - free agent" if i not in held
                                            else " - already yours") for n, i in zip(notes, extra)))
        extra = [i for i in extra if i is not None and i not in me["players"]]
    mu = sleeper.get(f"league/{lg['league_id']}/matchups/{week}")
    mine = next((x for x in mu if x["roster_id"] == me["roster_id"]), None)
    starters = set(mine["starters"]) if mine else set(me["starters"])
    rows, none = [], []
    for sid in list(me["players"]) + extra:
        p = dump.get(sid, {})
        if p.get("position") not in MD.POS:
            continue
        name = f'{p.get("first_name")} {p.get("last_name")}' + (" (add)" if sid in extra else "")
        r = te[te.sleeper_id == sid]
        if r.empty:
            none.append(f'{name} ({p.get("position")} {p.get("team")}, {p.get("injury_status") or "no status"}{", taxi" if sid in (me.get("taxi") or []) else ""})')
            continue
        r = r.iloc[0]
        rows.append(dict(name_=name, position=r.position, team=r.team, opp=r.opp, start=("S" if sid in starters else "add" if sid in extra else ""), status=p.get("injury_status") or "",
                         sleeper=r.sl, modules=r.modules, modules_active=r.modules_active, ridge=r.ridge, trees=r.trees, trees_poisson=r.trees_poisson,
                         neural_net=r.neural_net, ensemble=r.ensemble, blend=r.blend, stacked=r.stacked))
    R = pd.DataFrame(rows)
    cols = ["sleeper", "modules", "modules_active", "ridge", "trees", "trees_poisson", "neural_net", "ensemble", "blend", "stacked"]
    R["avg_all"] = R[cols].mean(axis=1)
    R["spread"] = R[cols].max(axis=1) - R[cols].min(axis=1)
    R = R.sort_values("avg_all", ascending=False).reset_index(drop=True)
    R.to_pickle("/tmp/ml_week_roster.pkl")
    print(f"\n{lg['name']}, week {week}, scoring {scoring}\n")
    print(R.rename(columns={"name_": "player", "start": "S", "trees_poisson": "trees_poi", "neural_net": "nn", "modules_active": "mod_act"}).to_string(float_format="{:.1f}".format))
    print("\nno projection:", "; ".join(none) or "none")
    print("\nbest lineup by each model (QB, 2 RB, 2 WR, TE, 2 FLEX), sum of that model's points:")
    for c in cols + ["avg_all"]:
        tot, names = best_lineup(R.rename(columns={}).assign(name_=R.name_), c)
        print(f"  {c:15s} {tot:6.1f} | " + (", ".join(sorted(names)) if names else "no legal lineup"))
    print("\ncurrent starters:", ", ".join(sorted(R[R.start == "S"].name_)))
