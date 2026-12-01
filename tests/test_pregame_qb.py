import pandas as pd

from analysis.ml_week import fallback_qbs

GAMES = pd.DataFrame({"team": ["SEA", "SF"], "opp": ["SF", "SEA"], "gameday": ["2026-11-29", "2026-11-29"]})
HIST = pd.DataFrame({"player_id": ["darnold", "lock", "lock", "purdy"], "player_display_name": ["Sam Darnold", "Drew Lock", "Drew Lock", "Brock Purdy"],
                     "season": [2026] * 4, "week": [8, 9, 10, 10], "team": ["SEA", "SEA", "SEA", "SF"], "pass_att": [34.0, 28.0, 17.0, 30.0]})
DUMP = {"4943": {"position": "QB", "first_name": "Sam", "last_name": "Darnold", "team": "SEA", "injury_status": "Out"},
        "5854": {"position": "QB", "first_name": "Drew", "last_name": "Lock", "team": "SEA", "injury_status": None},
        "1": {"position": "QB", "first_name": "Brock", "last_name": "Purdy", "team": "SF", "injury_status": None}}
VOL = pd.DataFrame({"sleeper_id": ["4943", "1"], "name": ["Sam Darnold", "Brock Purdy"], "position": ["QB", "QB"], "team": ["SEA", "SF"],
                    "injury_status": ["Out", None], "attempts": [31.9, 33.0]})


def test_ruled_out_starter_is_replaced_by_the_last_available_starter():
    available = pd.DataFrame({"position": ["QB", "WR"], "team": ["SF", "SEA"], "attempts": [33.0, 0.0]})    # SEA's only projected QB was dropped (Out)
    fb = fallback_qbs(GAMES, available, VOL, HIST, DUMP)
    assert fb.team.tolist() == ["SEA"] and fb.player_id.tolist() == ["lock"] and fb.sleeper_id.tolist() == ["5854"]
    assert fb.attempts.iloc[0] == 31.9                                       # the ruled-out QB's projected attempts
    assert fb.opp.iloc[0] == "SF"


def test_no_fallback_when_every_team_has_a_quarterback():
    available = pd.DataFrame({"position": ["QB", "QB"], "team": ["SF", "SEA"], "attempts": [33.0, 31.9]})
    assert fallback_qbs(GAMES, available, VOL, HIST, DUMP).empty


def test_skips_recent_starters_who_are_ruled_out():
    dump = {**DUMP, "5854": {**DUMP["5854"], "injury_status": "IR"}}
    available = pd.DataFrame({"position": ["QB"], "team": ["SF"], "attempts": [33.0]})
    fb = fallback_qbs(GAMES, available, VOL, HIST, dump)
    assert fb.empty                                                          # Lock (weeks 9-10) on IR, Darnold Out: nobody to use


def test_debuting_rookie_counts_as_the_quarterback():
    vol = pd.concat([VOL, pd.DataFrame({"sleeper_id": ["99"], "name": ["Rookie Qb"], "position": ["QB"], "team": ["SEA"], "injury_status": [None],
                                        "attempts": [30.0]})], ignore_index=True)
    available = pd.DataFrame({"position": ["QB"], "team": ["SF"], "attempts": [33.0]})   # the rookie has no nflverse history, so no mapped row
    assert fallback_qbs(GAMES, available, vol, HIST, DUMP).empty


def test_find_players_tolerates_spelling_and_punctuation():
    from nflfp import sleeper
    dump = {"1": {"position": "TE", "first_name": "T.J.", "last_name": "Hockenson", "team": "MIN"},
            "2": {"position": "RB", "first_name": "Jacory", "last_name": "Croskey-Merritt", "team": "WAS"},
            "3": {"position": "WR", "first_name": "Stefon", "last_name": "Diggs", "team": None},
            "4": {"position": "WR", "first_name": "Stefon", "last_name": "Diggs", "team": "WAS"}}
    ids, notes = sleeper.find_players(dump, ["TJ Hockenson", "Jacory Crosky-Merritt", "Stefon Diggs", "Nobody Atall"])
    assert ids == ["1", "2", "4", None]                                       # the Diggs on a team wins; the unknown name keeps its slot
    assert "[closest name]" in notes[1] and "no such player" in notes[3]


def test_ruled_out_back_volume_goes_to_teammates_as_in_games_he_missed():
    from analysis.ml_week import reassign_ruled_out
    feed = pd.DataFrame({"sleeper_id": ["t", "r", "a", "w"], "player_id": ["tuten", "rod", "abd", "wr1"], "name": ["Tuten", "Rodriguez", "Abdullah", "Wr One"],
                         "position": ["RB", "RB", "RB", "WR"], "team": ["JAX"] * 4, "injury_status": ["Out", None, None, None],
                         "carries": [15.0, 7.0, 1.0, 0.0], "targets": [3.0, 1.0, 0.0, 8.0], "attempts": [0.0] * 4,
                         "sl_rush_yds": [63.0, 30.0, 4.0, 0.0], "sl_rush_tds": [0.4, 0.35, 0.02, 0.0], "sl_rec_yds": [20.0, 6.0, 0.0, 60.0],
                         "sl_receptions": [2.4, 0.8, 0.0, 5.0], "sl_rec_tds": [0.1, 0.02, 0.0, 0.4]})
    hist = pd.DataFrame({"player_id": ["tuten", "rod", "abd", "rod", "abd", "wr1"], "season": [2026] * 6, "week": [11, 11, 11, 12, 12, 12],
                         "team": ["JAX"] * 6, "carries": [10.0, 4.0, 0.0, 12.0, 8.0, 0.0], "targets": [2.0, 1.0, 0.0, 1.0, 2.0, 9.0]})
    fix, notes = reassign_ruled_out(feed, hist, 2026, 13, {})
    f = fix.set_index("player_id")
    assert abs(f.carries_extra.sum() - 15.0) < 1e-9 and abs(f.targets_extra.sum() - 3.0) < 1e-9     # all of his volume is handed on
    assert abs(f.at["rod", "carries_extra"] - 15.0 * 12 / 20) < 1e-9                                  # week 12 (missed): Rodriguez 12 of 20 RB carries
    assert abs(f.at["rod", "sl_extra"] - (f.at["rod", "carries_extra"] * (0.1 * 30 + 6 * 0.35) / 7 + f.at["rod", "targets_extra"] * (0.1 * 6 + 0.5 * 0.8 + 6 * 0.02) / 1)) < 1e-9
    assert "tuten" not in f.index and "as in the 1 game he missed" in notes[0]


def test_ruled_out_player_who_missed_nothing_is_split_by_projection():
    from analysis.ml_week import reassign_ruled_out
    feed = pd.DataFrame({"sleeper_id": ["x", "y", "z"], "player_id": ["x", "y", "z"], "name": ["X", "Y", "Z"], "position": ["WR", "WR", "TE"], "team": ["T"] * 3,
                         "injury_status": ["Out", None, None], "carries": [0.0] * 3, "targets": [6.0, 6.0, 3.0], "attempts": [0.0] * 3,
                         "sl_rush_yds": [0.0] * 3, "sl_rush_tds": [0.0] * 3, "sl_rec_yds": [50.0, 50.0, 20.0], "sl_receptions": [4.0, 4.0, 2.0], "sl_rec_tds": [0.3, 0.3, 0.1]})
    hist = pd.DataFrame({"player_id": ["x", "y", "z"], "season": [2026] * 3, "week": [12] * 3, "team": ["T"] * 3, "carries": [0.0] * 3, "targets": [7.0, 6.0, 3.0]})
    fix, notes = reassign_ruled_out(feed, hist, 2026, 13, {})
    f = fix.set_index("player_id")
    assert abs(f.at["y", "targets_extra"] - 4.0) < 1e-9 and abs(f.at["z", "targets_extra"] - 2.0) < 1e-9 and "proportion" in notes[0]


def test_note_adds_up_carries_and_targets_for_the_same_player():
    from analysis.ml_week import reassign_ruled_out
    feed = pd.DataFrame({"sleeper_id": ["t", "r"], "player_id": ["tuten", "rod"], "name": ["Tuten", "Rodriguez"], "position": ["RB", "RB"], "team": ["JAX"] * 2,
                         "injury_status": ["Out", None], "carries": [15.0, 7.0], "targets": [3.0, 1.0], "attempts": [0.0] * 2, "sl_rush_yds": [63.0, 30.0],
                         "sl_rush_tds": [0.4, 0.35], "sl_rec_yds": [20.0, 6.0], "sl_receptions": [2.4, 0.8], "sl_rec_tds": [0.1, 0.02]})
    hist = pd.DataFrame({"player_id": ["rod"], "season": [2026], "week": [12], "team": ["JAX"], "carries": [12.0], "targets": [1.0]})
    fix, notes = reassign_ruled_out(feed, hist, 2026, 13, {})
    assert f"Rodriguez +{fix.sl_extra.iloc[0]:.1f}" in notes[0]
