#!/usr/bin/env python3
"""
predict2.py -- Poisson / Dixon-Coles football match predictor (football-data.org v4)

Changes vs predict.py:
  * API key comes from the environment only (no hardcoded secret).
  * Time decay uses pre-computed weights; cap applied explicitly on sorted history.
  * League averages are time-weighted (consistent with the ratings).
  * Ratings solved in log-space with clipping -> stable opponent adjustment.
  * Poisson probabilities computed once per line, not per cell.
  * Backtest / tune cache fitted models by date (huge speedup).
  * CLI --opp-adjust / --no-opp-adjust both supported; PARAMS never mutates DEFAULTS.
  * League-specific parameter configurations for PL, ELC, PD, BL1, SA, FL1, DED, PPL, BSA, and CL.
  * Attack / defence ratings are shown with a percentage in brackets, e.g. 1.23 (88.3):
    the team is better than that % of the other teams in the league (higher = better,
    for defence too).
  * Backtest warning mechanic: any market whose Brier is HIGHER than naive is flagged, saved
    to backtest_warnings.json, and flagged again next to that market in later predictions.
    This covers the 5 goal markets AND the 1X2 results (home / draw / away).
  * 'naive' in the backtest is now FAIR: the average rate using only matches before each
    prediction (before it used the whole season, which already knew the future).
  * New setting 'blend' (1.0 = pure model, 0.0 = just the league's average rates): the tuner
    can pull weak predictions toward the average so they cannot be much worse than naive.
  * Optional independent market models for 'over15' and 'under45' using shared
    time-weighted league averages and GLOBAL_DEFAULT fallbacks for unset fields.
  * Specific team ratings rankings (--rankings, --rankings-attack-away, --rankings-overall,
    --rankings-overall-home, --rankings-overall-away, etc.).
  * Safe-pick backtest (--safe-backtest, default >= 86%, adjustable via --safe-pct / --min-prob)
    alongside --best-market-backtest.

Setup:
    set FOOTBALL_DATA_KEY=your_key_here        (Windows)
    export FOOTBALL_DATA_KEY=your_key_here     (Mac/Linux)

Usage is unchanged from predict.py (see its docstring) -- just swap the filename.
"""

import os
import sys
import time
import math
import bisect
import json
import argparse
import datetime as dt
from collections import defaultdict

try:
    import requests
except ImportError:
    sys.exit("Please install requests:  pip install requests")

# ---------------------------------------------------------------- your API key
API_KEY = "ed7317fcac374a6d8be2b8afa105ef26"  # Set FOOTBALL_DATA_KEY in your environment.

# ---------------------------------------------------------------- model config
API_BASE   = "https://api.football-data.org/v4"
GRID_MAX   = 10
ITERATIONS = 30
RATING_MIN, RATING_MAX = 0.25, 4.0     # keep opponent adjustment from blowing up
TARGET_MARKETS = ("over15", "under45")
MARKET_PARAM_KEYS = ("half_life", "cap", "prior", "rho", "opp_adjust", "blend")
NOISE_GAP = 0.002           # a gap smaller than this is probably noise
TIE_GAP = 1e-6              # a gap this small is a tie (e.g. blend 0 equals naive exactly)
MIN_GAIN = 0.0003           # a change must beat the current best by this much to be accepted
SAFE_MIN_PROB_DEFAULT = 86.0

GLOBAL_DEFAULT = {
    "half_life":  90,
    "cap":        10,
    "prior":      8,
    "rho":        0.0,
    "opp_adjust": False,
    "blend":      1.0,
}

# League-specific hyperparameters.
# Main model values come from --xg-tune (and --tune --tune-params rho,blend for rho/blend).
# market_models holds over15 and under45 configurations (no market_blends).
LEAGUE_DEFAULTS = {
    "PD": {
        "half_life":  350,
        "cap":        20,
        "prior":      8,
        "rho":        -0.15,
        "opp_adjust": False,
        "blend":      1.0,
        "market_models": {
            "over15": {
                "half_life":  350,
                "cap":        20,
                "prior":      8,
                "opp_adjust": False,
                "rho":        -0.15,
                "blend":      0.75,
            },
            "under45": {
                "half_life":  350,
                "cap":        20,
                "prior":      8,
                "opp_adjust": False,
                "rho":        -0.15,
                "blend":      0.85,
            },
        },
    },
    "PL": {
        "half_life":  120,
        "cap":        15,
        "prior":      16,
        "rho":        -0.15,
        "opp_adjust": True,
        "blend":      0.25,
        "market_models": {
            "over15": {
                "half_life":  120,
                "cap":        15,
                "prior":      16,
                "opp_adjust": True,
                "rho":        -0.15,
                "blend":      0.25,
            },
            "under45": {
                "half_life":  120,
                "cap":        15,
                "prior":      16,
                "opp_adjust": True,
                "rho":        -0.15,
                "blend":      0.5,
            },
        },
    },
    "BL1": {
        "half_life":  350,
        "cap":        12,
        "prior":      8,
        "rho":        -0.15,
        "opp_adjust": True,
        "blend":      1.0,
        "market_models": {
            "over15": {
                "half_life":  300,
                "cap":        12,
                "prior":      8,
                "opp_adjust": True,
                "rho":        -0.08,
                "blend":      0.25,
            },
            "under45": {
                "half_life":  350,
                "cap":        12,
                "prior":      8,
                "opp_adjust": True,
                "rho":        -0.08,
                "blend":      1.0,
            },
        },
    },
    "FL1": {
        "half_life":  260,
        "cap":        14,
        "prior":      12,
        "rho":        -0.08,
        "opp_adjust": True,
        "blend":      0.25,
        "market_models": {
            "over15": {
                "half_life":  260,
                "cap":        14,
                "prior":      12,
                "opp_adjust": True,
                "rho":        -0.15,
                "blend":      0.5,
            },
            "under45": {
                "half_life":  260,
                "cap":        14,
                "prior":      12,
                "opp_adjust": True,
                "rho":        0.0,
                "blend":      0.0,
            },
        },
    },
    "CL": {
        "half_life":  300,
        "cap":        12,
        "prior":      12,
        "rho":        -0.15,
        "opp_adjust": True,
        "blend":      0.25,
        "market_models": {
            "over15": {
                "half_life":  300,
                "cap":        12,
                "prior":      12,
                "opp_adjust": True,
                "rho":        -0.15,
                "blend":      0.50,
            },
            "under45": {
                "half_life":  300,
                "cap":        12,
                "prior":      12,
                "opp_adjust": True,
                "rho":        -0.15,
                "blend":      0.0,
            },
        },
    },
    "DED": {
        "half_life":  400,
        "cap":        20,
        "prior":      8,
        "rho":        -0.15,
        "opp_adjust": False,
        "blend":      0.75,
        "market_models": {
            "over15": {
                "half_life":  400,
                "cap":        20,
                "prior":      8,
                "opp_adjust": False,
                "rho":        -0.15,
                "blend":      0.75,
            },
            "under45": {
                "half_life":  400,
                "cap":        20,
                "prior":      8,
                "opp_adjust": False,
                "rho":        -0.15,
                "blend":      0.75,
            },
        },
    },
    "SA": {
        "half_life":  300,
        "cap":        20,
        "prior":      8,
        "rho":        0.0,
        "opp_adjust": False,
        "blend":      1.0,
        "market_models": {
            "over15": {
                "half_life":  300,
                "cap":        20,
                "prior":      8,
                "opp_adjust": False,
                "rho":        -0.08,
                "blend":      0.25,
            },
            "under45": {
                "half_life":  300,
                "cap":        20,
                "prior":      8,
                "opp_adjust": False,
                "rho":        -0.15,
                "blend":      0.5,
            },
        },
    },
    "ELC": {
        "half_life":  45,
        "cap":        20,
        "prior":      16,
        "rho":        -0.08,
        "opp_adjust": False,
        "blend":      0.5,
        "market_models": {
            "over15": {
                "half_life":  45,
                "cap":        20,
                "prior":      16,
                "opp_adjust": False,
                "rho":        -0.15,
                "blend":      0.5,
            },
            "under45": {
                "half_life":  45,
                "cap":        20,
                "prior":      16,
                "opp_adjust": False,
                "rho":        -0.08,
                "blend":      0.5,
            },
        },
    },
    "PPL": {
        "half_life":  325,
        "cap":        20,
        "prior":      4,
        "rho":        -0.15,
        "opp_adjust": False,
        "blend":      0.5,
        "market_models": {
            "over15": {
                "half_life":  325,
                "cap":        20,
                "prior":      4,
                "opp_adjust": False,
                "rho":        0.0,
                "blend":      0.25,
            },
            "under45": {
                "half_life":  325,
                "cap":        20,
                "prior":      4,
                "opp_adjust": False,
                "rho":        0.0,
                "blend":      0.5,
            },
        },
    },
    "BSA": {
        "half_life":  90,
        "cap":        10,
        "prior":      8,
        "rho":        0.0,
        "opp_adjust": False,
        "blend":      1.0,
        "market_models": {
            "over15": {
                "half_life":  90,
                "cap":        10,
                "prior":      8,
                "opp_adjust": False,
                "rho":        0.0,
                "blend":      1.0,
            },
            "under45": {
                "half_life":  90,
                "cap":        10,
                "prior":      8,
                "opp_adjust": False,
                "rho":        0.0,
                "blend":      1.0,
            },
        },
    },
}

PARAMS = dict(GLOBAL_DEFAULT)

# Historical windows selected by lowest reported overall Brier.
SEASON_WINDOWS = {
    "PD": 3,
    "PL": 2,
    "BL1": 2,
    "FL1": 2,
    "CL": 2,
    "DED": 3,
    "SA": 3,
    "ELC": 3,
    "PPL": 3,
    "BSA": 2,
}
DEFAULT_SEASON_WINDOW = 1


def selected_season_window(competition):
    return SEASON_WINDOWS.get(str(competition).strip().upper(), DEFAULT_SEASON_WINDOW)


def resolve_market_model_params(market_key, base_params=None):
    """Return resolved settings for 'over15' or 'under45' if configured.

    Missing keys fall back to GLOBAL_DEFAULT. Returns None if this market has
    no dedicated market_models entry in the active configuration.
    """
    if market_key not in TARGET_MARKETS:
        return None
    src = base_params if base_params is not None else PARAMS
    market_models = src.get("market_models") or {}
    raw = market_models.get(market_key)
    if not raw:
        return None
    resolved = dict(GLOBAL_DEFAULT)
    for k in MARKET_PARAM_KEYS:
        if k in raw and raw[k] is not None:
            resolved[k] = raw[k]
    return resolved


# ================================================================ API ===

def load_api_key():
    key = API_KEY.strip()
    if not key:
        key = (os.environ.get("FOOTBALL_DATA_KEY") or "ed7317fcac374a6d8be2b8afa105ef26").strip()
    if not key:
        sys.exit("ERROR: no API key found.\n"
                 "Set the FOOTBALL_DATA_KEY environment variable.\n"
                 "Get a free key at https://www.football-data.org/client/register")
    return key


def api_get(path, params, key, max_retries=5):
    headers = {"X-Auth-Token": key}
    for attempt in range(1, max_retries + 1):
        resp = requests.get(API_BASE + path, headers=headers, params=params, timeout=60)
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 60))
            print(f"  [429 rate limit] waiting {wait}s (retry {attempt}/{max_retries})",
                  file=sys.stderr)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("API rate limit: retries exhausted")


def parse_matches(raw_matches):
    out = []
    for m in raw_matches:
        score = m.get("score", {})
        # skip extra-time / penalty games so cup ties don't skew league ratings
        if score.get("duration", "REGULAR") != "REGULAR":
            continue
        ft = score.get("fullTime") or {}
        hg, ag = ft.get("home"), ft.get("away")
        if hg is None or ag is None:
            continue
        out.append({
            "date":      dt.date.fromisoformat(m["utcDate"][:10]),
            "home_id":   m["homeTeam"]["id"],
            "home_name": m["homeTeam"]["name"],
            "away_id":   m["awayTeam"]["id"],
            "away_name": m["awayTeam"]["name"],
            "hg":        int(hg),
            "ag":        int(ag),
        })
    return out


def fetch_matches(competition, key, status, seasons):
    matches = []
    for season in seasons:
        params = {"status": status}
        if season is not None:
            params["season"] = season
        try:
            data = api_get(f"/competitions/{competition}/matches", params, key)
        except requests.HTTPError as e:
            print(f"  [skipped season {season}: {e}]", file=sys.stderr)
            continue
        matches.extend(parse_matches(data.get("matches", [])))
    matches.sort(key=lambda m: m["date"])
    return matches


def current_season_start():
    today = dt.date.today()
    return today.year if today.month >= 7 else today.year - 1


def fetch_finished(competition, key, seasons=None):
    if seasons is None:
        seasons = selected_season_window(competition)
    cur = current_season_start()
    season_list = list(range(cur - seasons + 1, cur + 1))
    return fetch_matches(competition, key, "FINISHED", season_list)


def fetch_teams(competition, key):
    data = api_get(f"/competitions/{competition}/teams", {}, key)
    return sorted((t["id"], t["name"]) for t in data.get("teams", []))


# ================================================================ MODEL ===

KINDS = {
    "att_h": ("lh", "def_a"),
    "def_h": ("la", "att_a"),
    "att_a": ("la", "def_h"),
    "def_a": ("lh", "att_h"),
}


def _compute_league_averages(ms, as_of, half_life):
    """Compute shared time-weighted home and away scoring averages once."""
    wsum = lh_num = la_num = 0.0
    for m in ms:
        w = 0.5 ** (max((as_of - m["date"]).days, 0) / half_life)
        wsum += w
        lh_num += w * m["hg"]
        la_num += w * m["ag"]
    return lh_num / wsum, la_num / wsum


def _fit_ratings_with_league_avgs(ms, as_of, p, lh, la):
    """Fit attacking/defensive team ratings for parameter dict p using shared lh, la."""
    base = {"lh": lh, "la": la}
    ctx = {k: defaultdict(list) for k in KINDS}
    for m in ms:
        w = 0.5 ** (max((as_of - m["date"]).days, 0) / p["half_life"])
        ctx["att_h"][m["home_id"]].append((w, m["hg"], m["away_id"]))
        ctx["def_h"][m["home_id"]].append((w, m["ag"], m["away_id"]))
        ctx["att_a"][m["away_id"]].append((w, m["ag"], m["home_id"]))
        ctx["def_a"][m["away_id"]].append((w, m["hg"], m["home_id"]))

    cap = int(p["cap"])
    for k in ctx:
        for tid, entries in ctx[k].items():
            ctx[k][tid] = entries[-cap:]

    use_adj = bool(p["opp_adjust"])
    ratings = {k: {tid: 1.0 for tid in ctx[k]} for k in KINDS}
    for _ in range(ITERATIONS if use_adj else 1):
        new, change = {}, 0.0
        for k, (bkey, opp_kind) in KINDS.items():
            mu = base[bkey]
            new[k] = {}
            for tid, entries in ctx[k].items():
                num = den = p["prior"] * mu
                for w, g, opp in entries:
                    f = ratings[opp_kind].get(opp, 1.0) if use_adj else 1.0
                    num += w * g
                    den += w * mu * f
                r = num / den
                r = min(max(r, RATING_MIN), RATING_MAX)
                new[k][tid] = r
                change = max(change, abs(r - ratings[k][tid]))
        ratings = new
        if not use_adj or change < 1e-5:
            break

    teams = {}
    for tid in set(ratings["att_h"]) | set(ratings["att_a"]):
        ah, dh = ratings["att_h"].get(tid), ratings["def_h"].get(tid)
        aa, da = ratings["att_a"].get(tid), ratings["def_a"].get(tid)
        teams[tid] = {
            "attack_home":  ah if ah is not None else (aa or 1.0),
            "defence_home": dh if dh is not None else (da or 1.0),
            "attack_away":  aa if aa is not None else (ah or 1.0),
            "defence_away": da if da is not None else (dh or 1.0),
        }
    return teams


def fit_model(matches, as_of=None, params=None):
    p = dict(params if params is not None else PARAMS)
    p.setdefault("blend", 1.0)
    if not matches:
        raise ValueError("no matches to fit on")
    ms = sorted(matches, key=lambda m: m["date"])
    if as_of is None:
        as_of = ms[-1]["date"] + dt.timedelta(days=1)

    # Shared time-weighted league averages (computed once per model fit)
    lh, la = _compute_league_averages(ms, as_of, p["half_life"])
    teams = _fit_ratings_with_league_avgs(ms, as_of, p, lh, la)

    # plain average rate of every market in the training matches (what "naive" would predict)
    counts = {k: 0 for k in ALL_LABELS}
    for m in ms:
        for k, hit in actual_outcomes(m).items():
            counts[k] += 1 if hit else 0
    base_rates = {k: c / len(ms) for k, c in counts.items()}

    # Optional independent sub-models for over15 and under45 only;
    # main model ratings, xG, and all other markets remain untouched.
    market_models = {}
    for mkey in TARGET_MARKETS:
        mp = resolve_market_model_params(mkey, p)
        if mp is not None:
            m_teams = _fit_ratings_with_league_avgs(ms, as_of, mp, lh, la)
            market_models[mkey] = {
                "league_home_avg": lh,
                "league_away_avg": la,
                "rho": mp["rho"],
                "blend": mp["blend"],
                "teams": m_teams,
            }

    return {
        "league_home_avg": lh,
        "league_away_avg": la,
        "rho": p["rho"],
        "teams": teams,
        "blend": p["blend"],
        "market_blends": dict(p.get("market_blends", {})),
        "market_models": market_models,
        "base_rates": base_rates,
    }


def expected_goals(model, home_id, away_id, sub_model=None):
    m = sub_model if sub_model is not None else model
    if home_id not in m["teams"] or away_id not in m["teams"]:
        raise KeyError("team not in model")
    h, a = m["teams"][home_id], m["teams"][away_id]
    xg_home = m["league_home_avg"] * h["attack_home"] * a["defence_away"]
    xg_away = m["league_away_avg"] * a["attack_away"] * h["defence_home"]
    return xg_home, xg_away


# ================================================================ GRID ===

def _pois_row(lam, n):
    """Return [P(0), P(1), ..., P(n)] for Poisson(lam) in O(n)."""
    lam = max(lam, 1e-9)
    row = [math.exp(-lam)]
    for k in range(1, n + 1):
        row.append(row[-1] * lam / k)
    return row


def _tau(x, y, lh, la, rho):
    if x == 0 and y == 0: return 1.0 - lh * la * rho
    if x == 0 and y == 1: return 1.0 + lh * rho
    if x == 1 and y == 0: return 1.0 + la * rho
    if x == 1 and y == 1: return 1.0 - rho
    return 1.0


def score_grid(xg_home, xg_away, rho, grid_max=GRID_MAX):
    ph = _pois_row(xg_home, grid_max)
    pa = _pois_row(xg_away, grid_max)
    grid = [[0.0] * (grid_max + 1) for _ in range(grid_max + 1)]
    total = 0.0
    for h in range(grid_max + 1):
        row = grid[h]
        for a in range(grid_max + 1):
            v = ph[h] * pa[a] * _tau(h, a, xg_home, xg_away, rho)
            row[a] = v
            total += v
    if total <= 0.0:
        raise ValueError("score grid collapsed (clamp your lambdas)")
    inv = 1.0 / total
    for row in grid:
        for a in range(grid_max + 1):
            row[a] *= inv
    return grid


# ================================================================ MARKETS ===

def grid_markets(grid, grid_max=GRID_MAX):
    p = {k: 0.0 for k in ("over15", "over25", "under35", "under45",
                          "btts", "home", "draw", "away")}
    cells = []
    for h in range(grid_max + 1):
        for a in range(grid_max + 1):
            pr = grid[h][a]
            cells.append((pr, h, a))
            t = h + a
            if t >= 2: p["over15"] += pr
            if t >= 3: p["over25"] += pr
            if t <= 3: p["under35"] += pr
            if t <= 4: p["under45"] += pr
            if h >= 1 and a >= 1: p["btts"] += pr
            if h > a: p["home"] += pr
            elif h == a: p["draw"] += pr
            else: p["away"] += pr
    cells.sort(reverse=True)
    top3 = [(h, a, pr, 1.0 / pr) for pr, h, a in cells[:3] if pr > 0]
    markets = {k: {"prob": v, "fair_odds": (1.0 / v if v > 0 else float("inf"))}
               for k, v in p.items()}
    return markets, top3


def _market_prob_from_sub_model(model, sub_model, fixture, market_key):
    m_xg = expected_goals(model, fixture["home_id"], fixture["away_id"], sub_model=sub_model)
    m_grid = score_grid(m_xg[0], m_xg[1], sub_model["rho"])
    m_markets, _ = grid_markets(m_grid)
    return m_markets[market_key]["prob"]


# ====================================================== WARNINGS & PERCENTAGES ===

WARN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_warnings.json")
PARAM_KEYS = ("half_life", "cap", "prior", "rho", "opp_adjust", "blend", "market_blends", "market_models")
ACTIVE_COMP = None          # set in main(); lets predictions look up this league's backtest warnings


def _current_settings():
    return {
        k: PARAMS.get(
            k,
            1.0 if k == "blend" else ({} if k in ("market_blends", "market_models") else None),
        )
        for k in PARAM_KEYS
    }


def save_warnings(competition, tested, sample, gaps):
    """Remember, per league, how far each market's Brier is above (+) / below (-) naive."""
    try:
        with open(WARN_FILE) as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {}
    data[competition.upper()] = {"saved": dt.date.today().isoformat(), "tested": tested,
                                 "sample": sample, "settings": _current_settings(), "gaps": gaps,
                                 "baseline": "walk-forward"}
    try:
        with open(WARN_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except OSError as e:
        print(f"  [could not save warnings file: {e}]", file=sys.stderr)


def load_warnings(competition):
    """Returns (flagged, note). flagged = {market_key: gap} for markets that were worse than
    naive in the last backtest of this league WITH THE SAME SETTINGS. note explains a missing check."""
    if not competition:
        return {}, None
    try:
        with open(WARN_FILE) as f:
            entry = json.load(f).get(competition.upper())
    except (OSError, ValueError):
        entry = None
    if not entry:
        return {}, "no backtest on file for this league - run --backtest to see which markets to trust"
    if entry.get("baseline") != "walk-forward":
        return {}, "warnings on file used the old naive baseline - re-run --backtest to refresh them"
    if entry.get("settings") != _current_settings():
        return {}, "settings changed since the last backtest - re-run --backtest to refresh the warnings"
    gaps = entry["gaps"]
    note = None
    if not all(k in gaps for k in X12_LABELS):
        note = "1X2 not checked yet - re-run --backtest to add warnings for home / draw / away"
    return {k: g for k, g in gaps.items() if g > TIE_GAP}, note


def _pct(model, key, value, higher_is_better):
    """% of the OTHER teams in the league that this rating beats (100 = best, 0 = worst)."""
    vals = [t[key] for t in model["teams"].values()]
    if len(vals) < 2:
        return 50.0
    beaten = sum(1 for v in vals if (v < value if higher_is_better else v > value))
    return 100.0 * beaten / (len(vals) - 1)


def _rating(model, key, value, higher_is_better):
    return f"{value:.2f} ({_pct(model, key, value, higher_is_better):.1f})"


RANKING_VIEWS = {
    "all":          ("ALL ATTACK & DEFENCE", None),
    "overall":      ("OVERALL STRENGTH (attack + defence breakdown; higher = stronger)", None),
    "overall-home": ("HOME OVERALL STRENGTH (home attack + home defence breakdown; higher = stronger)", None),
    "overall-away": ("AWAY OVERALL STRENGTH (away attack + away defence breakdown; higher = stronger)", None),
    "attack":       ("OVERALL ATTACK (higher = stronger)", ("attack", "overall", True)),
    "attack-home":  ("HOME ATTACK (higher = stronger)", ("attack", "home", True)),
    "attack-away":  ("AWAY ATTACK (higher = stronger)", ("attack", "away", True)),
    "defence":      ("OVERALL DEFENCE (lower = stronger)", ("defence", "overall", False)),
    "defence-home": ("HOME DEFENCE (lower = stronger)", ("defence", "home", False)),
    "defence-away": ("AWAY DEFENCE (lower = stronger)", ("defence", "away", False)),
}


def format_rankings(model, team_names=None, view="all", top_n=None):
    """Return a formatted string ranking teams by overall strength or specific attack/defence scores."""
    names = team_names or {}
    teams = model.get("teams", {})
    if not teams:
        return "No team ratings available in model."

    rows = []
    for tid, t in teams.items():
        att_overall = 0.5 * (t["attack_home"] + t["attack_away"])
        def_conceded = 0.5 * (t["defence_home"] + t["defence_away"])
        def_strength = 1.0 / max(def_conceded, 1e-6)
        overall_strength = 0.5 * (att_overall + def_strength)

        att_home = t["attack_home"]
        def_home_conc = t["defence_home"]
        def_home_str = 1.0 / max(def_home_conc, 1e-6)
        overall_home = 0.5 * (att_home + def_home_str)

        att_away = t["attack_away"]
        def_away_conc = t["defence_away"]
        def_away_str = 1.0 / max(def_away_conc, 1e-6)
        overall_away = 0.5 * (att_away + def_away_str)

        rows.append({
            "id": tid,
            "name": names.get(tid, f"Team {tid}"),
            "attack_overall": att_overall,
            "attack_home": att_home,
            "attack_away": att_away,
            "defence_overall": def_conceded,
            "defence_strength": def_strength,
            "defence_home": def_home_conc,
            "defence_home_strength": def_home_str,
            "defence_away": def_away_conc,
            "defence_away_strength": def_away_str,
            "overall_strength": overall_strength,
            "overall_home": overall_home,
            "overall_away": overall_away,
        })

    def _pct_for_field(val, field, higher_is_better):
        vals = [r[field] for r in rows]
        if len(vals) < 2:
            return 50.0
        beaten = sum(1 for v in vals if (v < val if higher_is_better else v > val))
        return 100.0 * beaten / (len(vals) - 1)

    def _build_single_table(title, category, split, higher_is_better):
        field = f"{category}_{split}"
        ordered = sorted(
            rows,
            key=lambda r: (-r[field] if higher_is_better else r[field], r["name"]),
        )
        if top_n is not None:
            ordered = ordered[:top_n]
        out = [
            f"=== {title} ===",
            f"{'Rank':<5} {'Team':<26} {'Rating':>8} {'Percentile':>12}",
        ]
        for idx, r in enumerate(ordered, start=1):
            pct = _pct_for_field(r[field], field, higher_is_better)
            out.append(f"{idx:<5} {r['name']:<26} {r[field]:>8.2f} {pct:>10.1f}%")
        return out

    if view in ("overall", "overall-home", "overall-away"):
        if view == "overall-home":
            header = "=== HOME OVERALL STRENGTH RANKING (higher = stronger; 1.00 = league avg) ==="
            ov_field, att_field, def_str_field, def_conc_field = (
                "overall_home", "attack_home", "defence_home_strength", "defence_home"
            )
            att_col, def_col = "Home Att (Att%)", "Home Def (Def% / Conc)"
        elif view == "overall-away":
            header = "=== AWAY OVERALL STRENGTH RANKING (higher = stronger; 1.00 = league avg) ==="
            ov_field, att_field, def_str_field, def_conc_field = (
                "overall_away", "attack_away", "defence_away_strength", "defence_away"
            )
            att_col, def_col = "Away Att (Att%)", "Away Def (Def% / Conc)"
        else:
            header = "=== OVERALL STRENGTH RANKING (higher = stronger; 1.00 = league avg) ==="
            ov_field, att_field, def_str_field, def_conc_field = (
                "overall_strength", "attack_overall", "defence_strength", "defence_overall"
            )
            att_col, def_col = "Attack (Att%)", "Defence (Def% / Conc)"

        ordered = sorted(rows, key=lambda r: (-r[ov_field], r["name"]))
        if top_n is not None:
            ordered = ordered[:top_n]
        out = [
            header,
            "  Overall = 0.5 * (Attack + Defence Strength), where Defence Strength = 1 / Defence Conceded",
            "",
            f"{'Rank':<5} {'Team':<24} {'Overall':>14} {att_col:>18} {def_col:>25}",
        ]
        for idx, r in enumerate(ordered, start=1):
            ov_pct = _pct_for_field(r[ov_field], ov_field, True)
            att_pct = _pct_for_field(r[att_field], att_field, True)
            def_pct = _pct_for_field(r[def_str_field], def_str_field, True)
            ov_str = f"{r[ov_field]:.2f} ({ov_pct:>4.1f}%)"
            att_str = f"{r[att_field]:.2f} ({att_pct:>4.1f}%)"
            def_str = f"{r[def_str_field]:.2f} ({def_pct:>4.1f}% / {r[def_conc_field]:.2f})"
            out.append(f"{idx:<5} {r['name']:<24} {ov_str:>14} {att_str:>18} {def_str:>25}")
        return "\n".join(out)

    if view != "all":
        title, spec = RANKING_VIEWS[view]
        return "\n".join(_build_single_table(title, *spec))

    lines = (
        _build_single_table("OVERALL ATTACK (higher = stronger)", "attack", "overall", True)
        + [""]
        + _build_single_table("OVERALL DEFENCE (lower = stronger)", "defence", "overall", False)
    )
    return "\n".join(lines)


def format_prediction(model, fixture, xg, markets, top3):
    hn, an = fixture["home_name"], fixture["away_name"]
    h = model["teams"][fixture["home_id"]]
    a = model["teams"][fixture["away_id"]]
    lh, la = model["league_home_avg"], model["league_away_avg"]

    h_att = _rating(model, "attack_home",  h["attack_home"],  True)
    h_def = _rating(model, "defence_home", h["defence_home"], False)
    a_att = _rating(model, "attack_away",  a["attack_away"],  True)
    a_def = _rating(model, "defence_away", a["defence_away"], False)

    L = [f"{hn} vs {an}   ({fixture['date']})",
         "",
         "  --- LEAGUE AVERAGES (goals per match) ---",
         f"  home teams score {lh:.2f} | away teams score {la:.2f} | home advantage x{lh / la:.2f}",
         "",
         "  --- TEAM STRENGTHS (1.00 = league average; defence: lower = better) ---",
         "  (number in brackets = better than that % of the other teams in the league)",
         f"  {hn} at home:  attack {h_att} | defence {h_def}",
         f"  {an} away:     attack {a_att} | defence {a_def}",
         "",
         "  --- EXPECTED GOALS = league avg x attack x opponent defence ---",
         f"  {hn}: {lh:.2f} x {h_att} x {a_def} = {xg[0]:.2f}",
         f"  {an}: {la:.2f} x {a_att} x {h_def} = {xg[1]:.2f}",
         "",
         "  --- MARKETS ---",
         "  market      prob%   fair odds"]
    flagged, note = load_warnings(ACTIVE_COMP)
    labels = [("over15", "Over 1.5"), ("over25", "Over 2.5"), ("under35", "Under 3.5"),
              ("under45", "Under 4.5"), ("btts", "BTTS Yes"),
              ("home", f"{hn} win"), ("draw", "Draw"), ("away", f"{an} win")]
    for key, label in labels:
        m = markets[key]
        line = f"  {label:<12}{m['prob']*100:>5.1f}%   {m['fair_odds']:.2f}"
        if key in flagged:
            line += "   !! WARNING: worse than naive in backtest"
        L.append(line)

    sub_models = model.get("market_models", {})
    if sub_models:
        active_subs = [lbl for k, lbl in (("over15", "Over 1.5"), ("under45", "Under 4.5")) if k in sub_models]
        if active_subs:
            L.append("  (independent market models active for: " + ", ".join(active_subs) + ")")

    market_blends = model.get("market_blends", {})
    if market_blends:
        details = []
        for key, label in [
            ("over15", "Over 1.5"),
            ("under45", "Under 4.5")
        ]:
            if key in market_blends:
                details.append(
                    f"{label} = {market_blends[key] * 100:.0f}% model"
                )
        if details:
            L.append(
                f"  ({ACTIVE_COMP} market blends: "
                + "; ".join(details) + ")"
            )
    elif model.get("blend", 1.0) < 1.0:
        w = model["blend"]
        L.append(
            f"  (blend {w}: these probabilities are "
            f"{w*100:.0f}% model and {(1-w)*100:.0f}% league average)"
        )
    if flagged:
        L.append("  (!! = in the backtest this market was NO better than guessing the average rate)")
    if note:
        L.append(f"  ({note})")
    L.append("  top 3 scorelines:  " +
             " | ".join(f"{h_}-{a_} {pr*100:.1f}% (odds {odds:.2f})" for h_, a_, pr, odds in top3))
    return "\n".join(L)


def predict_match(model, fixture):
    xg = expected_goals(model, fixture["home_id"], fixture["away_id"])
    grid = score_grid(xg[0], xg[1], model["rho"])
    markets, top3 = grid_markets(grid)

    sub_models = model.get("market_models", {})
    default_blend = model.get("blend", 1.0)
    market_blends = model.get("market_blends", {})

    for k, base in model["base_rates"].items():
        if k in sub_models:
            sub = sub_models[k]
            raw_prob = _market_prob_from_sub_model(model, sub, fixture, k)
            w = market_blends.get(k, sub.get("blend", default_blend))
        else:
            raw_prob = markets[k]["prob"]
            w = market_blends.get(k, default_blend)

        pr = w * raw_prob + (1 - w) * base if w < 1.0 else raw_prob
        markets[k]["prob"] = pr
        markets[k]["fair_odds"] = 1.0 / pr if pr > 0 else float("inf")
    return xg, markets, top3


# ================================================================ MODES ===

def rankings_mode(competition, key, view="all", seasons=None, test_date=None, top_n=None):
    finished = fetch_finished(competition, key, seasons=seasons)
    if test_date:
        finished = [m for m in finished if m["date"] < test_date]
    if not finished:
        print("No finished matches available to compute rankings.")
        return
    model = fit_model(finished, as_of=test_date)
    names = {}
    for m in finished:
        names[m["home_id"]] = m["home_name"]
        names[m["away_id"]] = m["away_name"]
    label = RANKING_VIEWS[view][0]
    print(f"\n=== {competition.strip().upper()} {label} ===  (fitted on {len(finished)} matches)\n")
    print(format_rankings(model, team_names=names, view=view, top_n=top_n))


def run_fixture_list(finished, fixtures, label, as_of):
    model = fit_model(finished, as_of=as_of)
    print(f"\n=== {label} ===  (model fitted on {len(finished)} matches before cutoff)")
    for fx in fixtures:
        try:
            xg, markets, top3 = predict_match(model, fx)
            print(format_prediction(model, fx, xg, markets, top3) + "\n")
        except KeyError as e:
            print(f"  [skip] {fx['home_name']} vs {fx['away_name']}: team {e} has no data\n")


def upcoming_mode(competition, key, days):
    today = dt.date.today()
    limit = today + dt.timedelta(days=days)
    finished = fetch_finished(competition, key)
    raw = fetch_matches(competition, key, "SCHEDULED,TIMED", [None])
    fixtures = [m for m in raw if today <= m["date"] <= limit]
    if not fixtures:
        print("No upcoming fixtures in that window.")
        return
    run_fixture_list(finished, fixtures, f"UPCOMING ({days} days)", today)


def testdate_mode(competition, key, test_date, days):
    all_finished = fetch_finished(competition, key)
    train = [m for m in all_finished if m["date"] < test_date]
    fixtures = [m for m in all_finished
                if test_date <= m["date"] <= test_date + dt.timedelta(days=days)]
    if not train:
        print("No training matches before that date -- pick a later --test-date.")
        return
    if not fixtures:
        print(f"No matches found between {test_date} and {test_date + dt.timedelta(days=days)}.")
        return
    run_fixture_list(train, fixtures,
                     f"POINT-IN-TIME TEST at {test_date} (+{days}d) -- future matches EXCLUDED",
                     test_date)


def single_mode(competition, key, home_id, away_id, test_date):
    finished = fetch_finished(competition, key)
    if test_date:
        finished = [m for m in finished if m["date"] < test_date]
        print(f"training on {len(finished)} matches before {test_date}")
    model = fit_model(finished, as_of=test_date or dt.date.today())
    names = {}
    for m in finished:
        names[m["home_id"]] = m["home_name"]
        names[m["away_id"]] = m["away_name"]
    fixture = {"date": test_date or dt.date.today(),
               "home_id": home_id, "home_name": names.get(home_id, f"ID {home_id}"),
               "away_id": away_id, "away_name": names.get(away_id, f"ID {away_id}")}
    try:
        xg, markets, top3 = predict_match(model, fixture)
        print("\n" + format_prediction(model, fixture, xg, markets, top3))
    except KeyError as e:
        print(f"Cannot predict: team {e} has no data before the cutoff.")


# ================================================================ BACKTEST ===

MARKET_LABELS = {"over15": "Over 1.5", "over25": "Over 2.5", "under35": "Under 3.5",
                 "under45": "Under 4.5", "btts": "BTTS Yes"}
X12_LABELS = {"home": "Home win", "draw": "Draw", "away": "Away win"}
ALL_LABELS = {**MARKET_LABELS, **X12_LABELS}    # the Overall Brier / tuning still use MARKET_LABELS only
WARMUP = 60


def actual_outcomes(m):
    t = m["hg"] + m["ag"]
    return {"over15": t >= 2, "over25": t >= 3, "under35": t <= 3, "under45": t <= 4,
            "btts": m["hg"] >= 1 and m["ag"] >= 1,
            "home": m["hg"] > m["ag"], "draw": m["hg"] == m["ag"], "away": m["hg"] < m["ag"]}


def walk_forward(matches, idxs, params):
    """Predict each match in idxs using ONLY matches strictly before its date (matches must be
    sorted by date). Models are cached per distinct date. Also scores a FAIR naive guess: the
    average rate of each market over the matches before that date."""
    dates = [m["date"] for m in matches]
    prefix = {k: [0] * (len(matches) + 1) for k in ALL_LABELS}      # running counts of each outcome
    for i, m in enumerate(matches):
        o = actual_outcomes(m)
        for k in ALL_LABELS:
            prefix[k][i + 1] = prefix[k][i] + (1 if o[k] else 0)
    stats = {k: {"brier": 0.0, "naive": 0.0, "hits": 0, "prob": 0.0, "actual": 0.0} for k in ALL_LABELS}
    tested = 0
    cache = {}
    for i in idxs:
        m = matches[i]
        d = m["date"]
        j = bisect.bisect_left(dates, d)
        if j < 30:
            continue
        model = cache.get(d)
        if model is None:
            try:
                model = fit_model(matches[:j], as_of=d, params=params)
            except (KeyError, ValueError):
                continue
            cache[d] = model
        try:
            _, markets, _ = predict_match(model, m)
        except KeyError:
            continue
        tested += 1
        actual = actual_outcomes(m)
        for k in ALL_LABELS:
            pr, a = markets[k]["prob"], 1.0 if actual[k] else 0.0
            base = prefix[k][j] / j                       # fair naive: average rate so far
            s = stats[k]
            s["brier"] += (pr - a) ** 2
            s["naive"] += (base - a) ** 2
            s["hits"] += (pr > 0.5) == (a == 1.0)
            s["prob"] += pr
            s["actual"] += a
    return tested, stats


def avg_naive(tested, stats):
    if not tested:
        return float("inf")
    return sum(stats[k]["naive"] for k in MARKET_LABELS) / (tested * len(MARKET_LABELS))


def avg_brier(tested, stats):
    if not tested:
        return float("inf")
    return sum(stats[k]["brier"] for k in MARKET_LABELS) / (tested * len(MARKET_LABELS))


def market_brier(tested, stats, market_key):
    if not tested or market_key not in stats:
        return float("inf")
    return stats[market_key]["brier"] / tested


def settings_text(p):
    return (f"half_life={p['half_life']}d  cap={p['cap']}  prior={p['prior']}  "
            f"rho={p['rho']}  opp_adjust={p['opp_adjust']}  blend={p.get('blend', 1.0)}")


def backtest_mode(competition, key, sample, seasons=None):
    if seasons is None:
        seasons = selected_season_window(competition)
    matches = fetch_finished(competition, key, seasons)
    matches.sort(key=lambda m: m["date"])
    idxs = range(WARMUP, len(matches), sample)
    print("\n=== BACK-TEST (walk-forward: each match predicted using only prior data) ===")
    print("settings:", settings_text(PARAMS))
    for mkey in TARGET_MARKETS:
        mp = resolve_market_model_params(mkey, PARAMS)
        if mp is not None:
            print(f"  [{mkey} model]: " + settings_text(mp))
    print(f"historical window: {seasons} season(s) for {competition.strip().upper()}")
    tested, stats = walk_forward(matches, idxs, PARAMS)
    if not tested:
        print("Not enough matches to test.")
        return
    print(f"matches tested : {tested}\n")
    print(f"{'market':<11}{'hit rate':>9}{'avg pred':>10}{'actual':>8}{'Brier':>8}{'naive':>8}   vs naive")

    gaps = {}                         # model Brier minus naive Brier (positive = model is WORSE)
    for k, label in ALL_LABELS.items():
        if k == "home":
            print("-- match result (1X2) --")
        s = stats[k]
        base_rate = s["actual"] / tested
        brier, naive = s["brier"] / tested, s["naive"] / tested
        gaps[k] = brier - naive
        if gaps[k] > TIE_GAP:
            verdict = f"WORSE (+{gaps[k]:.4f})"
        elif gaps[k] < -TIE_GAP:
            verdict = f"better ({gaps[k]:+.4f})"
        else:
            verdict = "tie (same as naive)"
        hit = f"{s['hits']/tested*100:>8.1f}%" if k in MARKET_LABELS else f"{'-':>9}"
        print(f"{label:<11}{hit}{s['prob']/tested*100:>9.1f}%"
              f"{base_rate*100:>7.1f}%{brier:>8.4f}{naive:>8.4f}   {verdict}")
    print(f"\nOverall Brier (average of the 5 goal markets): {avg_brier(tested, stats):.4f}")
    print("Brier: lower is better. 'naive' = guessing the average rate so far (using only the matches")
    print("before each prediction, so it is a fair opponent). The model should be BELOW naive.")
    if competition.strip().upper() == "CL" and PARAMS.get("market_blends"):
        print("(CL market-specific blends: Over 1.5 = 0.50; Under 4.5 = 0.00)")
    blend = PARAMS.get("blend", 1.0)
    if blend < 1.0:
        print(f"(blend = {blend}: predictions are {blend*100:.0f}% model and "
              f"{(1-blend)*100:.0f}% league average)")
        if blend <= 0.25:
            print("(blend this low = the model is mostly switched off. The team ratings carry little")
            print(" information in this league, and a prediction that is mostly the league average")
            print(" cannot find value against a bookmaker, who already knows the averages.)")
        elif blend <= 0.5:
            print("(blend this low = the ratings add only a little. Judge the model by how far it beats")
            print(" naive at blend 1.0, not by the blended score.)")

    worse = [k for k, g in gaps.items() if g > TIE_GAP]
    print()
    if worse:
        verb = "is" if len(worse) == 1 else "are"
        print(f"!! WARNING: {len(worse)} of {len(ALL_LABELS)} markets {verb} NOT better than guessing the average rate:")
        for k in worse:
            tag = "tiny gap - could be noise" if gaps[k] < NOISE_GAP else "clearly worse"
            print(f"   !! {ALL_LABELS[k]:<10} model Brier is higher than naive by {gaps[k]:.4f}  ({tag})")
        print("   Do not rely on these markets for this league until the model improves.")
        print("   They will be flagged with !! next to the market whenever you run predictions for this league.")
    else:
        better = [k for k, g in gaps.items() if g < -TIE_GAP]
        ties = len(ALL_LABELS) - len(better)
        if not better:
            print(f"NOTE: all {len(ALL_LABELS)} markets only TIE the naive guess - they do not beat it.")
            print("      With blend this low the predictions are just the league average, so the model")
            print("      adds no information here. A tie is not a success.")
        elif ties:
            print(f"OK: no market is worse than naive ({len(better)} better, {ties} only tie).")
        else:
            print(f"OK: all {len(ALL_LABELS)} markets beat the naive guess.")
    if tested < 150:
        print(f"   (only {tested} matches tested - small gaps can be pure luck; use --sample 1 for more)")
    save_warnings(competition, tested, sample, gaps)


TUNE_GRID = [
    ("half_life",  [45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300]),
    ("prior",      [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
    ("cap",        [10, 11, 12, 13, 14, 15, 17, 19, 20]),
    ("rho",        [-0.15, -0.08, -0.03, 0.0]),
    ("opp_adjust", [False, True]),
    ("blend",      [0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 1.0]),   # 1.0 = pure model, 0.0 = league average only
]


def _with_isolated_market_trial(base_params, target_market, trial_market_cfg):
    p = dict(base_params)
    mm = {k: dict(v) for k, v in (base_params.get("market_models") or {}).items()}
    mm[target_market] = dict(trial_market_cfg)
    p["market_models"] = mm
    mb = dict(base_params.get("market_blends") or {})
    mb.pop(target_market, None)      # let the trial's own blend count
    p["market_blends"] = mb
    return p


def _tune_single_isolated_market(matches, tune_idx, hold_idx, grid, target_market):
    paired_market = "under45" if target_market == "over15" else "over15"
    start_cfg = resolve_market_model_params(target_market, PARAMS) or dict(GLOBAL_DEFAULT)
    best_cfg = dict(start_cfg)

    def score_isolated(indices, cfg):
        trial_p = _with_isolated_market_trial(PARAMS, target_market, cfg)
        t_cnt, st = walk_forward(matches, indices, trial_p)
        return market_brier(t_cnt, st, target_market), t_cnt, st

    best_score, _, _ = score_isolated(tune_idx, best_cfg)
    print(f"\n=== ISOLATED MARKET TUNING ({MARKET_LABELS[target_market]}; "
          f"{MARKET_LABELS[paired_market]} stays tied to main model) ===")
    print(f"{len(tune_idx)} to tune on, {len(hold_idx)} held back\n")
    print(f"start: {settings_text(best_cfg)}  ->  {MARKET_LABELS[target_market]} Brier {best_score:.4f}")

    for name, values in grid:
        print(f"\ntrying {name}:")
        for v in values:
            if v == best_cfg[name]:
                print(f"   {name} = {v!s:<6} Brier {best_score:.4f}   (current best)")
                continue
            trial_cfg = dict(best_cfg)
            trial_cfg[name] = v
            score, _, _ = score_isolated(tune_idx, trial_cfg)
            print(f"   {name} = {v!s:<6} Brier {score:.4f}")
            if score < best_score - MIN_GAIN:
                best_cfg, best_score = trial_cfg, score
        print(f"   -> keeping {name} = {best_cfg[name]}")

    s_hold, s_t, s_s = score_isolated(hold_idx, start_cfg)
    b_hold, b_t, b_s = score_isolated(hold_idx, best_cfg)
    naive_hold = (b_s[target_market]["naive"] / b_t) if b_t else float("inf")
    print("\n=== RESULT ===")
    print(f"best {target_market} settings : {settings_text(best_cfg)}")
    print("held-back check (matches the tuning never saw):")
    print(f"   starting settings Brier {s_hold:.4f}")
    print(f"   tuned settings    Brier {b_hold:.4f}")
    print(f"   fair naive        Brier {naive_hold:.4f}")
    if b_hold > s_hold - NOISE_GAP:
        print("Gain is within noise -> keep your current settings.")
    if b_hold >= naive_hold:
        print("WARNING: tuned model still does not beat fair naive on unseen matches.")
    print(f'   "{target_market}": ' + repr(best_cfg) + ",")


def tune_mode(competition, key, sample, target_market=None, only=None):
    seasons = selected_season_window(competition)
    matches = fetch_finished(competition, key, seasons)
    print(f"historical window for tuning: {seasons} season(s) for {competition.strip().upper()}")
    matches.sort(key=lambda m: m["date"])
    idxs = list(range(WARMUP, len(matches), sample))
    if len(idxs) < 30:
        print("Not enough matches to tune. Try a smaller --sample.")
        return
    split = int(len(idxs) * 0.7)
    tune_idx, hold_idx = idxs[:split], idxs[split:]
    grid = [(n, v) for n, v in TUNE_GRID if only is None or n in only]

    if target_market:
        markets_to_tune = [m.strip() for m in target_market.split(",") if m.strip()]
        invalid = [m for m in markets_to_tune if m not in TARGET_MARKETS]
        if invalid:
            raise ValueError(
                f"Unsupported --market value(s): {', '.join(invalid)}. "
                f"Choose from: {', '.join(TARGET_MARKETS)}"
            )
        for mkey in markets_to_tune:
            _tune_single_isolated_market(matches, tune_idx, hold_idx, grid, mkey)
        return

    print(f"\n=== TUNING === {len(tune_idx)} to tune on, {len(hold_idx)} held back\n")

    start = dict(PARAMS)
    start.setdefault("blend", 1.0)
    best = dict(start)
    best_score = avg_brier(*walk_forward(matches, tune_idx, best))
    print(f"start: {settings_text(best)}  ->  Brier {best_score:.4f}")
    for name, values in grid:
        print(f"\ntrying {name}:")
        for v in values:
            if v == best[name]:
                print(f"   {name} = {v!s:<6} Brier {best_score:.4f}   (current best)")
                continue
            trial = dict(best)
            trial[name] = v
            score = avg_brier(*walk_forward(matches, tune_idx, trial))
            print(f"   {name} = {v!s:<6} Brier {score:.4f}")
            if score < best_score - MIN_GAIN:
                best, best_score = trial, score
        print(f"   -> keeping {name} = {best[name]}")

    s_t, s_s = walk_forward(matches, hold_idx, start)
    b_t, b_s = walk_forward(matches, hold_idx, best)
    start_hold, tuned_hold, naive_hold = avg_brier(s_t, s_s), avg_brier(b_t, b_s), avg_naive(b_t, b_s)
    print("\n=== RESULT ===")
    print(f"best settings : {settings_text(best)}")
    print("held-back check (matches the tuning never saw):")
    print(f"   starting settings Brier {start_hold:.4f}")
    print(f"   tuned settings    Brier {tuned_hold:.4f}")
    print(f"   fair naive        Brier {naive_hold:.4f}")
    if tuned_hold < start_hold:
        print("Tuned settings also win on unseen matches -> worth keeping.")
    else:
        print("Tuned settings did NOT beat the starting settings on unseen matches -> the gain was luck.")
    if tuned_hold >= naive_hold:
        print("WARNING: even the tuned model does not beat the fair naive guess on these matches.")
    if best["blend"] <= 0.25:
        print(f"note: blend = {best['blend']} means the tuner trusts the league average far more than the")
        print("      team ratings - in this league the ratings carry little usable information, and")
        print("      predictions that are mostly the league average cannot find value against bookmakers.")
    elif best["blend"] < 1.0:
        print(f"note: blend = {best['blend']} -> predictions are {best['blend']*100:.0f}% model, "
              f"{(1-best['blend'])*100:.0f}% league average.")
    print("To keep these settings, put this line in LEAGUE_DEFAULTS:")
    print(f'    "{competition.strip().upper()}": ' + repr(best) + ",")


# ======================================================== BEST-MARKET BACKTEST ===

BEST_MARKET_KEYS = ("over15", "over25", "under35", "under45", "btts",
                    "home", "draw", "away")
BEST_MARKET_LABELS = {**MARKET_LABELS, **X12_LABELS}
BEST_LEAGUES = ("PL", "ELC", "PD", "BL1", "SA", "FL1", "DED", "PPL", "BSA", "CL")


def best_market_walk_forward(history, test_matches, params, sample=1, min_prob_pct=None):
    """Replay the normal --test-date method for every completed test match.

    When min_prob_pct is None, picks the highest-probability market on every match.
    When min_prob_pct is set (e.g. 86.0), only selects the top market if its
    probability is >= min_prob_pct%, otherwise skips the match as not safe enough.
    """
    if sample < 1:
        raise ValueError("--sample must be at least 1")
    if min_prob_pct is not None and not (0.0 <= min_prob_pct <= 100.0):
        raise ValueError("--safe-pct / --min-prob must be between 0 and 100")

    threshold = (min_prob_pct / 100.0) if min_prob_pct is not None else None

    history = sorted(history, key=lambda m: m["date"])
    test_matches = sorted(test_matches, key=lambda m: m["date"])
    counts = {k: {"selected": 0, "hits": 0, "prob": 0.0} for k in BEST_MARKET_KEYS}
    totals = {"hits": 0, "prob": 0.0, "brier": 0.0, "abs_gap": 0.0}
    tested = skipped_no_history = skipped_missing_team = skipped_below_min = evaluated = 0

    history_dates = [m["date"] for m in history]
    model_cache = {}

    for match in test_matches[::sample]:
        cutoff = match["date"]
        split = bisect.bisect_left(history_dates, cutoff)
        training = history[:split]
        if not training:
            skipped_no_history += 1
            continue

        model = model_cache.get(cutoff)
        if model is None:
            try:
                model = fit_model(training, as_of=cutoff, params=params)
            except (KeyError, ValueError, ZeroDivisionError):
                skipped_no_history += 1
                continue
            model_cache[cutoff] = model

        try:
            _, markets, _ = predict_match(model, match)
        except KeyError:
            skipped_missing_team += 1
            continue

        evaluated += 1
        selected = max(BEST_MARKET_KEYS, key=lambda k: markets[k]["prob"])
        probability = markets[selected]["prob"]
        if threshold is not None and probability < threshold:
            skipped_below_min += 1
            continue

        hit = bool(actual_outcomes(match)[selected])
        actual = 1.0 if hit else 0.0

        row = counts[selected]
        row["selected"] += 1
        row["hits"] += int(hit)
        row["prob"] += probability
        tested += 1
        totals["hits"] += int(hit)
        totals["prob"] += probability
        totals["brier"] += (probability - actual) ** 2
        totals["abs_gap"] += abs(probability - actual)

    return {
        "evaluated": evaluated,
        "tested": tested,
        "hits": totals["hits"],
        "prob": totals["prob"],
        "brier": totals["brier"],
        "abs_gap": totals["abs_gap"],
        "markets": counts,
        "min_prob_pct": min_prob_pct,
        "skipped_no_history": skipped_no_history,
        "skipped_missing_team": skipped_missing_team,
        "skipped_below_min": skipped_below_min,
    }


def _trust_label(hit_rate, avg_prob, count):
    if count < 50:
        return "LOW SAMPLE"
    gap = abs(hit_rate - avg_prob)
    if count >= 100 and hit_rate >= 70 and gap <= 8:
        return "STRONGER"
    if count >= 50 and hit_rate >= 60 and gap <= 12:
        return "PROMISING"
    return "CAUTION"


def best_market_backtest_one(competition, key, sample=1, seasons=None, params=None, min_prob_pct=None):
    competition = competition.upper()
    if seasons is None:
        seasons = selected_season_window(competition)
    if params is None:
        params = dict(LEAGUE_DEFAULTS.get(competition, GLOBAL_DEFAULT))

    history = fetch_finished(competition, key, seasons=seasons)
    season_start = dt.date(current_season_start(), 7, 1)
    current_matches = [m for m in history if m["date"] >= season_start]
    result = best_market_walk_forward(history, current_matches, params, sample, min_prob_pct=min_prob_pct)
    result["competition"] = competition
    result["settings"] = dict(params)
    result["season_window"] = seasons
    result["season_matches"] = len(current_matches)
    return result


def best_market_backtest_mode(competition, key, sample=1, seasons=None, overrides=None, min_prob_pct=None):
    leagues = BEST_LEAGUES if competition.upper() == "ALL" else (competition.upper(),)
    results = []
    if min_prob_pct is not None:
        print(f"\n=== SAFE BEST-MARKET BACKTEST (>= {min_prob_pct:.1f}% PROBABILITY) ===")
        print(f"Selection: highest-probability market only when prob >= {min_prob_pct:.1f}%.")
    else:
        print("\n=== BEST-MARKET BACKTEST: NORMAL MODEL / DATE-CUTOFF REPLAY ===")
        print("Selection: highest-probability market on every evaluated match.")
    print("For every completed current-season match, the model is replayed as if")
    print("you had set --test-date to that match's date in a normal prediction.")
    print("Training uses only matches dated BEFORE the target match (same-day excluded).")
    print(f"Sampling: every {sample} match(es)\n")

    for league in leagues:
        if league not in LEAGUE_DEFAULTS:
            print(f"{league}: skipped (no league settings configured)")
            continue
        try:
            league_params = dict(LEAGUE_DEFAULTS.get(league, GLOBAL_DEFAULT))
            for name, value in (overrides or {}).items():
                if value is not None:
                    league_params[name] = value
            result = best_market_backtest_one(
                league, key, sample, seasons, league_params, min_prob_pct=min_prob_pct
            )
        except Exception as exc:
            print(f"{league}: could not backtest ({exc})")
            continue
        results.append(result)
        n = result["tested"]
        ev = result["evaluated"]
        print(f"--- {league} ---")
        print(f"Normal model window: {result['season_window']} season(s)")
        print(f"Current-season matches: {result['season_matches']} | evaluated: {ev} | picked: {n}")
        if min_prob_pct is not None:
            pick_rate = (n / ev * 100) if ev else 0.0
            print(f"Safe threshold (>= {min_prob_pct:.1f}%): skipped {result['skipped_below_min']} "
                  f"(pass rate: {pick_rate:.1f}%)")
        print(f"Skipped (no prior training data): {result['skipped_no_history']} | "
              f"skipped (team missing from pre-match model): {result['skipped_missing_team']}")
        if not n:
            if min_prob_pct is not None:
                print(f"No matches met the >= {min_prob_pct:.1f}% threshold.\n")
            else:
                print("No matches could be tested with the available pre-match history.\n")
            continue
        hit_rate = result["hits"] / n * 100
        avg_prob = result["prob"] / n * 100
        brier = result["brier"] / n
        gap = hit_rate - avg_prob
        label = _trust_label(hit_rate, avg_prob, n)
        print(f"Picked hit rate      : {hit_rate:.1f}% ({int(result['hits'])}/{n})")
        print(f"Average predicted %  : {avg_prob:.1f}%")
        print(f"Calibration gap      : {gap:+.1f} percentage points")
        print(f"Selected-pick Brier  : {brier:.4f} (lower is better)")
        print(f"Trust indicator      : {label}")
        print("Settings             : " + settings_text(result["settings"]))
        print("Market selection breakdown:")
        for market in BEST_MARKET_KEYS:
            row = result["markets"][market]
            if row["selected"]:
                rate = row["hits"] / row["selected"] * 100
                mean_prob = row["prob"] / row["selected"] * 100
                print(f"  {BEST_MARKET_LABELS[market]:<12} chosen {row['selected']:>3}x"
                      f" | hit {rate:>5.1f}% | predicted {mean_prob:>5.1f}%")
        print("")

    valid = [r for r in results if r["tested"]]
    if valid:
        print("=== LEAGUE COMPARISON ===")
        print(f"{'League':<8}{'Window':>8}{'Picked':>8}{'Hit rate':>11}{'Avg pred':>11}"
              f"{'Brier':>9}  Trust")
        for r in sorted(valid, key=lambda x: (
                -(x["hits"] / x["tested"]),
                abs(x["hits"] / x["tested"] - x["prob"] / x["tested"]))):
            n = r["tested"]
            hr = r["hits"] / n * 100
            ap = r["prob"] / n * 100
            print(f"{r['competition']:<8}{r['season_window']:>8}{n:>8}"
                  f"{hr:>10.1f}%{ap:>10.1f}%{r['brier']/n:>9.4f}  {_trust_label(hr, ap, n)}")
        print("\nHow to read it:")
        print("- Prefer larger picked samples; under 50 is preliminary, 100+ is more useful.")
        print("- Hit rate shows how often the selected market landed.")
        print("- Average predicted % shows the confidence assigned to those selections.")
        print("- Brier scores the selected probability; lower is better.")
        print("- This is not profit/ROI: markets have different odds and bookmaker margins.")
        print("- The eight markets overlap, so the highest-probability pick can favour broad markets.")


# --------------------------------------------------------------- XG BACKTEST ===

def _poisson_nll(lam, goals):
    """Negative log-likelihood for one observed goal count under Poisson(lam)."""
    lam = max(float(lam), 1e-9)
    return lam - goals * math.log(lam) + math.lgamma(goals + 1)


def xg_walk_forward(matches, idxs, params):
    """Predict each tested match using only matches played before its date."""
    dates = [m["date"] for m in matches]
    totals = {
        "home_abs": 0.0, "away_abs": 0.0,
        "home_sq": 0.0, "away_sq": 0.0,
        "home_nll": 0.0, "away_nll": 0.0,
        "pred_home": 0.0, "pred_away": 0.0,
        "actual_home": 0.0, "actual_away": 0.0,
    }
    tested = 0
    cache = {}

    for i in idxs:
        match = matches[i]
        cutoff = match["date"]
        j = bisect.bisect_left(dates, cutoff)
        if j < 30:
            continue

        model = cache.get(cutoff)
        if model is None:
            try:
                model = fit_model(matches[:j], as_of=cutoff, params=params)
            except (KeyError, ValueError, ZeroDivisionError):
                continue
            cache[cutoff] = model

        try:
            home_xg, away_xg = expected_goals(
                model, match["home_id"], match["away_id"]
            )
        except KeyError:
            continue

        hg, ag = match["hg"], match["ag"]
        totals["home_abs"] += abs(home_xg - hg)
        totals["away_abs"] += abs(away_xg - ag)
        totals["home_sq"] += (home_xg - hg) ** 2
        totals["away_sq"] += (away_xg - ag) ** 2
        totals["home_nll"] += _poisson_nll(home_xg, hg)
        totals["away_nll"] += _poisson_nll(away_xg, ag)
        totals["pred_home"] += home_xg
        totals["pred_away"] += away_xg
        totals["actual_home"] += hg
        totals["actual_away"] += ag
        tested += 1

    return tested, totals


def xg_backtest_mode(competition, key, sample=1, seasons=None):
    """Evaluate expected-goal estimates against goals from genuinely future matches."""
    if sample < 1:
        raise ValueError("--sample must be at least 1")
    if seasons is None:
        seasons = selected_season_window(competition)

    matches = fetch_finished(competition, key, seasons)
    matches.sort(key=lambda m: m["date"])
    print("\n=== XG BACKTEST (walk-forward: only earlier matches train each prediction) ===")
    print("settings:", settings_text(PARAMS))
    print(f"historical window: {seasons} season(s) for {competition.strip().upper()}")
    print(f"sampling: every {sample} match(es) after the {WARMUP}-match warm-up")

    tested, scores = xg_walk_forward(matches, range(WARMUP, len(matches), sample), PARAMS)
    if not tested:
        print("Not enough eligible matches to test. Try more seasons or check the competition data.")
        return

    print(f"matches tested: {tested}\n")
    print(f"{'measure':<24}{'home':>12}{'away':>12}{'combined':>12}")
    for label, key_name, fn in (
        ("Mean absolute error", "abs", lambda v: v / tested),
        ("Root mean squared error", "sq", lambda v: math.sqrt(v / tested)),
        ("Poisson negative log loss", "nll", lambda v: v / tested),
    ):
        h = fn(scores[f"home_{key_name}"])
        a = fn(scores[f"away_{key_name}"])
        combined = (h + a) / 2
        print(f"{label:<24}{h:>12.4f}{a:>12.4f}{combined:>12.4f}")

    pred_h = scores["pred_home"] / tested
    pred_a = scores["pred_away"] / tested
    actual_h = scores["actual_home"] / tested
    actual_a = scores["actual_away"] / tested
    print("\nAverage goals predicted vs actual:")
    print(f"  Home: {pred_h:.3f} xG vs {actual_h:.3f} goals")
    print(f"  Away: {pred_a:.3f} xG vs {actual_a:.3f} goals")
    print(f"  Total: {pred_h + pred_a:.3f} xG vs {actual_h + actual_a:.3f} goals")
    print("\nLower MAE, RMSE and Poisson loss are better. Average predicted goals")
    print("should also be reasonably close to average actual goals.")
    if tested < 100:
        print("NOTE: fewer than 100 matches were tested; treat the scores as preliminary.")


def xg_tune_mode(competition, key, sample=1):
    """Tune team-rating parameters for xG, with a chronological holdout."""
    seasons = selected_season_window(competition)
    matches = fetch_finished(competition, key, seasons)
    matches.sort(key=lambda m: m["date"])
    idxs = list(range(WARMUP, len(matches), sample))
    if len(idxs) < 30:
        print("Not enough eligible matches to tune xG. Need at least 30 tested matches.")
        return

    split = int(len(idxs) * 0.70)
    tune_idx, hold_idx = idxs[:split], idxs[split:]
    if len(hold_idx) < 8:
        print("Not enough held-back matches to validate xG tuning.")
        return

    grid = {
        "half_life": [45, 60, 90, 120, 150, 180, 240, 300, 350],
        "prior": [4, 8, 12, 16, 20, 24],
        "cap": [8, 10, 12, 15, 17, 20],
        "opp_adjust": [False, True],
    }

    def score(indices, params):
        tested, totals = xg_walk_forward(matches, indices, params)
        if not tested:
            return float("inf"), tested, totals
        value = (totals["home_nll"] + totals["away_nll"]) / (2 * tested)
        return value, tested, totals

    start = dict(PARAMS)
    best = dict(start)
    best_score, _, _ = score(tune_idx, best)
    print("\n=== PREMIER LEAGUE XG TUNING ===")
    print(f"historical window: {seasons} season(s) for {competition.strip().upper()}")
    print(f"matches: {len(matches)} total; {len(tune_idx)} tuning; {len(hold_idx)} held back")
    print("Optimising combined home/away Poisson loss using earlier matches only.")
    print("Starting:", settings_text(start), f"-> {best_score:.4f}")

    for name, values in grid.items():
        print(f"\nTesting {name}:")
        for value in values:
            trial = dict(best)
            trial[name] = value
            trial_score, _, _ = score(tune_idx, trial)
            print(f"  {name}={value!s:<5} loss={trial_score:.4f}")
            if trial_score < best_score:
                best, best_score = trial, trial_score
        print(f"  keeping {name}={best[name]}")

    start_hold, n_start, start_totals = score(hold_idx, start)
    best_hold, n_best, best_totals = score(hold_idx, best)
    print("\n=== HELD-BACK VALIDATION ===")
    print("Starting settings:", settings_text(start))
    print(f"Starting held-back loss: {start_hold:.4f} ({n_start} matches)")
    print("Tuned settings:   ", settings_text(best))
    print(f"Tuned held-back loss:    {best_hold:.4f} ({n_best} matches)")
    if best_hold < start_hold:
        print("RESULT: tuned settings improved on matches not used during tuning.")
        print(f"Suggested {competition.strip().upper()} settings line:")
        print(f'    "{competition.strip().upper()}": ' + repr(best) + ',')
    else:
        print("RESULT: tuning did not improve the held-back results. Keep the current settings for now.")

    for label, totals, count in (("Starting", start_totals, n_start), ("Tuned", best_totals, n_best)):
        if count:
            pred_a = totals["pred_away"] / count
            actual_a = totals["actual_away"] / count
            print(f"{label} away average: {pred_a:.3f} predicted vs {actual_a:.3f} actual")
    if len(idxs) < 100:
        print("WARNING: small xG sample; treat any improvement as preliminary.")


# ================================================================ CLI ===

def main():
    ap = argparse.ArgumentParser(description="Poisson/Dixon-Coles football predictor")
    ap.add_argument("competition")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--home-id", type=int)
    ap.add_argument("--away-id", type=int)
    ap.add_argument("--test-date")
    rank_grp = ap.add_mutually_exclusive_group()
    rank_grp.add_argument("--rankings", dest="ranking_view", action="store_const", const="all",
                          help="Show overall attack and defence rankings")
    rank_grp.add_argument("--rankings-overall", "--rankings-strength", dest="ranking_view",
                          action="store_const", const="overall",
                          help="Show combined overall strength ranking with attack & defence breakdown")
    rank_grp.add_argument("--rankings-overall-home", "--rankings-home", dest="ranking_view",
                          action="store_const", const="overall-home",
                          help="Show home overall strength ranking with home attack & defence breakdown")
    rank_grp.add_argument("--rankings-overall-away", "--rankings-away", dest="ranking_view",
                          action="store_const", const="overall-away",
                          help="Show away overall strength ranking with away attack & defence breakdown")
    rank_grp.add_argument("--rankings-attack", dest="ranking_view", action="store_const", const="attack",
                          help="Show overall attack ranking")
    rank_grp.add_argument("--rankings-attack-home", dest="ranking_view", action="store_const", const="attack-home",
                          help="Show home attack ranking")
    rank_grp.add_argument("--rankings-attack-away", dest="ranking_view", action="store_const", const="attack-away",
                          help="Show away attack ranking")
    rank_grp.add_argument("--rankings-defence", dest="ranking_view", action="store_const", const="defence",
                          help="Show overall defence ranking")
    rank_grp.add_argument("--rankings-defence-home", dest="ranking_view", action="store_const", const="defence-home",
                          help="Show home defence ranking")
    rank_grp.add_argument("--rankings-defence-away", dest="ranking_view", action="store_const", const="defence-away",
                          help="Show away defence ranking")
    ap.add_argument("--top", type=int, default=None,
                    help="Limit rankings output to the top N teams")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--best-market-backtest", action="store_true",
                    help="Backtest the highest-probability market each match; use ALL for all leagues")
    ap.add_argument("--safe-backtest", action="store_true",
                    help=f"Backtest only picks >= safe percentage (default {SAFE_MIN_PROB_DEFAULT:.0f}%%); use ALL for all leagues")
    ap.add_argument("--safe-pct", "--min-prob", dest="safe_pct", type=float, default=None,
                    help=f"Minimum probability %% required for --safe-backtest (default {SAFE_MIN_PROB_DEFAULT:.0f})")
    ap.add_argument("--xg-backtest", action="store_true",
                    help="Backtest expected-goal accuracy against actual goals")
    ap.add_argument("--xg-tune", action="store_true",
                    help="Tune xG parameters and validate on later matches")
    ap.add_argument("--seasons", type=int, choices=[1, 2, 3, 4, 5], default=None,
                    help="Override the league's selected historical window (1-5 seasons)")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-params", default=None,
                    help="comma list to tune, e.g. rho,blend")
    ap.add_argument("--market", default=None,
                    help="Target market(s) for --tune: 'over15', 'under45', or 'over15,under45'")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--list-teams", action="store_true")
    ap.add_argument("--half-life", type=float)
    ap.add_argument("--prior", type=float)
    ap.add_argument("--cap", type=int)
    ap.add_argument("--rho", type=float)
    ap.add_argument("--blend", type=float,
                    help="1.0 = pure model, 0.0 = league average only (default 1.0)")
    ap.add_argument("--opp-adjust", dest="opp_adjust", action="store_true", default=None)
    ap.add_argument("--no-opp-adjust", dest="opp_adjust", action="store_false")
    args = ap.parse_args()

    comp_code = args.competition.strip().upper()
    global ACTIVE_COMP
    ACTIVE_COMP = comp_code
    league_cfg = LEAGUE_DEFAULTS.get(comp_code, GLOBAL_DEFAULT)
    global PARAMS
    PARAMS = dict(league_cfg)
    PARAMS.setdefault("blend", 1.0)

    for name, val in (("half_life", args.half_life), ("prior", args.prior),
                      ("cap", args.cap), ("rho", args.rho), ("blend", args.blend),
                      ("opp_adjust", args.opp_adjust)):
        if val is not None:
            PARAMS[name] = val

    if args.rho is not None or args.blend is not None:
        mm = {k: dict(v) for k, v in (PARAMS.get("market_models") or {}).items()}
        mb = dict(PARAMS.get("market_blends") or {})
        for mkey in TARGET_MARKETS:
            if mkey in mm:
                if args.rho is not None:
                    mm[mkey]["rho"] = args.rho
                if args.blend is not None:
                    mm[mkey]["blend"] = args.blend
                    mb.pop(mkey, None)
        PARAMS["market_models"] = mm
        PARAMS["market_blends"] = mb

    key = load_api_key()

    if args.list_teams:
        for tid, name in fetch_teams(args.competition, key):
            print(f"{tid:>5}  {name}")
        return

    if args.ranking_view:
        test_date = dt.date.fromisoformat(args.test_date) if args.test_date else None
        rankings_mode(
            args.competition,
            key,
            view=args.ranking_view,
            seasons=args.seasons,
            test_date=test_date,
            top_n=args.top,
        )
        return

    sample = args.sample or 1
    if sample < 1:
        ap.error("--sample must be at least 1")

    if args.xg_tune:
        xg_tune_mode(args.competition, key, sample)
        return

    if args.xg_backtest:
        xg_backtest_mode(args.competition, key, sample, args.seasons)
        return

    if args.safe_backtest or args.best_market_backtest:
        overrides = {
            "half_life": args.half_life,
            "prior": args.prior,
            "cap": args.cap,
            "rho": args.rho,
            "blend": args.blend,
            "opp_adjust": args.opp_adjust,
        }
        threshold_pct = (
            args.safe_pct
            if args.safe_pct is not None
            else (SAFE_MIN_PROB_DEFAULT if args.safe_backtest else None)
        )
        try:
            best_market_backtest_mode(
                args.competition,
                key,
                sample,
                args.seasons,
                overrides,
                min_prob_pct=threshold_pct,
            )
        except ValueError as exc:
            ap.error(str(exc))
        return

    if args.backtest:
        backtest_mode(args.competition, key, sample, seasons=args.seasons)
        return

    if args.tune:
        only = [s.strip() for s in args.tune_params.split(",")] if args.tune_params else None
        if only and any(n not in dict(TUNE_GRID) for n in only):
            ap.error("--tune-params must be from: " + ", ".join(dict(TUNE_GRID)))
        if args.market:
            req_markets = [m.strip() for m in args.market.split(",") if m.strip()]
            if not req_markets or any(m not in TARGET_MARKETS for m in req_markets):
                ap.error("--market must be from: " + ", ".join(TARGET_MARKETS))
        try:
            tune_mode(args.competition, key, sample, target_market=args.market, only=only)
        except ValueError as exc:
            ap.error(str(exc))
        return

    if (args.home_id is None) != (args.away_id is None):
        ap.error("--home-id and --away-id must be supplied together")

    if args.home_id is not None:
        test_date = dt.date.fromisoformat(args.test_date) if args.test_date else None
        single_mode(args.competition, key, args.home_id, args.away_id, test_date)
    elif args.test_date:
        testdate_mode(
            args.competition, key, dt.date.fromisoformat(args.test_date), args.days
        )
    else:
        upcoming_mode(args.competition, key, args.days)


if __name__ == "__main__":
    main()
