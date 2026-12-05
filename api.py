"""
FastAPI wrapper for predict2.py running on Hugging Face Spaces.
Provides:
  - GET /health
  - GET /predictions/upcoming?league=PL
  - GET /results/recent?league=PL&days=14&limit=5
  - Highest-probability market selection (Over/Under, BTTS, 1X2)
  - 85%+ Safe Pick threshold
  - IN_PLAY & PAUSED live status inclusion
"""

import os
import sys
import time
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, Security, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader

try:
    import BackupPredict2 as model_mod
except ImportError:
    import predict2 as model_mod

app = FastAPI(title="Lehlogonolo Predicts API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY_NAME = "X-Api-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

FOOTBALL_DATA_KEY = os.getenv("FOOTBALL_DATA_KEY", "")
MODEL_API_KEY = os.getenv("MODEL_API_KEY", "")

_CACHE: Dict[str, Any] = {}
CACHE_TTL = 300  # 5 minutes in memory


def _auth(key: Optional[str] = Security(api_key_header)):
    expected = MODEL_API_KEY or os.getenv("MODEL_API_KEY", "")
    if expected and key != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return True


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "lehlogonolo-predicts",
        "model_loaded": hasattr(model_mod, "fit_model"),
        "has_football_data_key": bool(FOOTBALL_DATA_KEY or os.getenv("FOOTBALL_DATA_KEY")),
    }


def _fetch_fixtures(league: str, status: str = "SCHEDULED,TIMED,IN_PLAY,PAUSED") -> List[Dict]:
    api_key = FOOTBALL_DATA_KEY or os.getenv("FOOTBALL_DATA_KEY")
    if not api_key:
        api_key = model_mod.load_api_key() if hasattr(model_mod, "load_api_key") else ""
    if not api_key:
        raise HTTPException(status_code=500, detail="Missing FOOTBALL_DATA_KEY")

    import requests
    url = f"https://api.football-data.org/v4/competitions/{league}/matches"
    headers = {"X-Auth-Token": api_key}
    params = {"status": status}

    resp = requests.get(url, headers=headers, params=params, timeout=15)
    if resp.status_code != 200:
        raise HTTPException(
            status_code=resp.status_code,
            detail=f"football-data.org error: {resp.text[:200]}",
        )
    return resp.json().get("matches", [])


def _clean_prob(p):
    return round(float(p), 4) if p is not None else 0.0


def _clean_odds(p):
    p = float(p) if p is not None else 0.0
    return round(1.0 / p, 2) if p > 0.01 else 99.0


MARKET_DISPLAY = {
    "home": "{home} Win",
    "draw": "Draw",
    "away": "{away} Win",
    "over15": "Over 1.5 Goals",
    "over25": "Over 2.5 Goals",
    "under35": "Under 3.5 Goals",
    "under45": "Under 4.5 Goals",
    "btts": "Both Teams to Score",
}


def _select_top_pick(markets: Dict[str, Any], flagged: set, home_name: str, away_name: str):
    eligible = [k for k in markets.keys() if k not in flagged] or list(markets.keys())
    pick_code = max(eligible, key=lambda k: markets[k]["prob"])
    pick_prob = markets[pick_code]["prob"]
    pick_odds = markets[pick_code]["odds"]

    tmpl = MARKET_DISPLAY.get(pick_code, pick_code)
    pick_label = tmpl.format(home=home_name, away=away_name)

    return {
        "code": pick_code,
        "label": pick_label,
        "prob": pick_prob,
        "odds": pick_odds,
        "is_safe": pick_prob >= 0.85,
    }


@app.get("/predictions/upcoming")
def upcoming(
    competition: Optional[str] = Query(None),
    league: Optional[str] = Query(None),
    days: int = Query(7),
    auth: bool = Security(_auth),
):
    comp = (competition or league or "").strip().upper()
    if not comp:
        raise HTTPException(status_code=422, detail="Missing league or competition")
    cache_key = f"upcoming_{comp}"
    now = time.time()
    if cache_key in _CACHE:
        entry, ts = _CACHE[cache_key]
        if now - ts < CACHE_TTL:
            return entry

    train = model_mod.load_training_data(comp)
    fitted = model_mod.fit_model(train)
    matches = _fetch_fixtures(comp, status="SCHEDULED,TIMED,IN_PLAY,PAUSED")

    now = time.time()
    if cache_key in _CACHE:
        entry, ts = _CACHE[cache_key]
        if now - ts < CACHE_TTL:
            return entry

    train = model_mod.load_training_data(league)
    fitted = model_mod.fit_model(train)
    matches = _fetch_fixtures(league, status="SCHEDULED,TIMED,IN_PLAY,PAUSED")

    out = []
    for m in matches:
        pred = model_mod.predict_match(fitted, m)
        home_t = m.get("homeTeam", {})
        away_t = m.get("awayTeam", {})
        h_name = home_t.get("shortName") or home_t.get("name") or "Home"
        a_name = away_t.get("shortName") or away_t.get("name") or "Away"

        flagged = set(pred.get("flagged_markets", []))
        all_mkts = {
            "home": {"prob": _clean_prob(pred["p_home"]), "odds": _clean_odds(pred["p_home"])},
            "draw": {"prob": _clean_prob(pred["p_draw"]), "odds": _clean_odds(pred["p_draw"])},
            "away": {"prob": _clean_prob(pred["p_away"]), "odds": _clean_odds(pred["p_away"])},
            "over15": {"prob": _clean_prob(pred["p_over15"]), "odds": _clean_odds(pred["p_over15"])},
            "over25": {"prob": _clean_prob(pred["p_over25"]), "odds": _clean_odds(pred["p_over25"])},
            "under35": {"prob": _clean_prob(pred["p_under35"]), "odds": _clean_odds(pred["p_under35"])},
            "under45": {"prob": _clean_prob(pred["p_under45"]), "odds": _clean_odds(pred["p_under45"])},
            "btts": {"prob": _clean_prob(pred["p_btts"]), "odds": _clean_odds(pred["p_btts"])},
        }

        top_pick = _select_top_pick(all_mkts, flagged, h_name, a_name)

        out.append({
            "id": m["id"],
            "league": league,
            "utcDate": m.get("utcDate"),
            "status": m.get("status"),
            "homeTeam": home_t,
            "awayTeam": away_t,
            "xG": {
                "home": round(float(pred["xg_home"]), 2),
                "away": round(float(pred["xg_away"]), 2),
            },
            "markets": all_mkts,
            "topScores": [
                {"score": s, "prob": _clean_prob(p), "odds": _clean_odds(p)}
                for s, p in pred.get("top_scorelines", [])[:4]
            ],
            "safestPick": top_pick,
            "flagged": list(flagged),
        })

    # Capped to 7 fixtures
    capped = out[:7]
    result = {"league": league, "count": len(capped), "fixtures": capped}
    _CACHE[cache_key] = (result, now)
    return result


@app.get("/results/recent")
@app.get("/predictions/recent")
@app.get("/predictions/past")
def recent_results(
    league: str = Query(..., description="League code e.g. PL, PD, SA, BL1, FL1, DED, ELC"),
    days: int = Query(14, description="Days to look back"),
    limit: int = Query(5, description="Max matches to return"),
    auth: bool = Security(_auth),
):
    cache_key = f"recent_{league}_{days}_{limit}"
    now = time.time()
    if cache_key in _CACHE:
        entry, ts = _CACHE[cache_key]
        if now - ts < CACHE_TTL:
            return entry

    matches = _fetch_fixtures(league, status="FINISHED")
    if not matches:
        return {"league": league, "count": 0, "results": [], "summary": {}}

    matches.sort(key=lambda m: m.get("utcDate", ""), reverse=True)
    recent = matches[:limit]

    train_all = model_mod.load_training_data(league)
    fitted_cache = {}

    results = []
    hits_count = 0
    safe_hits_count = 0
    safe_total = 0

    for m in recent:
        utc = m.get("utcDate", "")
        as_of = utc.split("T")[0] if "T" in utc else utc[:10]

        if as_of not in fitted_cache:
            fitted_cache[as_of] = model_mod.fit_model(train_all, as_of=as_of)
        fitted = fitted_cache[as_of]

        pred = model_mod.predict_match(fitted, m)
        score = m.get("score", {}).get("fullTime", {})
        hg = score.get("home")
        ag = score.get("away")

        home_t = m.get("homeTeam", {})
        away_t = m.get("awayTeam", {})
        h_name = home_t.get("shortName") or home_t.get("name") or "Home"
        a_name = away_t.get("shortName") or away_t.get("name") or "Away"

        flagged = set(pred.get("flagged_markets", []))
        all_mkts = {
            "home": {"prob": _clean_prob(pred["p_home"]), "odds": _clean_odds(pred["p_home"])},
            "draw": {"prob": _clean_prob(pred["p_draw"]), "odds": _clean_odds(pred["p_draw"])},
            "away": {"prob": _clean_prob(pred["p_away"]), "odds": _clean_odds(pred["p_away"])},
            "over15": {"prob": _clean_prob(pred["p_over15"]), "odds": _clean_odds(pred["p_over15"])},
            "over25": {"prob": _clean_prob(pred["p_over25"]), "odds": _clean_odds(pred["p_over25"])},
            "under35": {"prob": _clean_prob(pred["p_under35"]), "odds": _clean_odds(pred["p_under35"])},
            "under45": {"prob": _clean_prob(pred["p_under45"]), "odds": _clean_odds(pred["p_under45"])},
            "btts": {"prob": _clean_prob(pred["p_btts"]), "odds": _clean_odds(pred["p_btts"])},
        }

        top_pick = _select_top_pick(all_mkts, flagged, h_name, a_name)

        is_hit = False
        if hg is not None and ag is not None:
            tot = hg + ag
            code = top_pick["code"]
            if code == "home" and hg > ag:
                is_hit = True
            elif code == "draw" and hg == ag:
                is_hit = True
            elif code == "away" and ag > hg:
                is_hit = True
            elif code == "over15" and tot > 1.5:
                is_hit = True
            elif code == "over25" and tot > 2.5:
                is_hit = True
            elif code == "under35" and tot < 3.5:
                is_hit = True
            elif code == "under45" and tot < 4.5:
                is_hit = True
            elif code == "btts" and hg > 0 and ag > 0:
                is_hit = True

        if is_hit:
            hits_count += 1
        if top_pick["is_safe"]:
            safe_total += 1
            if is_hit:
                safe_hits_count += 1

        exact_hit = False
        top_sc = pred.get("top_scorelines", [])
        if top_sc and hg is not None and ag is not None:
            exact_hit = (top_sc[0][0] == f"{hg}-{ag}")

        results.append({
            "id": m["id"],
            "league": league,
            "utcDate": utc,
            "homeTeam": home_t,
            "awayTeam": away_t,
            "score": m.get("score"),
            "prediction": {
                "verdict": "HIT" if is_hit else "MISS",
                "hit": is_hit,
                "pick": top_pick["label"],
                "pick_code": top_pick["code"],
                "pick_prob": top_pick["prob"],
                "pick_odds": top_pick["odds"],
                "is_safe": top_pick["is_safe"],
                "exact_score_hit": exact_hit,
                "xg": {
                    "home": round(float(pred["xg_home"]), 2),
                    "away": round(float(pred["xg_away"]), 2),
                },
            },
        })

    total_eval = len(results)
    summary = {
        "total_evaluated": total_eval,
        "hits": hits_count,
        "accuracy_pct": round((hits_count / total_eval) * 100, 1) if total_eval > 0 else 0.0,
        "safe_picks_evaluated": safe_total,
        "safe_picks_hit": safe_hits_count,
        "safe_accuracy_pct": round((safe_hits_count / safe_total) * 100, 1) if safe_total > 0 else 0.0,
    }

    payload = {"league": league, "count": len(results), "results": results, "summary": summary}
    _CACHE[cache_key] = (payload, now)
    return payload

