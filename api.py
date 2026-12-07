import os
import time
import threading
import datetime as dt
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.security.api_key import APIKeyHeader

try:
    import BackupPredict2 as model_mod
except ImportError:
    import predict2 as model_mod

app = FastAPI(title="Lehlogonolo Predicts model API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY_NAME = "X-Api-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

CACHE_SECONDS = 30 * 60
_lock = threading.Lock()
_cache: dict = {}
MARKETS = ("home", "draw", "away", "over15", "over25", "under35", "under45", "btts")


def _auth(x_api_key: Optional[str] = Security(api_key_header)):
    expected = os.environ.get("MODEL_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="unauthorised")
    return True


def _key():
    try:
        return model_mod.load_api_key()
    except SystemExit as e:
        raise HTTPException(status_code=500, detail=str(e))


def _use_league(comp):
    model_mod.ACTIVE_COMP = comp
    model_mod.PARAMS = dict(model_mod.LEAGUE_DEFAULTS.get(comp, model_mod.GLOBAL_DEFAULT))
    model_mod.PARAMS.setdefault("blend", 1.0)


def _scheduled(comp, key, days):
    data = model_mod.api_get(f"/competitions/{comp}/matches", {"status": "SCHEDULED,TIMED,IN_PLAY,PAUSED"}, key)
    today = dt.date.today()
    limit = today + dt.timedelta(days=days)
    out = []
    for m in data.get("matches", []):
        d = dt.date.fromisoformat(m["utcDate"][:10])
        if today <= d <= limit and m.get("homeTeam", {}).get("id") and m.get("awayTeam", {}).get("id"):
            out.append({
                "date": d,
                "utc": m["utcDate"],
                "venue": m.get("venue"),
                "home_id": m["homeTeam"]["id"],
                "home_name": m["homeTeam"]["name"],
                "away_id": m["awayTeam"]["id"],
                "away_name": m["awayTeam"]["name"],
            })
    return out[ :9]


def _fit(comp, days):
    hit = _cache.get(comp)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit
    key = _key()
    _use_league(comp)
    finished = model_mod.fetch_finished(comp, key)
    if not finished:
        raise HTTPException(status_code=502, detail="no finished matches for this league")
    fitted = model_mod.fit_model(finished, as_of=dt.date.today())
    upcoming = _scheduled(comp, key, days)
    entry = (time.time(), fitted, upcoming)
    _cache[comp] = entry
    return entry


def _predict(comp, fitted, fx):
    xg, markets, top3 = model_mod.predict_match(fitted, fx)
    flagged, note = model_mod.load_warnings(comp)
    h = fitted["teams"][fx["home_id"]]
    a = fitted["teams"][fx["away_id"]]
    rating = lambda t, k, better: {"value": t[k], "pct": model_mod._pct(fitted, k, t[k], better)}
    return {
        "xg": {"home": xg[0], "away": xg[1]},
        "markets": {
            k: {
                "prob": markets[k]["prob"],
                "fair_odds": markets[k]["fair_odds"] if markets[k]["prob"] > 0 else None,
                "warning": k in flagged,
            }
            for k in MARKETS
        },
        "top_scores": [{"home": hs, "away": as_, "prob": pr, "fair_odds": odds} for hs, as_, pr, odds in top3],
        "ratings": {
            "home_attack": rating(h, "attack_home", True),
            "home_defence": rating(h, "defence_home", False),
            "away_attack": rating(a, "attack_away", True),
            "away_defence": rating(a, "defence_away", False),
        },
        "league_avg": {"home": fitted["league_home_avg"], "away": fitted["league_away_avg"]},
        "blend": fitted.get("blend", 1.0),
        "warning_note": note,
    }


def _upcoming(comp, days):
    with _lock:
        _, fitted, upcoming = _fit(comp, days)
        _use_league(comp)
        out = []
        for fx in upcoming:
            try:
                p = _predict(comp, fitted, fx)
            except KeyError:
                continue
            out.append({
                "utc": fx["utc"],
                "venue": fx["venue"],
                "home": {"id": fx["home_id"], "name": fx["home_name"]},
                "away": {"id": fx["away_id"], "name": fx["away_name"]},
                "prediction": p,
            })
        return out[:7]


def _recent(comp, days, limit):
    with _lock:
        key = _key()
        _use_league(comp)
        all_finished = model_mod.fetch_finished(comp, key)
        if not all_finished:
            return {"competition": comp, "results": []}
        all_finished.sort(key=lambda m: m["date"], reverse=True)
        recent_matches = all_finished[:limit]
        results = []
        for fx in recent_matches:
            test_date = fx["date"]
            train = [m for m in all_finished if m["date"] < test_date]
            if not train:
                continue
            fitted = model_mod.fit_model(train, as_of=test_date)
            try:
                xg, markets, top3 = model_mod.predict_match(fitted, fx)
            except KeyError:
                continue
            flagged, _ = model_mod.load_warnings(comp)
            eligible = [k for k in MARKETS if k not in flagged] or list(MARKETS)
            pick_code = max(eligible, key=lambda k: markets[k]["prob"])
            pick_prob = markets[pick_code]["prob"]
            pick_odds = markets[pick_code]["fair_odds"] if pick_prob > 0 else 99.0
            h_name = fx["home_name"]
            a_name = fx["away_name"]
            labels = {
                "home": f"{h_name} Win",
                "draw": "Draw",
                "away": f"{a_name} Win",
                "over15": "Over 1.5 Goals",
                "over25": "Over 2.5 Goals",
                "under35": "Under 3.5 Goals",
                "under45": "Under 4.5 Goals",
                "btts": "Both Teams to Score",
            }
            pick_label = labels.get(pick_code, pick_code)
            hg = fx["home_goals"]
            ag = fx["away_goals"]
            tot = hg + ag
            hit = False
            if pick_code == "home" and hg > ag: hit = True
            elif pick_code == "draw" and hg == ag: hit = True
            elif pick_code == "away" and ag > hg: hit = True
            elif pick_code == "over15" and tot > 1.5: hit = True
            elif pick_code == "over25" and tot > 2.5: hit = True
            elif pick_code == "under35" and tot < 3.5: hit = True
            elif pick_code == "under45" and tot < 4.5: hit = True
            elif pick_code == "btts" and hg > 0 and ag > 0: hit = True
            exact_hit = bool(top3 and top3[0][0] == hg and top3[0][1] == ag)
            results.append({
                "id": fx["id"],
                "prediction": {
                    "hit": hit,
                    "exact_score_hit": exact_hit,
                    "pick": {
                        "label": pick_label,
                        "prob": round(float(pick_prob), 4),
                        "fair_odds": round(float(pick_odds), 2),
                        "is_safe": pick_prob >= 0.85,
                    },
                    "xg": {
                        "home": round(float(xg[0]), 2),
                        "away": round(float(xg[1]), 2),
                    },
                },
            })
        return {"competition": comp, "results": results}


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "lehlogonolo-predicts",
        "model_loaded": hasattr(model_mod, "fit_model"),
        "has_football_data_key": bool(os.environ.get("FOOTBALL_DATA_KEY")),
    }


@app.get("/predictions/upcoming")
async def upcoming(
    competition: Optional[str] = Query(None),
    league: Optional[str] = Query(None),
    days: int = Query(7, ge=1, le=14),
    auth: bool = Security(_auth),
):
    comp = (competition or league or "").strip().upper()
    if not comp:
        raise HTTPException(status_code=422, detail="Missing competition or league")
    try:
        fixtures = await run_in_threadpool(_upcoming, comp, days)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"model failed: {type(e).__name__}")
    return {"competition": comp, "fixtures": fixtures}


@app.get("/results/recent")
@app.get("/predictions/recent")
@app.get("/predictions/past")
async def recent_results(
    competition: Optional[str] = Query(None),
    league: Optional[str] = Query(None),
    days: int = Query(14, ge=1, le=60),
    limit: int = Query(5, ge=1, le=10),
    auth: bool = Security(_auth),
):
    comp = (competition or league or "").strip().upper()
    if not comp:
        raise HTTPException(status_code=422, detail="Missing competition or league")
    try:
        return await run_in_threadpool(_recent, comp, days, limit)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"model failed: {type(e).__name__}")
