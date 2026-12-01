import os
import time
import threading
import datetime as dt

from fastapi import FastAPI, HTTPException, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool

import predict2 as model_mod

app = FastAPI(title="Lehlogonolo Predicts model API")
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"], allow_headers=["X-Api-Key"])

CACHE_SECONDS = 30 * 60
_lock = threading.Lock()
_cache: dict = {}
MARKETS = ("home", "draw", "away", "over15", "over25", "under35", "under45", "btts")


def _auth(x_api_key):
    expected = os.environ.get("MODEL_API_KEY")
    if not expected or x_api_key != expected:
        raise HTTPException(status_code=401, detail="unauthorised")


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
        if today <= d <= limit and m["homeTeam"].get("id") and m["awayTeam"].get("id"):
            out.append({"date": d, "utc": m["utcDate"], "venue": m.get("venue"),
                        "home_id": m["homeTeam"]["id"], "home_name": m["homeTeam"]["name"],
                        "away_id": m["awayTeam"]["id"], "away_name": m["awayTeam"]["name"]})
    out.sort(key=lambda f: f["utc"])
    return out[:7]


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


def _recent_results(comp, days, limit):
    """Fetch completed matches directly from football-data.org."""
    key = _key()
    today = dt.date.today()
    start = today - dt.timedelta(days=days)
    data = model_mod.api_get(
        f"/competitions/{comp}/matches",
        {"dateFrom": start.isoformat(), "dateTo": today.isoformat(), "status": "FINISHED"},
        key,
    )

    out = []
    for match in data.get("matches", []):
        home = match.get("homeTeam") or {}
        away = match.get("awayTeam") or {}
        score = match.get("score") or {}
        full_time = score.get("fullTime") or {}
        home_score = full_time.get("home")
        away_score = full_time.get("away")

        # Only return genuinely completed matches with a full-time score.
        if match.get("status") != "FINISHED" or home_score is None or away_score is None:
            continue

        out.append({
            "id": match.get("id"),
            "utc": match.get("utcDate"),
            "date": (match.get("utcDate") or "")[:10],
            "status": match.get("status"),
            "competition": {
                "id": (match.get("competition") or {}).get("id"),
                "name": (match.get("competition") or {}).get("name"),
                "code": (match.get("competition") or {}).get("code", comp),
            },
            "home": {"id": home.get("id"), "name": home.get("name")},
            "away": {"id": away.get("id"), "name": away.get("name")},
            "score": {"home": home_score, "away": away_score},
            "venue": match.get("venue"),
        })

    out.sort(key=lambda item: item.get("utc") or "", reverse=True)
    return out[:limit]


def _predict(comp, fitted, fx):
    xg, markets, top3 = model_mod.predict_match(fitted, fx)
    flagged, note = model_mod.load_warnings(comp)
    h, a = fitted["teams"][fx["home_id"]], fitted["teams"][fx["away_id"]]
    rating = lambda t, k, better: {"value": t[k], "pct": model_mod._pct(fitted, k, t[k], better)}
    return {
        "xg": {"home": xg[0], "away": xg[1]},
        "markets": {k: {"prob": markets[k]["prob"], "fair_odds": markets[k]["fair_odds"] if markets[k]["prob"] > 0 else None,
                        "warning": k in flagged} for k in MARKETS},
        "top_scores": [{"home": hs, "away": as_, "prob": pr, "fair_odds": odds} for hs, as_, pr, odds in top3],
        "ratings": {
            "home_attack": rating(h, "attack_home", True), "home_defence": rating(h, "defence_home", False),
            "away_attack": rating(a, "attack_away", True), "away_defence": rating(a, "defence_away", False),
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
            out.append({"utc": fx["utc"], "venue": fx["venue"],
                        "home": {"id": fx["home_id"], "name": fx["home_name"]},
                        "away": {"id": fx["away_id"], "name": fx["away_name"]},
                        "prediction": p})
        return out


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/predictions/upcoming")
async def upcoming(competition: str = Query(..., min_length=2, max_length=4),
                   days: int = Query(7, ge=1, le=14),
                   x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)
    comp = competition.strip().upper()
    try:
        fixtures = await run_in_threadpool(_upcoming, comp, days)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"model failed: {type(e).__name__}")
    return {"competition": comp, "generated_at": dt.datetime.utcnow().isoformat() + "Z", "fixtures": fixtures}

@app.get("/results/recent")
async def recent_results(competition: str = Query(..., min_length=2, max_length=4),
                         days: int = Query(30, ge=1, le=365),
                         limit: int = Query(10, ge=1, le=100),
                         x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)
    comp = competition.strip().upper()
    try:
        results = await run_in_threadpool(_recent_results, comp, days, limit)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"results fetch failed: {type(e).__name__}")
    return {
        "competition": comp,
        "days": days,
        "count": len(results),
        "generated_at": dt.datetime.utcnow().isoformat() + "Z",
        "results": results,
    }

