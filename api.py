import os
import time
import bisect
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
    return out[:8]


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
    entry = (time.time(), fitted, upcoming, finished)
    _cache[comp] = entry
    return entry


def _get_finished(comp, key):
    hit = _cache.get(comp)
    if hit and len(hit) >= 4 and time.time() - hit[0] < CACHE_SECONDS:
        return hit[3]
    return model_mod.fetch_finished(comp, key)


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
        _, fitted, upcoming, _ = _fit(comp, days)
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


def _recent_results(comp, days, limit, with_predictions=True):
    """Fetch completed matches and enrich them with point-in-time model predictions and HIT/MISS verdicts."""
    key = _key()
    today = dt.date.today()
    start = today - dt.timedelta(days=days)
    data = model_mod.api_get(
        f"/competitions/{comp}/matches",
        {"dateFrom": start.isoformat(), "dateTo": today.isoformat(), "status": "FINISHED"},
        key,
    )

    raw_matches = []
    for match in data.get("matches", []):
        home = match.get("homeTeam") or {}
        away = match.get("awayTeam") or {}
        score = match.get("score") or {}
        full_time = score.get("fullTime") or {}
        home_score = full_time.get("home")
        away_score = full_time.get("away")

        if match.get("status") != "FINISHED" or home_score is None or away_score is None:
            continue

        raw_matches.append({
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
            "score": {"home": int(home_score), "away": int(away_score)},
            "venue": match.get("venue"),
        })

    raw_matches.sort(key=lambda item: item.get("utc") or "", reverse=True)
    selected = raw_matches[:limit]

    if not with_predictions:
        return selected, None

    with _lock:
        _use_league(comp)
        try:
            finished = _get_finished(comp, key)
        except Exception:
            finished = None

        if not finished or len(finished) < 15:
            return selected, None

        finished_sorted = sorted(finished, key=lambda m: m["date"])
        dates = [m["date"] for m in finished_sorted]
        date_models = {}

        predicted_matches = []
        hits_count = 0
        safe_total = 0
        safe_hits = 0

        for match in selected:
            utc_str = match.get("utc") or ""
            try:
                match_date = dt.date.fromisoformat(utc_str[:10]) if utc_str else today
            except Exception:
                match_date = today

            j = bisect.bisect_left(dates, match_date)
            if j < 15:
                match["prediction"] = None
                predicted_matches.append(match)
                continue

            model = date_models.get(match_date)
            if model is None:
                try:
                    model = model_mod.fit_model(finished_sorted[:j], as_of=match_date, params=model_mod.PARAMS)
                    date_models[match_date] = model
                except Exception:
                    model = None

            home_id = match.get("home", {}).get("id")
            away_id = match.get("away", {}).get("id")
            h_score = match.get("score", {}).get("home")
            a_score = match.get("score", {}).get("away")

            if model is None or not home_id or not away_id or h_score is None or a_score is None:
                match["prediction"] = None
                predicted_matches.append(match)
                continue

            fx = {"home_id": home_id, "away_id": away_id}
            try:
                xg, markets, top3 = model_mod.predict_match(model, fx)
            except Exception:
                match["prediction"] = None
                predicted_matches.append(match)
                continue

            actual = model_mod.actual_outcomes({"hg": h_score, "ag": a_score})

            home_name = match.get("home", {}).get("name", "Home")
            away_name = match.get("away", {}).get("name", "Away")

            market_labels = {
                "home": f"{home_name} Win",
                "away": f"{away_name} Win",
                "draw": "Draw",
                "over15": "Over 1.5 Goals",
                "over25": "Over 2.5 Goals",
                "under35": "Under 3.5 Goals",
                "under45": "Under 4.5 Goals",
                "btts": "Both Teams To Score",
            }

            # Select the market with the highest probability across all markets
            flagged, _ = model_mod.load_warnings(comp)
            eligible = [k for k in MARKETS if k not in flagged] or list(MARKETS)
            pick_code = max(eligible, key=lambda k: markets[k]["prob"])
            pick_label = market_labels.get(pick_code, pick_code)
            pick_prob = markets[pick_code]["prob"]
            pick_odds = markets[pick_code]["fair_odds"]

            is_hit = bool(actual[pick_code])
            if is_hit:
                hits_count += 1

            # 85%+ safe pick threshold matching your dashboard
            is_safe = pick_prob >= 0.85
            if is_safe:
                safe_total += 1
                if is_hit:
                    safe_hits += 1

            match["prediction"] = {
                "verdict": "HIT" if is_hit else "MISS",
                "hit": is_hit,
                "pick": {
                    "market": pick_code,
                    "code": pick_code,
                    "label": pick_label,
                    "prob": round(pick_prob * 100, 1),
                    "fair_odds": round(pick_odds, 2) if pick_odds else None,
                    "is_safe": is_safe,
                },
                "xg": {"home": round(xg[0], 2), "away": round(xg[1], 2)},
                "markets": {
                    k: {
                        "prob": round(markets[k]["prob"] * 100, 1),
                        "fair_odds": round(markets[k]["fair_odds"], 2) if markets[k]["prob"] > 0 else None,
                        "actual": bool(actual[k]),
                        "hit": (markets[k]["prob"] > 0.5) == bool(actual[k]),
                    }
                    for k in MARKETS
                },
                "top_scores": [
                    {
                        "home": hs,
                        "away": as_,
                        "prob": round(pr * 100, 1),
                        "fair_odds": round(odds, 2) if pr > 0 else None,
                        "hit": hs == h_score and as_ == a_score,
                    }
                    for hs, as_, pr, odds in top3
                ],
                "exact_score_hit": any(hs == h_score and as_ == a_score for hs, as_, _, _ in top3),
            }
            predicted_matches.append(match)

        total_evaluated = sum(1 for m in predicted_matches if m.get("prediction"))
        streak = 0
        for m in predicted_matches:
            p = m.get("prediction")
            if not p:
                continue
            if p.get("hit"):
                streak += 1
            else:
                break

        summary = {
            "total_evaluated": total_evaluated,
            "hits": hits_count,
            "accuracy_pct": round(hits_count / total_evaluated * 100, 1) if total_evaluated else 0.0,
            "safe_picks_total": safe_total,
            "safe_picks_hits": safe_hits,
            "safe_picks_accuracy_pct": round(safe_hits / safe_total * 100, 1) if safe_total else 0.0,
            "current_streak": streak,
        }
        return predicted_matches, summary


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
                         with_predictions: bool = Query(True),
                         x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)
    comp = competition.strip().upper()
    try:
        results, summary = await run_in_threadpool(_recent_results, comp, days, limit, with_predictions)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"results fetch failed: {type(e).__name__}")
    return {
        "competition": comp,
        "days": days,
        "count": len(results),
        "generated_at": dt.datetime.utcnow().isoformat() + "Z",
        "summary": summary,
        "results": results,
    }


@app.get("/predictions/recent")
@app.get("/predictions/past")
async def predictions_recent(competition: str = Query(..., min_length=2, max_length=4),
                             days: int = Query(30, ge=1, le=365),
                             limit: int = Query(10, ge=1, le=100),
                             x_api_key: str | None = Header(default=None)):
    return await recent_results(competition=competition, days=days, limit=limit, with_predictions=True, x_api_key=x_api_key)
