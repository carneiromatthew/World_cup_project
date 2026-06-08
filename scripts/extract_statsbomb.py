"""
Extract match-level corner / card counts from the StatsBomb open-data repo.

For every match in the selected international competitions we record:
  home team, away team, competition, season, stage (Group Stage / Round of 16 /
  Quarter-finals / Semi-finals / Final / 3rd Place Final ...), final score, and
  per-team counts of corners, yellow cards and red cards.

Detection rules (StatsBomb spec):
  - Corner    = event type "Pass" with pass.type.id == 61
  - Yellow    = card id 7  (in foul_committed.card or bad_behaviour.card)
  - Red       = card id 5 (Red Card); a Second Yellow (id 6) is also counted as a red
                (and separately tracked in the *_second_yellow columns)

Event files are cached under data/sb_cache/events/ so re-runs are cheap/resumable.
"""

import json
import os
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data", "sb_cache", "events")
OUT_CSV = os.path.join(ROOT, "data", "statsbomb_international_match_stats.csv")
os.makedirs(CACHE, exist_ok=True)

# (competition_id, season_id, friendly label)
SEASONS = [
    (43, 106, "FIFA World Cup", "2022"),
    (43, 3, "FIFA World Cup", "2018"),
    (43, 55, "FIFA World Cup", "1990"),
    (43, 54, "FIFA World Cup", "1986"),
    (43, 51, "FIFA World Cup", "1974"),
    (43, 272, "FIFA World Cup", "1970"),
    (43, 270, "FIFA World Cup", "1962"),
    (43, 269, "FIFA World Cup", "1958"),
    (55, 282, "UEFA Euro", "2024"),
    (55, 43, "UEFA Euro", "2020"),
    (72, 107, "Women's World Cup", "2023"),
    (72, 30, "Women's World Cup", "2019"),
    (53, 315, "UEFA Women's Euro", "2025"),
    (53, 106, "UEFA Women's Euro", "2022"),
    (223, 282, "Copa America", "2024"),
    (1267, 107, "African Cup of Nations", "2023"),
    (1470, 274, "FIFA U20 World Cup", "1979"),
]

CORNER_PASS_TYPE = 61
YELLOW = 7
SECOND_YELLOW = 6
RED = 5


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def get_events(match_id):
    path = os.path.join(CACHE, f"{match_id}.json")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    data = fetch_json(f"{RAW}/events/{match_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def count_match(events):
    """Return per-team dict of corner / yellow / red / second_yellow counts."""
    stat = defaultdict(lambda: {"corners": 0, "yellow": 0, "red": 0, "second_yellow": 0})
    for e in events:
        team = (e.get("team") or {}).get("name")
        if team is None:
            continue
        t = e.get("type", {})
        if t.get("name") == "Pass":
            pt = (e.get("pass") or {}).get("type") or {}
            if pt.get("id") == CORNER_PASS_TYPE:
                stat[team]["corners"] += 1
        # cards can appear in either place
        for src in ("foul_committed", "bad_behaviour"):
            card = (e.get(src) or {}).get("card") or {}
            cid = card.get("id")
            if cid == YELLOW:
                stat[team]["yellow"] += 1
            elif cid == SECOND_YELLOW:
                stat[team]["second_yellow"] += 1
                stat[team]["red"] += 1
            elif cid == RED:
                stat[team]["red"] += 1
    return stat


def main():
    # 1. collect all match metadata
    matches = []
    for comp, season, cname, syear in SEASONS:
        try:
            ms = fetch_json(f"{RAW}/matches/{comp}/{season}.json")
        except Exception as ex:
            print(f"  ! matches {cname} {syear}: {ex}")
            continue
        for m in ms:
            matches.append((cname, syear, m))
        print(f"  {cname} {syear}: {len(ms)} matches")
    print(f"Total matches: {len(matches)}")

    # 2. download events concurrently (cached)
    ev_cache = {}
    failed = {}

    def worker(mid):
        return mid, get_events(mid)

    ids = [m["match_id"] for _, _, m in matches]
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(worker, mid): mid for mid in ids}
        done = 0
        for fut in as_completed(futs):
            mid = futs[fut]
            try:
                mid, ev = fut.result()
                ev_cache[mid] = ev
            except Exception as e:
                failed[mid] = str(e)
            done += 1
            if done % 50 == 0:
                print(f"  events fetched: {done}/{len(ids)}")
    if failed:
        print(f"  ! {len(failed)} matches had no/failed event data")

    # 3. build rows
    rows = []
    for cname, syear, m in matches:
        mid = m["match_id"]
        ev = ev_cache.get(mid)
        home = m["home_team"]["home_team_name"]
        away = m["away_team"]["away_team_name"]
        if ev is None:
            hc = ac = hy = ay = hr = ar = hsy = asy = ""
        else:
            stat = count_match(ev)
            h, a = stat[home], stat[away]
            hc, ac = h["corners"], a["corners"]
            hy, ay = h["yellow"], a["yellow"]
            hr, ar = h["red"], a["red"]
            hsy, asy = h["second_yellow"], a["second_yellow"]
        rows.append({
            "competition": cname,
            "season": syear,
            "match_id": mid,
            "match_date": m.get("match_date", ""),
            "stage": m.get("competition_stage", {}).get("name", ""),
            "home_team": home,
            "away_team": away,
            "home_score": m.get("home_score", ""),
            "away_score": m.get("away_score", ""),
            "home_corners": hc, "away_corners": ac,
            "total_corners": ("" if hc == "" else hc + ac),
            "home_yellow": hy, "away_yellow": ay,
            "total_yellow": ("" if hy == "" else hy + ay),
            "home_red": hr, "away_red": ar,
            "total_red": ("" if hr == "" else hr + ar),
            "home_second_yellow": hsy, "away_second_yellow": asy,
            "has_event_data": ev is not None,
        })

    # 4. write CSV (stdlib, ordered by competition then date)
    import csv
    cols = list(rows[0].keys())
    rows.sort(key=lambda r: (r["competition"], str(r["season"]), str(r["match_date"])))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    n_ev = sum(1 for r in rows if r["has_event_data"])
    print(f"\nWrote {len(rows)} rows ({n_ev} with event data) -> {OUT_CSV}")


if __name__ == "__main__":
    main()
