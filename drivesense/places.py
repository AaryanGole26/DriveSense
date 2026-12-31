"""Find somewhere to stop, from OpenStreetMap. Free, no key, and only called when a stop is advised."""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request

OVERPASS = "https://overpass-api.de/api/interpreter"
KINDS = {"services": "Service area", "rest_area": "Rest area", "fuel": "Fuel station", "cafe": "Cafe", "restaurant": "Restaurant"}
_cache: dict = {}


def distance_km(a, b, c, d) -> float:
    p, q = math.radians(a), math.radians(c)
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(d - b) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def _query(lat, lon, radius_m):
    around = f"(around:{radius_m},{lat:.5f},{lon:.5f})"
    return (f'[out:json][timeout:12];(nwr["highway"~"^(services|rest_area)$"]{around};'
            f'nwr["amenity"~"^(fuel|cafe|restaurant)$"]["name"]{around};);out center 80;')


def _post(query: str) -> dict:
    req = urllib.request.Request(OVERPASS, urllib.parse.urlencode({"data": query}).encode(),
                                 {"User-Agent": "DriveSense/2.0 (github.com/AaryanGole26/DriveSense)"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def rest_stops(lat: float, lon: float, radius_km: float = 12, limit: int = 3, fetch=_post) -> list[dict]:
    """Nearest places to nap or get coffee. Real rest areas come before fuel stations and cafes.

    Distances are straight-line: enough to choose by, not to navigate by.
    """
    key = (round(lat, 2), round(lon, 2))     # about 1 km, so driving along does not hammer a free service
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < 900:
        return hit[1]
    out, seen = [], set()
    for e in fetch(_query(lat, lon, int(radius_km * 1000))).get("elements", []):
        tags, at = e.get("tags", {}), e.get("center", e)
        kind = tags.get("highway") if tags.get("highway") in KINDS else tags.get("amenity")
        if kind not in KINDS or "lat" not in at:
            continue
        name = tags.get("name") or KINDS[kind]
        if (name, kind) in seen:
            continue
        seen.add((name, kind))
        out.append(dict(name=name, kind=KINDS[kind], km=round(distance_km(lat, lon, at["lat"], at["lon"]), 1),
                        lat=at["lat"], lon=at["lon"], open24=tags.get("opening_hours") == "24/7"))
    rank = {"Service area": 0, "Rest area": 0, "Fuel station": 3, "Restaurant": 5, "Cafe": 5}
    out.sort(key=lambda p: p["km"] + rank[p["kind"]] - (2 if p["open24"] else 0))
    _cache[key] = (time.time(), out[:limit])
    return out[:limit]
