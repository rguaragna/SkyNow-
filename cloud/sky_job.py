"""
SkyNow cloud job - runs every ~10 min on GitHub Actions (phone/PC can be off).

Writes JSON the phone app reads (branch `data`):
  sky.json        satellite cloud-motion wind (low clouds), cloud cover upwind, lightning nearby
  bias.json       what SkyNow learned: forecast vs Virginia Key, by direction and time of day
  seabreeze.json  10-day sea-breeze outlook (onset, direction, strength, fail risk)
  alerts.json     recent alerts (also pushed to the phone through ntfy)
"""
import io, json, math, os, re, sys, time
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
NOW = datetime.now(timezone.utc)
VK = {"id": "8723214", "lat": 25.7314, "lon": -80.1618}
SPOT = {"lat": 25.705, "lon": -80.205}
INLAND = {"lat": 25.65, "lon": -80.43}           # Kendall-Tamiami: land side of the sea breeze
KT_PER_MS = 1.943844
NTFY = os.environ.get("NTFY_TOPIC", "").strip()
if not NTFY:                                      # fallback: topic kept in the repo (alerts are not sensitive)
    try:
        NTFY = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ntfy_topic.txt")).read().strip()
    except OSError:
        NTFY = ""
C16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
S = requests.Session()
S.headers["User-Agent"] = "SkyNow (github.com/rguaragna/SkyNow-)"


def compass(d):
    return C16[int(round((d % 360) / 22.5)) % 16]


def angd(a, b):
    return (a - b + 540) % 360 - 180


def get(url, params=None, binary=False, timeout=40):
    for i in range(3):
        try:
            r = S.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.content if binary else r.text
        except requests.RequestException:
            pass
        time.sleep(1 + i)
    return None


def jget(url, params=None):
    t = get(url, params)
    try:
        return json.loads(t) if t else None
    except ValueError:
        return None


def load(name, default):
    p = os.path.join(OUT, name)
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, separators=(",", ":"), default=str)


def hav(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    x = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(x))


def brg(a, b, c, d):
    p1, p2, dl = math.radians(a), math.radians(c), math.radians(d - b)
    return (math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                    math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))) + 360) % 360


def offset(lat, lon, b, km):
    R, br, p1, l1 = 6371.0, math.radians(b), math.radians(lat), math.radians(lon)
    p2 = math.asin(math.sin(p1) * math.cos(km / R) + math.cos(p1) * math.sin(km / R) * math.cos(br))
    l2 = l1 + math.atan2(math.sin(br) * math.sin(km / R) * math.cos(p1), math.cos(km / R) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), math.degrees(l2)


def uv(s, d):
    return -s * math.sin(math.radians(d)), -s * math.cos(math.radians(d))


def wind(u, v):
    return math.hypot(u, v), (math.degrees(math.atan2(-u, -v)) + 360) % 360


# ============================================================================ observations
def vk_wind(hours=3):
    js = jget("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", {
        "product": "wind", "station": VK["id"], "range": hours, "units": "english", "time_zone": "gmt",
        "format": "json", "application": "SkyNow"})
    out = []
    for d in (js or {}).get("data", []):
        try:
            t = datetime.strptime(d["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            out.append({"t": t, "kt": float(d["s"]), "dir": float(d["d"]) if d["d"] not in ("", None) else None,
                        "gust": float(d["g"]) if d.get("g") not in ("", None) else None})
        except (ValueError, KeyError):
            continue
    return out


def vk_air(hours=3):
    js = jget("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", {
        "product": "air_temperature", "station": VK["id"], "range": hours, "units": "english", "time_zone": "gmt",
        "format": "json", "application": "SkyNow"})
    out = []
    for d in (js or {}).get("data", []):
        try:
            out.append((datetime.strptime(d["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc), float(d["v"])))
        except (ValueError, KeyError):
            continue
    return out


# ============================================================================ satellite (GOES-East)
BUCKETS = ["noaa-goes19", "noaa-goes16"]


def s3_keys(bucket, prefix):
    xml = get(f"https://{bucket}.s3.amazonaws.com/", {"list-type": "2", "prefix": prefix})
    return re.findall(r"<Key>([^<]+)</Key>", xml or "")


def key_time(key):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    if not m:
        return None
    return datetime(int(m.group(1)), 1, 1, int(m.group(3)), int(m.group(4)), int(m.group(5)),
                    tzinfo=timezone.utc) + timedelta(days=int(m.group(2)) - 1)


def goes_recent(product, minutes=60, band=None):
    """[(bucket, key, time)] newest last, from the last `minutes`."""
    for bucket in BUCKETS:
        out = []
        for back in (1, 0):
            t = NOW - timedelta(hours=back)
            for k in s3_keys(bucket, f"{product}/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"):
                if band and f"C{band:02d}_" not in k:
                    continue
                kt = key_time(k)
                if kt and (NOW - kt).total_seconds() <= minutes * 60:
                    out.append((bucket, k, kt))
        if out:
            return sorted(out, key=lambda x: x[2])
    return []


def h5var(f, name):
    v = f[name]
    a = v[()].astype(float)
    fill = v.attrs.get("_FillValue")
    if fill is not None:
        a = np.where(a == np.asarray(fill).ravel()[0], np.nan, a)
    sf, ao = v.attrs.get("scale_factor"), v.attrs.get("add_offset")
    if sf is not None:
        a = a * float(np.asarray(sf).ravel()[0])
    if ao is not None:
        a = a + float(np.asarray(ao).ravel()[0])
    return a


def sat_steering(radius_km=150):
    """GOES Derived Motion Winds: how the LOW clouds near the bay are moving (puff steering)."""
    import h5py
    band = 2 if 12 <= NOW.hour <= 22 else 14              # visible by day, infrared by night
    files = goes_recent("ABI-L2-DMWC", 90, band) or goes_recent("ABI-L2-DMWC", 90)
    if not files:
        return {"ok": False, "why": "no recent cloud-motion file"}
    bucket, key, kt = files[-1]
    raw = get(f"https://{bucket}.s3.amazonaws.com/{key}", binary=True, timeout=90)
    if not raw:
        return {"ok": False, "why": "download failed"}
    with h5py.File(io.BytesIO(raw), "r") as f:
        names = list(f.keys())
        la, lo = h5var(f, "lat"), h5var(f, "lon")
        spd, dr = h5var(f, "wind_speed"), h5var(f, "wind_direction")
        pr = h5var(f, "pressure") if "pressure" in names else np.full(len(la), np.nan)
        dqf = f["DQF"][()] if "DQF" in names else np.zeros(len(la))
    km = np.array([hav(SPOT["lat"], SPOT["lon"], a, b) if np.isfinite(a) and np.isfinite(b) else 9e9 for a, b in zip(la, lo)])
    ok = (km <= radius_km) & (dqf == 0) & np.isfinite(spd) & np.isfinite(dr)
    if not ok.any():
        return {"ok": False, "why": "no tracked clouds near the bay", "time": kt.isoformat(), "band": band}
    low = ok & (pr >= 800)
    if low.sum() < 3:
        low = ok & (pr >= 700)
    if low.sum() < 3:                                    # only high cloud tracked: it doesn't steer puffs
        hi = ok & np.isfinite(pr)
        return {"ok": False, "why": "no low clouds tracked (only high cloud)" if hi.any() else "no low clouds tracked",
                "time": kt.isoformat(), "band": "visible" if band == 2 else "infrared",
                "age_min": round((NOW - kt).total_seconds() / 60)}
    sel = low
    us = [uv(s * KT_PER_MS, d) for s, d in zip(spd[sel], dr[sel])]
    s, d = wind(float(np.mean([u for u, _ in us])), float(np.mean([v for _, v in us])))
    return {"ok": True, "kt": round(s, 1), "dir": round(d), "compass": compass(d), "n": int(sel.sum()),
            "low_clouds": bool(low.sum() >= 3), "pressure_hpa": round(float(np.nanmedian(pr[sel])))
            if np.isfinite(pr[sel]).any() else None, "band": "visible" if band == 2 else "infrared",
            "time": kt.isoformat(), "age_min": round((NOW - kt).total_seconds() / 60)}


def scan_angles(lat, lon, p):
    req, rpol, h, lon0 = p["semi_major_axis"], p["semi_minor_axis"], p["perspective_point_height"], p["longitude_of_projection_origin"]
    H, phi, lam = h + req, math.radians(lat), math.radians(lon)
    e2 = (req ** 2 - rpol ** 2) / req ** 2
    phic = math.atan((rpol ** 2 / req ** 2) * math.tan(phi))
    rc = rpol / math.sqrt(1 - e2 * math.cos(phic) ** 2)
    sx = H - rc * math.cos(phic) * math.cos(lam - math.radians(lon0))
    sy = -rc * math.cos(phic) * math.sin(lam - math.radians(lon0))
    sz = rc * math.sin(phic)
    return math.asin(-sy / math.sqrt(sx ** 2 + sy ** 2 + sz ** 2)), math.atan(sz / sx)


def sat_clouds(wind_from):
    """GOES clear-sky mask: cloud fraction overhead and upwind (5-45 km) of the race area."""
    import h5py
    files = goes_recent("ABI-L2-ACMC", 40)
    if not files:
        return {"ok": False, "why": "no recent cloud-mask file"}
    bucket, key, kt = files[-1]
    raw = get(f"https://{bucket}.s3.amazonaws.com/{key}", binary=True, timeout=90)
    if not raw:
        return {"ok": False, "why": "download failed"}
    with h5py.File(io.BytesIO(raw), "r") as f:
        bcm = f["BCM"][()]
        xs, ys = h5var(f, "x"), h5var(f, "y")
        pa = f["goes_imager_projection"].attrs
        proj = {k: float(np.asarray(pa[k]).ravel()[0]) for k in
                ("semi_major_axis", "semi_minor_axis", "perspective_point_height", "longitude_of_projection_origin")}

    def at(la, lo, box=2):
        x, y = scan_angles(la, lo, proj)
        i, j = int(np.argmin(np.abs(ys - y))), int(np.argmin(np.abs(xs - x)))
        w = bcm[max(0, i - box):i + box + 1, max(0, j - box):j + box + 1].astype(float)
        w = w[(w == 0) | (w == 1)]
        return round(float(w.mean()), 2) if w.size else None
    up = [(d, at(*offset(SPOT["lat"], SPOT["lon"], wind_from, d))) for d in (5, 10, 20, 30, 45)] if wind_from is not None else []
    vals = [v for d, v in up if v is not None and d >= 10]
    quads = {q: at(*offset(SPOT["lat"], SPOT["lon"], b, 40)) for q, b in (("N", 0), ("E", 90), ("S", 180), ("W", 270))}
    return {"ok": True, "overhead": at(SPOT["lat"], SPOT["lon"]), "upwind": up,
            "upwind_mean": round(float(np.mean(vals)), 2) if vals else None, "quadrants_40km": quads,
            "time": kt.isoformat(), "age_min": round((NOW - kt).total_seconds() / 60)}


def lightning(minutes=10):
    """GOES GLM flashes in the last `minutes`: count by distance and side of the bay."""
    import h5py
    files = goes_recent("GLM-L2-LCFA", minutes + 3)
    files = [f for f in files if (NOW - f[2]).total_seconds() <= minutes * 60]
    if not files:
        return {"ok": False, "why": "no recent lightning files"}
    pts = []
    for bucket, key, _ in files[-40:]:
        raw = get(f"https://{bucket}.s3.amazonaws.com/{key}", binary=True, timeout=30)
        if not raw:
            continue
        try:
            with h5py.File(io.BytesIO(raw), "r") as f:
                if "flash_lat" not in f:
                    continue
                la, lo = h5var(f, "flash_lat"), h5var(f, "flash_lon")
            for a, b in zip(np.atleast_1d(la), np.atleast_1d(lo)):
                if np.isfinite(a) and np.isfinite(b) and abs(a - SPOT["lat"]) < 2.5 and abs(b - SPOT["lon"]) < 2.5:
                    km = hav(SPOT["lat"], SPOT["lon"], a, b)
                    if km <= 150:
                        pts.append((km, brg(SPOT["lat"], SPOT["lon"], a, b)))
        except (OSError, KeyError, ValueError):
            continue
    near = [p for p in pts if p[0] <= 40]
    side = {}
    for km, b in pts:
        q = compass(b)
        side[q] = side.get(q, 0) + 1
    nearest = min(pts) if pts else None
    return {"ok": True, "minutes": minutes, "files": len(files), "flashes_150km": len(pts), "flashes_40km": len(near),
            "nearest_nm": round(nearest[0] * 0.54, 1) if nearest else None,
            "nearest_from": compass(nearest[1]) if nearest else None, "by_side": side}


# ============================================================================ self-correction
def sector8(d):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(round((d % 360) / 45)) % 8]


def block(h_local):
    return "night" if h_local < 7 else "morning" if h_local < 12 else "afternoon" if h_local < 18 else "evening"


def build_bias(days=90):
    """Forecast (Open-Meteo best match, the one the app shows) vs what Virginia Key measured.
    -> speed ratio and direction offset by forecast direction and time of day."""
    end = (NOW - timedelta(days=1)).date()
    start = end - timedelta(days=days)
    fc = jget("https://historical-forecast-api.open-meteo.com/v1/forecast", {
        "latitude": VK["lat"], "longitude": VK["lon"], "start_date": str(start), "end_date": str(end),
        "hourly": "wind_speed_10m,wind_direction_10m", "wind_speed_unit": "kn", "timezone": "GMT"})
    if not fc or "hourly" not in fc:
        return None
    F = {t: (k, d) for t, k, d in zip(fc["hourly"]["time"], fc["hourly"]["wind_speed_10m"], fc["hourly"]["wind_direction_10m"])
         if k is not None and d is not None}
    obs = {}
    cur = start
    while cur <= end:                                     # CO-OPS hourly, a month at a time
        stop = min(cur + timedelta(days=30), end)
        js = jget("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", {
            "product": "wind", "station": VK["id"], "begin_date": cur.strftime("%Y%m%d"), "end_date": stop.strftime("%Y%m%d"),
            "interval": "h", "units": "english", "time_zone": "gmt", "format": "json", "application": "SkyNow"})
        for d in (js or {}).get("data", []):
            try:
                if d["d"] in ("", None):
                    continue
                obs[d["t"].replace(" ", "T")] = (float(d["s"]), float(d["d"]))
            except (ValueError, KeyError):
                pass
        cur = stop + timedelta(days=1)
    cells, n_pairs = {}, 0
    for t, (fk, fd) in F.items():
        o = obs.get(t)
        if not o or fk < 3:
            continue
        n_pairs += 1
        ok_, od = o
        hl = (int(t[11:13]) - 5) % 24
        key = f"{sector8(fd)}|{block(hl)}"
        c = cells.setdefault(key, {"r": [], "dd": []})
        c["r"].append(ok_ / fk)
        if ok_ >= 3:
            c["dd"].append(angd(od, fd))
    table = {}
    for k, c in cells.items():
        if len(c["r"]) < 15:
            continue
        r = float(np.median(c["r"]))
        dd = c["dd"]
        off = math.degrees(math.atan2(np.mean(np.sin(np.radians(dd))), np.mean(np.cos(np.radians(dd))))) if dd else 0.0
        table[k] = {"ratio": round(min(1.6, max(0.6, r)), 2), "dir_off": round(off), "n": len(c["r"])}
    if not table:
        return None
    # plain-language lessons, biggest first
    lessons = []
    for k, v in sorted(table.items(), key=lambda kv: -abs(kv[1]["ratio"] - 1) * kv[1]["n"]):
        sec, blk = k.split("|")
        bits = []
        if abs(v["ratio"] - 1) >= 0.12:
            bits.append(f"{'stronger' if v['ratio'] > 1 else 'lighter'} than forecast by {abs(v['ratio'] - 1) * 100:.0f}%")
        if abs(v["dir_off"]) >= 10:
            bits.append(f"{'veered' if v['dir_off'] > 0 else 'backed'} {abs(v['dir_off'])} deg from forecast")
        if bits:
            lessons.append(f"{sec} wind, {blk}: actually {' and '.join(bits)} ({v['n']} hours)")
    return {"built_utc": NOW.isoformat(), "days": days, "pairs": n_pairs, "station": "NOAA Virginia Key 8723214",
            "forecast": "Open-Meteo best match (same as the app's forecast)", "table": table, "lessons": lessons[:8]}


def corr(b, kt, d, hl):
    if not b or kt is None or d is None:
        return kt, d
    c = b["table"].get(f"{sector8(d)}|{block(hl)}")
    if not c:
        return kt, d
    return kt * c["ratio"], (d + c["dir_off"]) % 360


# ============================================================================ sea breeze
def sea_breeze(bias):
    """10-day sea-breeze outlook for the bay."""
    pts = f"{VK['lat']},{INLAND['lat']}", f"{VK['lon']},{INLAND['lon']}"
    js = jget("https://api.open-meteo.com/v1/forecast", {
        "latitude": pts[0], "longitude": pts[1], "forecast_days": 10, "timezone": "America/New_York",
        "wind_speed_unit": "kn", "temperature_unit": "fahrenheit",
        "hourly": "wind_speed_10m,wind_direction_10m,temperature_2m,wind_speed_925hPa,wind_direction_925hPa,"
                  "precipitation_probability,cape,cloud_cover"})
    if not isinstance(js, list) or len(js) < 2:
        return None
    sea, land = js[0]["hourly"], js[1]["hourly"]
    sst = jget("https://marine-api.open-meteo.com/v1/marine", {
        "latitude": VK["lat"], "longitude": VK["lon"], "forecast_days": 10, "timezone": "America/New_York",
        "hourly": "sea_surface_temperature"})
    sstv = (sst or {}).get("hourly", {}).get("sea_surface_temperature") or []
    days = {}
    for i, t in enumerate(sea["time"]):
        days.setdefault(t[:10], []).append(i)
    out = []
    today = (NOW - timedelta(hours=5)).date().isoformat()
    for day, idx in days.items():
        if day < today:
            continue
        H = {int(sea["time"][i][11:13]): i for i in idx}
        if not all(h in H for h in range(8, 19)):
            continue
        g = lambda arr, h: arr[H[h]] if h in H and arr[H[h]] is not None else None
        rows = []
        for h in range(8, 19):
            k, d = corr(bias, g(sea["wind_speed_10m"], h), g(sea["wind_direction_10m"], h), h)
            rows.append((h, k, d))
        gk = [g(sea["wind_speed_925hPa"], h) for h in (11, 12, 13)]
        gd = [g(sea["wind_direction_925hPa"], h) for h in (11, 12, 13)]
        gk = [x for x in gk if x is not None]
        gd = [x for x in gd if x is not None]
        if not gk or not gd:
            continue
        gu = np.mean([uv(k, d)[0] for k, d in zip(gk, gd)])
        gv = np.mean([uv(k, d)[1] for k, d in zip(gk, gd)])
        gkt, gdir = wind(gu, gv)
        land_max = max([g(land["temperature_2m"], h) for h in range(12, 17) if g(land["temperature_2m"], h) is not None] or [None]) \
            if any(g(land["temperature_2m"], h) is not None for h in range(12, 17)) else None
        si = [sstv[H[h]] for h in range(12, 17) if h in H and H[h] < len(sstv) and sstv[H[h]] is not None]
        water = float(np.mean(si)) * 9 / 5 + 32 if si else g(sea["temperature_2m"], 7)
        dT = land_max - water if land_max is not None and water is not None else None
        rain = max([g(sea["precipitation_probability"], h) or 0 for h in range(12, 18)])
        cape = max([g(sea["cape"], h) or 0 for h in range(12, 18)])
        cloud = np.mean([g(land["cloud_cover"], h) or 0 for h in range(10, 15)])
        onshore = lambda d: d is not None and 60 <= d <= 170
        am = [r for r in rows if 8 <= r[0] <= 10 and r[1] is not None]
        am_k = min(r[1] for r in am) if am else None
        am_d = am[0][2] if am else None
        onset = None
        for h, k, d in rows:
            if h < 10 or k is None:
                continue
            if onshore(d) and ((am_d is not None and not onshore(am_d)) or (am_k is not None and k - am_k >= 3) or
                               (am_d is not None and abs(angd(d, am_d)) >= 30)):
                onset = h
                break
        pmr = [r for r in rows if 14 <= r[0] <= 17 and r[1] is not None]
        pu = np.mean([uv(r[1], r[2])[0] for r in pmr]) if pmr else 0
        pv = np.mean([uv(r[1], r[2])[1] for r in pmr]) if pmr else 0
        pk, pd_ = wind(pu, pv)
        gradient_on = 45 <= gdir <= 170
        gradient_off = 190 <= gdir <= 350
        notes, risk = [], 0
        if dT is not None and dT < 2:
            risk += 2; notes.append(f"land barely warmer than the water ({dT:+.0f}F): weak or no sea breeze")
        elif dT is not None and dT >= 6:
            notes.append(f"land {dT:.0f}F warmer than the water: strong sea-breeze push")
        light = gkt < 5
        if light:
            notes.append(f"almost no gradient wind ({gkt:.0f} kt): pure sea breeze, sets up late morning from {compass(pd_)}")
        elif gradient_off and gkt > 14:
            risk += 2; notes.append(f"offshore gradient {gkt:.0f} kt from {compass(gdir)}: likely pinned at the beach / fails")
        elif gradient_off and gkt > 8 and not light:
            risk += 1; notes.append(f"offshore gradient {gkt:.0f} kt from {compass(gdir)}: late, sharp arrival with a light patch before")
        elif gradient_off and not light:
            notes.append(f"light offshore gradient from {compass(gdir)}: classic sea breeze, sharp shift to {compass(pd_)}")
        elif gradient_on and not light:
            notes.append(f"onshore gradient {gkt:.0f} kt from {compass(gdir)}: sea breeze adds to it, {compass(pd_)} building through the afternoon")
        if rain >= 60 or (rain >= 35 and cape >= 1500):
            risk += 1 if rain < 70 else 2
            notes.append(f"storms possible (rain {rain:.0f}%, CAPE {cape:.0f}): outflow can wipe it out")
        if cloud >= 75:
            risk += 1; notes.append("cloudy over land late morning: slower heating, later/weaker")
        if onset is None and not gradient_on:
            if gradient_off and gkt <= 12 and (dT or 0) >= 3:
                onset = 13 if gkt > 6 else 12
                notes.append("model doesn't show the turn; estimated from the gradient")
            else:
                risk += 1
        if (gradient_on or light) and onset is None:
            onset = 11 if gradient_on else 12
        risk_txt = "low" if risk <= 0 else "medium" if risk <= 2 else "high"
        out.append({"date": day, "onset_local_hour": onset, "dir": round(pd_), "compass": compass(pd_),
                    "kt": round(pk, 1), "max_kt": round(max(r[1] for r in pmr), 1) if pmr else None,
                    "gradient": {"kt": round(gkt, 1), "dir": round(gdir), "compass": compass(gdir)},
                    "land_minus_water_F": round(dT, 1) if dT is not None else None, "rain_pct": rain, "cape": round(cape),
                    "fail_risk": risk_txt, "notes": notes})
    return {"built_utc": NOW.isoformat(), "corrected": bool(bias), "days": out}


# ============================================================================ alerts
def push(title, msg, tags="sailboat", prio="default"):
    if not NTFY:
        return False
    try:
        r = S.post(f"https://ntfy.sh/{NTFY}", data=msg.encode(), headers={"Title": title, "Tags": tags, "Priority": prio}, timeout=15)
        return r.status_code == 200
    except requests.RequestException:
        return False


def check_alerts(vk, air, sky, sb):
    st = load("alert_state.json", {"last": {}, "recent": []})
    last = st["last"]
    fired = []
    hl = (NOW - timedelta(hours=5)).hour

    def cool(kind, minutes=15):
        t = last.get(kind)
        return t is None or (NOW - datetime.fromisoformat(t)).total_seconds() > minutes * 60

    def fire(kind, title, msg, tags, prio="default", minutes=15):
        if not cool(kind, minutes):
            return
        last[kind] = NOW.isoformat()
        ok = push(title, msg, tags, prio)
        fired.append({"utc": NOW.isoformat(), "kind": kind, "title": title, "text": msg, "pushed": ok})
    if vk and (NOW - vk[-1]["t"]).total_seconds() <= 20 * 60:
        nw = vk[-1]
        for o in reversed(vk[:-1]):
            gap = (nw["t"] - o["t"]).total_seconds() / 60
            if gap > 30:
                break
            if o["kt"] < 15 <= nw["kt"]:
                fire("speed", "Wind up through 15 kt", f"Virginia Key {o['kt']:.0f} -> {nw['kt']:.0f} kt in {gap:.0f} min "
                     f"(gust {nw['gust'] or '-'})", "dash", "high")
                break
            if o["dir"] is not None and nw["dir"] is not None and abs(angd(nw["dir"], o["dir"])) >= 45 and nw["kt"] >= 4:
                fire("turn", f"{abs(angd(nw['dir'], o['dir'])):.0f} deg wind shift",
                     f"{o['dir']:.0f} ({compass(o['dir'])}) -> {nw['dir']:.0f} ({compass(nw['dir'])}) in {gap:.0f} min, {nw['kt']:.0f} kt",
                     "arrows_counterclockwise", "high")
                break
        # sea breeze arriving: offshore/along-shore an hour ago, onshore now, and air cooling
        if 9 <= hl <= 18:
            old = [r for r in vk if 50 <= (nw["t"] - r["t"]).total_seconds() / 60 <= 90 and r["dir"] is not None]
            cooled = (air[-1][1] - air[0][1]) if len(air) >= 2 else 0
            if old and nw["dir"] is not None and 60 <= nw["dir"] <= 160 and not (45 <= old[0]["dir"] <= 175) \
                    and abs(angd(nw["dir"], old[0]["dir"])) >= 35 and (nw["kt"] - old[0]["kt"] >= 2 or cooled <= -1):
                fire("seabreeze", "Sea breeze arriving", f"Wind turned {compass(old[0]['dir'])} -> {compass(nw['dir'])} "
                     f"{nw['kt']:.0f} kt{f', air {cooled:+.1f}F' if cooled else ''}", "ocean", minutes=240)
    lt = (sky or {}).get("lightning") or {}
    if lt.get("ok") and lt.get("flashes_40km", 0) >= 3:
        fire("lightning", "Lightning within 22 nm", f"{lt['flashes_40km']} flashes in {lt['minutes']} min, nearest "
             f"{lt['nearest_nm']} nm to the {lt['nearest_from']}", "zap,warning", "urgent", minutes=30)
    cl = (sky or {}).get("clouds") or {}
    if lt.get("ok") and lt.get("flashes_150km", 0) >= 10 and not lt.get("flashes_40km"):
        west = sum(v for k, v in lt.get("by_side", {}).items() if k in ("SW", "WSW", "W", "WNW", "NW", "SSW"))
        if west >= 8:
            fire("storm_west", "Storms building to the west", f"{west} lightning flashes to the W/SW/NW within 80 nm in "
                 f"{lt['minutes']} min - watch for outflow / big shift", "cloud_with_lightning", "high", minutes=90)
    rr = (sky or {}).get("radar_rain") or {}
    if rr.get("ok") and rr.get("nearest_heavy_nm") is not None and rr["nearest_heavy_nm"] <= 12 and (rr.get("age_min") or 99) <= 20:
        fire("rain", f"Heavy rain {rr['nearest_heavy_nm']} nm {rr.get('nearest_heavy_from', '')}",
             f"{rr.get('heavy_area_km2')} km2 of heavy rain (0.3+ in/h, clutter-filtered radar) near the bay - expect a big puff/shift ahead of it, then a hole",
             "umbrella", "high", minutes=45)
    for c in ((sky or {}).get("storm_cells") or {}).get("cells", []):
        if c.get("eta_min") and c["eta_min"] <= 45 and (c.get("max_dbz") or 0) >= 45:
            fire("cell", f"Storm cell reaching the bay in ~{c['eta_min']} min", f"{c['dist_nm']} nm {c['from']}, {c['max_dbz']} dBZ, "
                 f"moving {c.get('kt')} kt", "cloud_with_lightning_and_rain", "urgent", minutes=45)
            break
    # morning heads-up for today's sea breeze (once per day, 8-9 am)
    if 8 <= hl <= 9 and sb and cool("sb_outlook", 20 * 60):
        today = (NOW - timedelta(hours=5)).date().isoformat()
        d = next((x for x in sb["days"] if x["date"] == today), None)
        if d and d.get("onset_local_hour"):
            h = d["onset_local_hour"]
            fire("sb_outlook", "Today's sea breeze", f"~{h % 12 or 12}{'pm' if h >= 12 else 'am'} from {d['compass']} "
                 f"{d['kt']:.0f} kt (max {d['max_kt'] or '-'}), fail risk {d['fail_risk']}", "ocean", minutes=20 * 60)
    st["recent"] = (fired + st["recent"])[:30]
    save("alert_state.json", st)
    return st["recent"]


# ============================================================================ main
def main():
    t0 = time.time()
    state = load("job_state.json", {})
    vk = vk_wind(3)
    air = vk_air(3)
    base_dir = next((r["dir"] for r in reversed(vk) if r["dir"] is not None), None)
    sky = {"built_utc": NOW.isoformat()}
    for name, fn in (("steering", lambda: sat_steering()), ("clouds", lambda: sat_clouds(base_dir)),
                     ("lightning", lambda: lightning(10))):
        try:
            sky[name] = fn()
        except Exception as ex:                                      # one feed must not kill the rest
            sky[name] = {"ok": False, "why": f"{type(ex).__name__}: {ex}"[:160]}
    import feeds2
    for name, fn in (("radar_wind", lambda: feeds2.radar_wind(get, NOW)), ("radar_rain", lambda: feeds2.mrms_rain(get, NOW)),
                     ("storm_cells", lambda: feeds2.storm_cells(jget)), ("ndbc", lambda: feeds2.ndbc(get, NOW))):
        try:
            sky[name] = fn()
        except Exception as ex:
            sky[name] = {"ok": False, "why": f"{type(ex).__name__}: {ex}"[:200]}
    try:
        import predictor
        sky["learned"] = predictor.live(get, NOW)
    except Exception as ex:
        sky["learned"] = {"ok": False, "why": f"{type(ex).__name__}: {ex}"[:200]}
    old = load("sky.json", {}).get("ascat")                       # ASCAT passes are hours apart: refresh every 30 min
    if old and old.get("ok") and (old.get("age_h") or 99) < 12 and (NOW - datetime.fromisoformat(old.get("checked", "2000-01-01T00:00:00+00:00"))).total_seconds() < 1800:
        sky["ascat"] = old
    else:
        try:
            sky["ascat"] = feeds2.ascat(jget, NOW)
        except Exception as ex:
            sky["ascat"] = {"ok": False, "why": f"{type(ex).__name__}: {ex}"[:200]}
        sky["ascat"]["checked"] = NOW.isoformat()
    save("sky.json", sky)
    # self-correction: rebuild once a day
    bias = load("bias.json", None)
    if not bias or (NOW - datetime.fromisoformat(bias["built_utc"])).total_seconds() > 20 * 3600:
        try:
            nb = build_bias()
            if nb:
                bias = nb
                save("bias.json", bias)
        except Exception as ex:
            print("bias failed:", ex)
    # sea breeze: hourly
    sb = load("seabreeze.json", None)
    if not sb or (NOW - datetime.fromisoformat(sb["built_utc"])).total_seconds() > 55 * 60:
        try:
            nsb = sea_breeze(bias)
            if nsb:
                sb = nsb
                save("seabreeze.json", sb)
        except Exception as ex:
            print("sea breeze failed:", ex)
    recent = check_alerts(vk, air, sky, sb)
    save("alerts.json", {"built_utc": NOW.isoformat(), "push_enabled": bool(NTFY), "recent": recent})
    state.update(last_run=NOW.isoformat(), took_s=round(time.time() - t0, 1))
    save("job_state.json", state)
    print(json.dumps(sky, default=str)[:6000])
    print("bias cells:", len((bias or {}).get("table", {})), "| sea-breeze days:", len((sb or {}).get("days", [])),
          "| alerts:", len(recent), "| took", state["took_s"], "s")


if __name__ == "__main__":
    main()
