"""
Extra SkyNow feeds (cloud job):
  radar_wind()   Miami Doppler radar (KAMX) - wind measured a few hundred to ~1,500 ft up (VAD from the
                 0.5 deg velocity scan), plus rain cells near the bay from the reflectivity scan
  storm_cells()  NWS radar storm-cell table (position, strength, motion) via Iowa Environmental Mesonet
  ascat()        EUMETSAT MetOp ASCAT scatterometer: wind MEASURED on the ocean surface (via NOAA CoastWatch)
  ndbc()         more stations: NDBC C-MAN/buoys around South Florida (Fowey Rocks, Molasses Reef, ...)
"""
import io, math, re
from datetime import datetime, timedelta, timezone

import numpy as np

KAMX = (25.6111, -80.4128)
SPOT = (25.705, -80.205)


def _hav(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    x = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(x))


def _brg(a, b, c, d):
    p1, p2, dl = math.radians(a), math.radians(c), math.radians(d - b)
    return (math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                    math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))) + 360) % 360


C16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
compass = lambda d: C16[int(round((d % 360) / 22.5)) % 16]


# ---------------------------------------------------------------------------- radar (NEXRAD level 3 on AWS)
def _l3_latest(get, now, product, minutes=30):
    """Newest KAMX level-3 file for a product code (e.g. N0G velocity, N0B reflectivity)."""
    for bucket in ("unidata-nexrad-level3",):
        keys = []
        for back in (1, 0):
            t = now - timedelta(hours=back)
            pre = f"AMX_{product}_{t:%Y_%m_%d_%H}"
            xml = get(f"https://{bucket}.s3.amazonaws.com/", {"list-type": "2", "prefix": pre})
            keys += re.findall(r"<Key>([^<]+)</Key>", xml or "")
        good = []
        for k in keys:
            m = re.search(r"(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})", k)
            if m:
                kt = datetime(*map(int, m.groups()), tzinfo=timezone.utc)
                if (now - kt).total_seconds() <= minutes * 60:
                    good.append((kt, bucket, k))
        if good:
            return sorted(good)[-1]
    return None


def radar_wind(get, now):
    """VAD: fit u, v to the radial velocities on rings around the radar -> wind at the ring's height."""
    try:
        import metpy  # noqa: F401
    except ImportError:
        return {"ok": False, "why": "metpy not installed"}
    hit = _l3_latest(get, now, "N0G") or _l3_latest(get, now, "N0U") or _l3_latest(get, now, "N0V")
    if not hit:
        return {"ok": False, "why": "no recent Miami radar velocity scan"}
    kt_, bucket, key = hit
    from metpy.io import Level3File
    raw = get(f"https://{bucket}.s3.amazonaws.com/{key}", binary=True, timeout=60)
    if not raw:
        return {"ok": False, "why": "radar download failed"}
    f = Level3File(io.BytesIO(raw))
    dd = f.sym_block[0][0]
    az = np.radians(np.asarray(dd["start_az"], float))
    vel = np.asarray(f.map_data(dd["data"]), float)            # m/s, + = away from radar
    ngates = vel.shape[1]
    max_km = getattr(f, "max_range", None) or 300.0
    gate_km = max_km / ngates if max_km and ngates else 0.25
    rng = (np.arange(ngates) + 0.5) * gate_km
    elev = math.radians(0.5)
    rings = []
    for r_km in (8, 15, 25, 40):
        j0, j1 = np.searchsorted(rng, r_km - 1.5), np.searchsorted(rng, r_km + 1.5)
        v = np.nanmean(vel[:, j0:j1], axis=1) if j1 > j0 else None
        if v is None:
            continue
        ok = np.isfinite(v)
        if ok.sum() < 90 or (ok.sum() / len(v)) < 0.35:     # need echoes (clear-air or rain) around most of the ring
            continue
        A = np.column_stack([np.sin(az[ok]) * math.cos(elev), np.cos(az[ok]) * math.cos(elev), np.ones(ok.sum())])
        sol, *_ = np.linalg.lstsq(A, v[ok], rcond=None)
        u, vv = sol[0], sol[1]
        resid = v[ok] - A @ sol
        spd = math.hypot(u, vv) * 1.943844
        frm = (math.degrees(math.atan2(-u, -vv)) + 360) % 360
        h_m = r_km * 1000 * math.sin(elev) + (r_km * 1000) ** 2 / (2 * 4 / 3 * 6.371e6) + 5
        rings.append({"range_km": r_km, "height_ft": round(h_m * 3.281), "kt": round(spd, 1), "dir": round(frm),
                      "compass": compass(frm), "fit_err_kt": round(float(np.sqrt(np.mean(resid ** 2))) * 1.943844, 1),
                      "coverage": round(float(ok.mean()), 2)})
    out = {"ok": bool(rings), "time": kt_.isoformat(), "age_min": round((now - kt_).total_seconds() / 60),
           "product": key.split("_")[1], "levels": rings}
    if not rings:
        out["why"] = "too few radar echoes around the radar for a wind fit (very clean air)"
    # radial wind along the beam that crosses the race area
    try:
        b = math.radians(_brg(*KAMX, *SPOT))
        i = int(np.argmin(np.abs(((az - b + math.pi) % (2 * math.pi)) - math.pi)))
        d_km = _hav(*KAMX, *SPOT)
        j0, j1 = np.searchsorted(rng, d_km - 3), np.searchsorted(rng, d_km + 3)
        seg = vel[max(0, i - 2):i + 3, j0:j1]
        if np.isfinite(seg).any():
            out["over_race_area"] = {"radial_kt": round(float(np.nanmean(seg)) * 1.943844, 1),
                                     "beam_from_radar_deg": round(math.degrees(b)), "height_ft": round(
                                         (d_km * 1000 * math.sin(elev) + (d_km * 1000) ** 2 / (2 * 4 / 3 * 6.371e6)) * 3.281)}
    except Exception:
        pass
    return out


def radar_rain(get, now):
    """Rain near the bay from the 0.5 deg reflectivity scan: strongest echo by side, nearest heavy cell."""
    try:
        from metpy.io import Level3File
    except ImportError:
        return {"ok": False, "why": "metpy not installed"}
    hit = _l3_latest(get, now, "N0B") or _l3_latest(get, now, "N0Q") or _l3_latest(get, now, "N0R")
    if not hit:
        return {"ok": False, "why": "no recent Miami radar reflectivity scan"}
    kt_, bucket, key = hit
    raw = get(f"https://{bucket}.s3.amazonaws.com/{key}", binary=True, timeout=60)
    if not raw:
        return {"ok": False, "why": "radar download failed"}
    f = Level3File(io.BytesIO(raw))
    dd = f.sym_block[0][0]
    az = np.asarray(dd["start_az"], float)
    dbz = np.asarray(f.map_data(dd["data"]), float)
    ngates = dbz.shape[1]
    max_km = getattr(f, "max_range", None) or 460.0
    gate_km = max_km / ngates
    rng = (np.arange(ngates) + 0.5) * gate_km
    # convert each echo to position relative to the race area
    A, R = np.meshgrid(np.radians(az), rng, indexing="ij")
    keep = np.isfinite(dbz) & (dbz >= 25) & (R <= 160)
    if not keep.any():
        return {"ok": True, "time": kt_.isoformat(), "age_min": round((now - kt_).total_seconds() / 60),
                "rain_within_40nm": False, "nearest_heavy_nm": None, "by_side": {}}
    x = R[keep] * np.sin(A[keep]) - 0.0
    y = R[keep] * np.cos(A[keep])
    # race area offset from radar (km)
    sx = _hav(KAMX[0], KAMX[1], KAMX[0], SPOT[1]) * (1 if SPOT[1] > KAMX[1] else -1)
    sy = _hav(KAMX[0], KAMX[1], SPOT[0], KAMX[1]) * (1 if SPOT[0] > KAMX[0] else -1)
    dx, dy = x - sx, y - sy
    dist = np.hypot(dx, dy)
    brg = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    z = dbz[keep]
    side = {}
    for q, b0 in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
        m = (np.abs(((brg - b0 + 180) % 360) - 180) <= 45) & (dist <= 75)
        if m.any():
            side[q] = {"max_dbz": round(float(z[m].max())), "echoes": int(m.sum())}
    heavy = z >= 40
    near = dist <= 75
    nh = float(dist[heavy].min()) if heavy.any() else None
    return {"ok": True, "time": kt_.isoformat(), "age_min": round((now - kt_).total_seconds() / 60),
            "overhead_dbz": round(float(z[dist <= 5].max())) if (dist <= 5).any() else None,
            "rain_within_40nm": bool(near.any()), "max_dbz_40nm": round(float(z[near].max())) if near.any() else None,
            "nearest_heavy_nm": round(nh * 0.54, 1) if nh is not None else None,
            "nearest_heavy_from": compass(float(brg[heavy][np.argmin(dist[heavy])])) if heavy.any() else None,
            "by_side": side}


def storm_cells(jget):
    js = jget("https://mesonet.agron.iastate.edu/api/1/nexrad_storm_attributes.json", {"radar": "AMX"})
    rows = (js or {}).get("data") or []
    if js is None:                                     # legacy GeoJSON endpoint
        js = jget("https://mesonet.agron.iastate.edu/geojson/nexrad_attr.geojson", {"radar": "AMX"})
        rows = [dict(f.get("properties", {}), lat=f["geometry"]["coordinates"][1], lon=f["geometry"]["coordinates"][0])
                for f in (js or {}).get("features", []) if f.get("geometry")]
    out = []
    for r in rows:
        try:
            la, lo = float(r.get("lat")), float(r.get("lon"))
        except (TypeError, ValueError):
            continue
        km = _hav(*SPOT, la, lo)
        if km > 150:
            continue
        mv_dir, mv_kt = r.get("drct"), r.get("sknt")
        eta = None
        if mv_dir is not None and mv_kt:
            toward = (_brg(la, lo, *SPOT))
            heading = (float(mv_dir) + 180) % 360 if False else float(mv_dir)   # IEM drct = direction moving FROM
            mv_to = (heading + 180) % 360
            off = abs(((mv_to - toward + 180) % 360) - 180)
            if off <= 30 and float(mv_kt) > 3:
                eta = round(km * 0.54 / float(mv_kt) * 60)
        out.append({"id": r.get("storm_id"), "dist_nm": round(km * 0.54, 1), "from": compass(_brg(*SPOT, la, lo)),
                    "max_dbz": r.get("max_dbz"), "top_kft": r.get("top"), "moving_from": mv_dir, "kt": mv_kt,
                    "eta_min": eta, "time": r.get("valid")})
    return {"ok": js is not None, "cells": sorted(out, key=lambda c: c["dist_nm"])[:10]}


# ---------------------------------------------------------------------------- ASCAT (EUMETSAT MetOp) via ERDDAP
ASCAT_SETS = ["erdQCwindproducts4hrAscending", "erdQCwindproducts4hrDecending", "erdQCwindproducts1day"]


def ascat(jget, now):
    best, why = None, []
    for ds in ASCAT_SETS:
        base = f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/{ds}"
        info = jget(f"https://coastwatch.pfeg.noaa.gov/erddap/info/{ds}/index.json")
        if not info:
            why.append(f"{ds}: no info"); continue
        rows = info["table"]["rows"]
        vars_ = [r[1] for r in rows if r[0] == "variable"]
        isw = lambda x: "wind" in x.lower() or x.lower() in ("uwnd", "vwnd", "u10", "v10")
        u = next((x for x in vars_ if isw(x) and re.search(r"(^u|east|x_|_u$|uwnd|u10)", x.lower()) and "stress" not in x), None)
        v = next((x for x in vars_ if isw(x) and re.search(r"(^v|north|y_|_v$|vwnd|v10)", x.lower()) and "stress" not in x), None)
        dims = [r[1] for r in rows if r[0] == "dimension"]
        lonmax = next((float(r[4]) for r in rows if r[1] == "longitude" and r[2] == "actual_range"), None) if False else None
        if not u or not v:
            why.append(f"{ds}: vars {vars_}"); continue
        # longitude convention: try -180..180 first, then 0..360
        alt = "[(10.0)]" if "altitude" in dims else ""
        for lon0, lon1 in ((-81.5, -78.5), (278.5, 281.5)):
            t0 = (now - timedelta(hours=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
            tq = f"[({t0}):1:(last)]" if "4hr" in ds else "[(last)]"
            q = f"{u}{tq}{alt}[(24.5):1:(27.0)][({lon0}):1:({lon1})],{v}{tq}{alt}[(24.5):1:(27.0)][({lon0}):1:({lon1})]"
            js = jget(f"{base}.json?{q}")
            if not js:
                why.append(f"{ds}: query failed lon {lon0}"); continue
            cols = js["table"]["columnNames"]
            pts = []
            for r in js["table"]["rows"]:
                rec = dict(zip(cols, r))
                uu, vv = rec.get(u), rec.get(v)
                if uu is None or vv is None:
                    continue
                la, lo = float(rec["latitude"]), float(rec["longitude"])
                lo = lo - 360 if lo > 180 else lo
                pts.append((la, lo, float(uu), float(vv), rec.get("time")))
            if not pts:
                why.append(f"{ds}: no cells over Miami"); break
            t = max(p[4] for p in pts if p[4])                 # newest pass that covered us
            pts = [p for p in pts if p[4] == t]
            age_h = (now - datetime.fromisoformat(t.replace("Z", "+00:00"))).total_seconds() / 3600 if t else None
            # upwind Atlantic box east of the bay + nearest cells to the race area
            east = [p for p in pts if p[1] > -80.1 and abs(p[0] - SPOT[0]) <= 0.8]
            near = sorted(pts, key=lambda p: _hav(*SPOT, p[0], p[1]))[:4]

            def summary(ps):
                if not ps:
                    return None
                uu, vv = np.mean([p[2] for p in ps]), np.mean([p[3] for p in ps])
                spd, d = math.hypot(uu, vv) * 1.943844, (math.degrees(math.atan2(-uu, -vv)) + 360) % 360
                return {"kt": round(spd, 1), "dir": round(d), "compass": compass(d), "n": len(ps)}
            res = {"ok": True, "dataset": ds, "time": t, "age_h": round(age_h, 1) if age_h is not None else None,
                   "atlantic_upwind": summary(east), "nearest": summary(near),
                   "note": "measured on the ocean surface by EUMETSAT MetOp ASCAT radar (25 km cells; no data inside the bay)"}
            if best is None or (res["age_h"] or 99) < (best["age_h"] or 99):
                best = res
            break
    return best or {"ok": False, "why": "no ASCAT pass available", "debug": why}


# ---------------------------------------------------------------------------- more stations (NDBC)
NDBC = {"FWYF1": "Fowey Rocks", "MLRF1": "Molasses Reef", "LKWF1": "Lake Worth", "PEGF1": "Port Everglades",
        "VAKF1": "Virginia Key", "LONF1": "Long Key", "41122": "Hollywood Beach buoy", "BBNF1": "Bob Allen Keys",
        "BKYF1": "Buoy Key"}


def ndbc(get, now):
    st, why = [], []
    pos = {"FWYF1": (25.591, -80.097), "MLRF1": (25.012, -80.376), "LKWF1": (26.612, -80.034), "PEGF1": (26.092, -80.109),
           "VAKF1": (25.731, -80.162), "LONF1": (24.844, -80.864), "41122": (26.001, -80.096), "BBNF1": (25.026, -80.680),
           "BKYF1": (25.000, -80.840)}
    for sid, name in NDBC.items():
        txt = get(f"https://www.ndbc.noaa.gov/data/realtime2/{sid}.txt")
        if not txt:
            why.append(f"{sid}: no file"); continue
        lines = [l.split() for l in txt.splitlines() if l and not l.startswith("#")]
        for f in lines[:3]:
            try:
                t = datetime(int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), tzinfo=timezone.utc)
                if f[5] == "MM" or f[6] == "MM":
                    continue
                d, s = float(f[5]), float(f[6]) * 1.943844
                g = float(f[7]) * 1.943844 if f[7] != "MM" else None
                atmp = float(f[13]) * 9 / 5 + 32 if len(f) > 13 and f[13] != "MM" else None
                wtmp = float(f[14]) * 9 / 5 + 32 if len(f) > 14 and f[14] != "MM" else None
                la, lo = pos.get(sid, pos.get(sid.upper()))
                st.append({"id": sid, "name": name, "lat": la, "lon": lo, "t": t.isoformat(), "age_min": round((now - t).total_seconds() / 60),
                           "kt": round(s, 1), "dir": round(d), "gust": round(g, 1) if g else None, "air_F": atmp, "water_F": wtmp})
                break
            except (ValueError, IndexError):
                continue
    return {"ok": bool(st), "stations": st, "missing": why}


# ---------------------------------------------------------------------------- QC'd rain (MRMS: clutter removed)
def mrms_rain(get, now):
    """Surface rain rate from NOAA MRMS (quality-controlled: ground clutter such as downtown towers removed).
    heavy = 0.3 in/h (7.6 mm/h) or more."""
    import eccodes, gzip, tempfile, os as _os
    prod = "PrecipRate_00.00"
    keys = []
    for back in (0, 1):
        d = now - timedelta(days=back)
        xml = get("https://noaa-mrms-pds.s3.amazonaws.com/", {"list-type": "2", "prefix": f"CONUS/{prod}/{d:%Y%m%d}/"})
        keys += re.findall(r"<Key>([^<]+)</Key>", xml or "")
    keys = sorted(k for k in keys if k.endswith(".grib2.gz"))
    if not keys:
        return {"ok": False, "why": "no recent MRMS rain-rate file"}
    key = keys[-1]
    m = re.search(r"_(\d{8})-(\d{6})", key)
    kt_ = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    raw = get(f"https://noaa-mrms-pds.s3.amazonaws.com/{key}", binary=True, timeout=60)
    if not raw:
        return {"ok": False, "why": "MRMS download failed"}
    with tempfile.NamedTemporaryFile(suffix=".grb2", delete=False) as tf:
        tf.write(gzip.decompress(raw)); path = tf.name
    try:
        with open(path, "rb") as fh:
            gid = eccodes.codes_grib_new_from_file(fh)
            ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
            la1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
            lo1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
            di = eccodes.codes_get(gid, "iDirectionIncrementInDegrees")
            dj = eccodes.codes_get(gid, "jDirectionIncrementInDegrees")
            jpos = eccodes.codes_get(gid, "jScansPositively")
            vals = eccodes.codes_get_values(gid).reshape(nj, ni)
            eccodes.codes_release(gid)
    finally:
        _os.unlink(path)
    lo1 = lo1 - 360 if lo1 > 180 else lo1
    lat = la1 + (np.arange(nj) * dj if jpos else -np.arange(nj) * dj)
    lon = lo1 + np.arange(ni) * di
    yi = np.where(np.abs(lat - SPOT[0]) <= 1.4)[0]
    xi = np.where(np.abs(lon - SPOT[1]) <= 1.5)[0]
    sub = vals[np.ix_(yi, xi)]
    sub = np.where(sub < 0, np.nan, sub)                     # -3 = no coverage
    LA, LO = np.meshgrid(lat[yi], lon[xi], indexing="ij")
    dy = (LA - SPOT[0]) * 111.32
    dx = (LO - SPOT[1]) * 111.32 * math.cos(math.radians(SPOT[0]))
    dist = np.hypot(dx, dy)
    brg = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    rain = np.isfinite(sub) & (sub >= 0.5)
    heavy = np.isfinite(sub) & (sub >= 7.6)
    near = dist <= 75
    out = {"ok": True, "source": "NOAA MRMS rain rate (clutter-filtered)", "time": kt_.isoformat(),
           "age_min": round((now - kt_).total_seconds() / 60),
           "overhead_in_h": round(float(np.nanmax(np.where(dist <= 3, sub, np.nan))) / 25.4, 2) if (dist <= 3).any() and np.isfinite(sub[dist <= 3]).any() else 0.0,
           "rain_within_40nm": bool((rain & near).any()),
           "max_in_h_40nm": round(float(np.nanmax(np.where(near, sub, np.nan))) / 25.4, 2) if np.isfinite(np.where(near, sub, np.nan)).any() else 0.0}
    # heavy cells: need a real area (>= 4 km^2 of heavy rain), not a single pixel
    hv = heavy & (dist <= 75)
    if hv.sum() >= 4:
        i = np.argmin(np.where(hv, dist, 1e9))
        out["nearest_heavy_nm"] = round(float(dist.flat[i]) * 0.54, 1)
        out["nearest_heavy_from"] = compass(float(brg.flat[i]))
        out["heavy_area_km2"] = int(hv.sum())
    else:
        out["nearest_heavy_nm"] = None
    side = {}
    for q, b0 in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
        msk = (np.abs(((brg - b0 + 180) % 360) - 180) <= 45) & near & np.isfinite(sub)
        if msk.any():
            side[q] = {"max_in_h": round(float(np.nanmax(sub[msk])) / 25.4, 2), "rain_area_km2": int((rain & msk).sum())}
    out["by_side"] = side
    return out
