"""
SkyLearn features - shared by training (history) and the live predictor (cloud job), so both compute
exactly the same inputs.

build(vk, stations, model, grid) -> DataFrame of features on the 6-minute grid
  vk       DataFrame indexed by UTC time: vk_kt, vk_dir, vk_gust, vk_air, vk_water, vk_pres
  stations {id: DataFrame(kt, dir, gust[, temp, dew])} indexed by UTC time
  model    DataFrame hourly: wind_speed/direction_{10m,850hPa,925hPa}, cloud_cover_low, cloud_cover,
           boundary_layer_height, cape, temperature_2m (deg C)
"""
import math
import numpy as np
import pandas as pd

SECT = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
VK = (25.7314, -80.1618)
POS = {"MIA": (25.795, -80.290), "TMB": (25.648, -80.433), "HST": (25.488, -80.384), "FLL": (26.072, -80.153),
       "OPF": (25.907, -80.278), "HWO": (26.001, -80.240), "FWYF1": (25.591, -80.097), "MLRF1": (25.012, -80.376)}


def angd(a, b):
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 540) % 360 - 180


def brg(a, b, c, d):
    p1, p2, dl = map(math.radians, (a, c, d - b))
    return (math.degrees(math.atan2(math.sin(dl) * math.cos(p2), math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))) + 360) % 360


def hav(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    x = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(x))


def sector(d):
    return np.array(SECT)[((np.asarray(d, dtype=float) % 360 + 22.5) // 45).astype(int) % 8]


def align(df, grid, tol):
    df = df.sort_index()
    df = df[~df.index.duplicated()]
    return df.reindex(grid, method="nearest", tolerance=pd.Timedelta(tol))


def model_on_grid(m, grid):
    if m is None or m.empty:
        return pd.DataFrame(index=grid)
    m = m.sort_index()
    m = m[~m.index.duplicated()]
    num = m.select_dtypes("number").copy()
    for lvl in ("850hPa", "925hPa", "10m"):
        if f"wind_speed_{lvl}" in num:
            s, d = num[f"wind_speed_{lvl}"], num[f"wind_direction_{lvl}"]
            num[f"u_{lvl}"] = -s * np.sin(np.radians(d))
            num[f"v_{lvl}"] = -s * np.cos(np.radians(d))
    mi = num.reindex(num.index.union(grid)).interpolate(limit=12, limit_area="inside").reindex(grid)
    for lvl in ("850hPa", "925hPa", "10m"):
        if f"u_{lvl}" in mi:
            mi[f"kt_{lvl}"] = np.hypot(mi[f"u_{lvl}"], mi[f"v_{lvl}"])
            mi[f"dir_{lvl}"] = (np.degrees(np.arctan2(-mi[f"u_{lvl}"], -mi[f"v_{lvl}"])) + 360) % 360
    return mi


def build(vk, stations, model, grid):
    df = align(vk, grid, "3min")
    sts = {k: align(v, grid, "10min") for k, v in stations.items()}
    mi = model_on_grid(model, grid)
    kt, dr = df["vk_kt"], df["vk_dir"]
    u, v = -kt * np.sin(np.radians(dr)), -kt * np.cos(np.radians(dr))
    F = pd.DataFrame(index=grid)
    F["kt"] = kt
    F["gust_excess"] = df["vk_gust"] - kt
    F["kt_trend30"] = kt - kt.shift(5)
    F["dir_trend30"] = angd(dr, dr.shift(5))
    F["dir_trend12"] = angd(dr, dr.shift(2))
    F["kt_std60"] = kt.rolling(10, min_periods=6).std()
    uu, vv = u.rolling(10, min_periods=6).mean(), v.rolling(10, min_periods=6).mean()
    mean_dir60 = (np.degrees(np.arctan2(-uu, -vv)) + 360) % 360
    F["dir_vs_mean60"] = angd(dr, mean_dir60)
    F["dir_std60"] = pd.Series(np.abs(angd(dr, mean_dir60)), index=grid).rolling(10, min_periods=6).mean()
    upd_kt = np.zeros(len(grid)); upd_dir = np.zeros(len(grid)); upw = np.zeros(len(grid))
    for st, g in sts.items():
        if st not in POS or "kt" not in g:
            continue
        b = brg(*VK, *POS[st]); km = hav(*VK, *POS[st])
        rel = np.radians(angd(b, dr.values))
        w = np.clip(np.cos(rel), 0, None) ** 2 / (1 + km / 15)
        w = np.where(np.cos(rel) > 0.5, w, 0)
        ok = g["kt"].notna().values & np.isfinite(w) & kt.notna().values
        dk = np.where(ok, g["kt"].values - kt.values, 0)
        dd = np.where(ok & g["dir"].notna().values, angd(g["dir"].values, dr.values), 0)
        upd_kt += np.where(ok, w * dk, 0); upd_dir += np.where(ok, w * dd, 0); upw += np.where(ok, w, 0)
    F["up_dkt"] = np.where(upw > 0, upd_kt / np.maximum(upw, 1e-9), 0)
    F["up_ddir"] = np.where(upw > 0, upd_dir / np.maximum(upw, 1e-9), 0)
    F["up_weight"] = upw
    if "MIA" in sts:
        F["mia_dkt"] = sts["MIA"]["kt"] - kt
        F["dewpoint"] = sts["MIA"].get("dew")
    for lvl in ("850hPa", "925hPa"):
        if f"dir_{lvl}" in mi:
            F[f"steer_ddir_{lvl}"] = angd(mi[f"dir_{lvl}"].values, dr.values)
            F[f"steer_dkt_{lvl}"] = mi[f"kt_{lvl}"] - kt
    for c, name in (("cloud_cover_low", "cloud_low"), ("cloud_cover", "cloud_total"), ("boundary_layer_height", "mix_depth"), ("cape", "cape")):
        if c in mi:
            F[name] = mi[c]
    if "dir_850hPa" in mi and "cloud_cover_low" in mi:
        w = np.clip(0.3 + 0.6 * mi["cloud_cover_low"] / 100, 0, 0.75)
        a1, a2 = np.radians(dr.values), np.radians(mi["dir_850hPa"].values)
        bx, by = (1 - w) * np.sin(a1) + w * np.sin(a2), (1 - w) * np.cos(a1) + w * np.cos(a2)
        F["rule_ddir"] = np.where(mi["cloud_cover_low"] >= 25, angd((np.degrees(np.arctan2(bx, by)) + 360) % 360, dr.values), 0)
    F["air_minus_water"] = df.get("vk_air") - df.get("vk_water")
    F["pres_tend3h"] = df.get("vk_pres") - df.get("vk_pres").shift(30)
    if "temperature_2m" in mi:
        F["land_minus_water"] = mi["temperature_2m"] * 9 / 5 + 32 - df.get("vk_water")
    loc = grid.tz_convert("America/New_York")
    F["hour_sin"], F["hour_cos"] = np.sin(2 * np.pi * loc.hour / 24), np.cos(2 * np.pi * loc.hour / 24)
    F["doy_sin"], F["doy_cos"] = np.sin(2 * np.pi * loc.dayofyear / 365.25), np.cos(2 * np.pi * loc.dayofyear / 365.25)
    return F


def predict(model_json, frow, cur_dir, min_skill=0.03):
    """Apply the learned per-direction formula to one feature row (pandas Series) -> predictions + skill.
    A target whose tested skill is below min_skill is reported as 'no reliable call'."""
    feats = model_json["features"]
    kt = frow.get("kt")
    if kt is None or not np.isfinite(kt) or kt < 3 or cur_dir is None or not np.isfinite(cur_dir):
        return {"ok": False, "why": "wind under 3 kt or no direction"}
    sec = str(sector(cur_dir))
    ent = model_json["sectors"].get(sec)
    if not ent:
        return {"ok": False, "why": f"no trained formula for {sec}"}
    x = np.array([frow.get(f, np.nan) for f in feats], dtype=float)
    out = {"ok": True, "sector": sec}
    for tgt, t in ent["targets"].items():
        z = (x - np.array(t["mean"])) / np.array(t["std"])
        z = np.clip(np.nan_to_num(z, nan=0.0), -5, 5)
        val = float(t["intercept"] + np.dot(np.array(t["coef"]), z))
        if tgt == "puff18":
            val = 1 / (1 + math.exp(-val))
        elif tgt.startswith("ddir"):
            val = max(-60.0, min(60.0, val))
        reliable = t["skill"] >= min_skill
        out[tgt] = {"value": round(val, 3), "skill": round(t["skill"], 3), "reliable": reliable}
        if tgt == "puff18":
            out[tgt]["base_rate"] = round(t.get("base_rate", 0), 3)
        top = sorted(t["weights_pct"].items(), key=lambda kv: -kv[1])[:4]
        out[tgt]["top_inputs"] = [k for k, _ in top]
    return out
