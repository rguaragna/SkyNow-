"""Live SkyLearn prediction for Virginia Key (runs inside the SkyNow cloud job every ~10 min)."""
import io, json, os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import skyfeatures as SF

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = json.load(open(os.path.join(HERE, "skylearn_model.json")))
STN = ("MIA", "TMB", "HST", "FLL", "OPF", "HWO")


def _coops(get, prod, hours=5):
    t = get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", {
        "product": prod, "station": "8723214", "range": hours, "units": "english", "time_zone": "gmt",
        "format": "json", "application": "SkyNow"})
    try:
        d = json.loads(t or "{}").get("data", [])
    except ValueError:
        d = []
    if not d:
        return None
    df = pd.DataFrame(d)
    df["t"] = pd.to_datetime(df["t"], utc=True)
    return df.set_index("t")


def live(get, now):
    w = _coops(get, "wind")
    if w is None:
        return {"ok": False, "why": "Virginia Key wind not available"}
    vk = pd.DataFrame({"vk_kt": pd.to_numeric(w["s"], errors="coerce"), "vk_dir": pd.to_numeric(w["d"], errors="coerce"),
                       "vk_gust": pd.to_numeric(w["g"], errors="coerce")})
    for prod, col in (("air_temperature", "vk_air"), ("water_temperature", "vk_water"), ("air_pressure", "vk_pres")):
        x = _coops(get, prod)
        vk[col] = pd.to_numeric(x["v"], errors="coerce").reindex(vk.index, method="nearest", tolerance=pd.Timedelta("6min")) if x is not None else np.nan
    t0 = now - timedelta(hours=5)
    params = [("station", s) for s in STN] + [("data", "sknt"), ("data", "drct"), ("data", "gust"), ("data", "tmpf"), ("data", "dwpf"),
              ("year1", t0.year), ("month1", t0.month), ("day1", t0.day), ("hour1", t0.hour), ("minute1", t0.minute),
              ("year2", now.year), ("month2", now.month), ("day2", now.day), ("hour2", now.hour), ("minute2", now.minute),
              ("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "empty"), ("trace", "empty"),
              ("report_type", 1), ("report_type", 3), ("report_type", 4)]
    txt = get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params)
    stations = {}
    if txt and txt.startswith("station"):
        a = pd.read_csv(io.StringIO(txt))
        a["t"] = pd.to_datetime(a["valid"], utc=True)
        for st, g in a.groupby("station"):
            g = g.set_index("t")
            stations[st] = pd.DataFrame({"kt": pd.to_numeric(g["sknt"], errors="coerce"), "dir": pd.to_numeric(g["drct"], errors="coerce"),
                                         "gust": pd.to_numeric(g["gust"], errors="coerce"), "temp": pd.to_numeric(g["tmpf"], errors="coerce"),
                                         "dew": pd.to_numeric(g["dwpf"], errors="coerce")})
    mj = get("https://api.open-meteo.com/v1/forecast", {
        "latitude": SF.VK[0], "longitude": SF.VK[1], "past_days": 1, "forecast_days": 1, "timezone": "GMT", "wind_speed_unit": "kn",
        "hourly": "wind_speed_10m,wind_direction_10m,wind_speed_850hPa,wind_direction_850hPa,wind_speed_925hPa,wind_direction_925hPa,"
                  "cloud_cover_low,cloud_cover,boundary_layer_height,cape,temperature_2m"})
    model = None
    try:
        h = json.loads(mj or "{}").get("hourly")
        if h:
            model = pd.DataFrame(h)
            model["t"] = pd.to_datetime(model["time"], utc=True)
            model = model.drop(columns=["time"]).set_index("t")
    except ValueError:
        pass
    end = pd.Timestamp(vk.index.max()).floor("6min")
    grid = pd.date_range(end - pd.Timedelta(hours=4), end, freq="6min")
    # airport feeds lag the bay sensor by 10-20 min: carry their last report forward up to 30 min
    for k, g in list(stations.items()):
        g = g.sort_index(); g = g[~g.index.duplicated()]
        stations[k] = g.reindex(g.index.union(grid)).ffill(limit=6).reindex(grid)
    F = SF.build(vk, stations, model, grid)
    row = F.iloc[-1]
    cur_dir = float(vk["vk_dir"].dropna().iloc[-1]) if vk["vk_dir"].notna().any() else None
    out = SF.predict(MODEL, row, cur_dir)
    out.update({"time": end.isoformat(), "kt_now": float(row["kt"]) if np.isfinite(row["kt"]) else None, "dir_now": cur_dir,
                "inputs_present": int(row.notna().sum()), "inputs_total": len(MODEL["features"]),
                "stations": sorted(stations), "model_built": MODEL.get("built"), "tested_from": MODEL.get("test_from")})
    return out
