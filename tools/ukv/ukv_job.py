"""
Met Office forecasts for Bothy Board's places -> our Worker (format v2: 7 days, several heights).

Sources (Met Office, free on AWS Open Data, CC BY-SA 4.0):
  - UKV 2 km (uk-deterministic-2km): the 03Z and 15Z runs go out 5 days (hourly to 54 h, then
    3-hourly). Newer runs (2 days) are laid over the first 24 h when they're newer.
  - Global 10 km (global-deterministic-10km): the 00Z and 12Z runs go out 7 days. Used after the UKV ends,
    blended over 6 hours so there's no jump.

For each place we read several heights (e.g. Ben Lawers: glen 300 m, mid 750 m, summit 1,214 m). The model's
ground is smoothed (Ben Lawers' 2 km square is 856 m), so each height uses the nearby square whose ground suits it:
the glen from a glen square, the summit in free air above the highest square. At each height we read wind, the
Met Office gust (the model's own gust/wind ratio at that square), direction, temperature, cloud amount AT that
height, visibility, rain, snowfall and lying snow. For the place: freezing level, wet-bulb freezing level, cloud
base, cloud layers and pressure. Everything is filled in hourly.

Each model file is stored in 128 x 128 tiles, so we read only the tiles around our places.

Run:  BOTHY_URL=https://bothy-worker....workers.dev INGEST_TOKEN=... python3 tools/ukv/ukv_job.py
      (without BOTHY_URL it just writes ukv.json here)
"""
import concurrent.futures as cf, datetime as dt, io, json, math, multiprocessing as mp, os, re, time, urllib.parse, urllib.request
import numpy as np, h5py, fsspec, pyproj

BUCKET = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com"
UKV, GLB = "uk-deterministic-2km/", "global-deterministic-10km/"
HOURS = 168                     # 7 days, hourly
SHORT_H = 24                    # how much of a newer short UKV run to lay over the long one
BLEND_H = 6                     # hours to blend over where one source hands over to the next
MPH = 2.236936
FREE_GUST = 1.4                 # gust/mean wind in free air over an exposed summit (est.)
UA = "SignalGlowBothyBoard-UKV/2.0 (+https://signalglow.co.uk)"
BATCH = 40                      # places per request to the Worker when sending every listed hill (worker MO_BATCH_PLACES 60)

# Keep the names and positions in step with LIVE_PLACES in firmware/src/wx_source.cpp. Heights in metres above sea.
PLACES = [
    ("Ben Lawers",    56.545, -4.221, 1214, [300, 750, 1214]),   # Hills: Glen, Mid, Summit
    ("Glas Maol",     56.873, -3.369, 1068, [650, 860, 1068]),   # Snow: Base, Mid, Top (Glenshee)
    ("Glentress",     55.669, -3.156,  400, [250, 400, 600]),    # Wheels: valley, trails, tops
    ("North Berwick", 56.060, -2.704,    5, [5]),
    ("Belhaven",      56.005, -2.548,    5, [5]),
    ("Haddington",    55.956, -2.781,   50, [50]),
    ("Glencoe Mountain", 56.630, -4.830, 1108, [650, 900, 1108]),   # Snow: plateau, mid, Meall a' Bhuiridh top lift
    ("Cairn Gorm",    57.117, -3.640, 1097, [600, 850, 1097]),   # Snow: CairnGorm base, mid, top
    ("The Lecht",     57.200, -3.240,  830, [640, 740, 830]),    # Snow: base car park to the top tows
    ("Nevis Range",   56.845, -4.980, 1190, [650, 900, 1190]),   # Snow: gondola top, mid, top lift (heights to check)
    ("7stanes Ae",    55.190, -3.580,  250, [150, 250, 400]),    # Wheels: the other trail centres
    ("7stanes Newcastleton", 55.180, -2.800, 250, [150, 250, 400]),
    ("Kielder",       55.230, -2.580,  250, [200, 300, 450]),
    ("Galloway Forest", 55.060, -4.450, 150, [150]),           # Night Sky: Dark Sky Places
    ("Isle of Coll",  56.630, -6.550,   20, [20]),
]

fs = fsspec.filesystem("http", block_size=256 * 1024)
NAN = float("nan")

# ---- Listing the bucket ------------------------------------------------------------------------------------------
def get(url):
    for attempt in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120).read()
        except Exception as e: time.sleep(3 * (attempt + 1)); err = e
    raise err

def list_keys(prefix, delimiter=False):
    out, tok = [], None
    while True:
        q = f"{BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}" + ("&delimiter=/" if delimiter else "")
        if tok: q += "&continuation-token=" + urllib.parse.quote(tok, safe="")
        xml = get(q).decode()
        out += re.findall(r"<Prefix>([^<]+)</Prefix>" if delimiter else r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m: return out
        tok = m.group(1)

def runs(model):
    """Run names like 20261201T0300Z from the last two days, newest first."""
    now = dt.datetime.now(dt.timezone.utc); out = set()
    for d in (now, now - dt.timedelta(days=1)):
        for p in list_keys(f"{model}{d:%Y%m%d}", delimiter=True):
            m = re.search(r"(\d{8}T\d{4}Z)/$", p)
            if m: out.add(m.group(1))
    return sorted(out, reverse=True)

def run_files(model, run):
    """{step hours: {field name}} for whole-hour steps of one run."""
    out = {}
    for k in list_keys(f"{model}{run}/"):
        m = re.search(r"-PT(\d{4})H(\d{2})M-(.+)\.nc$", k)
        if m and m.group(2) == "00": out.setdefault(int(m.group(1)), set()).add(m.group(3))
    return out

def url(model, run, step, field):
    r = dt.datetime.strptime(run, "%Y%m%dT%H%MZ")
    return f"{BUCKET}/{model}{run}/{(r + dt.timedelta(hours=step)):%Y%m%dT%H%MZ}-PT{step:04d}H00M-{field}.nc"

def t_of(run): return int(dt.datetime.strptime(run, "%Y%m%dT%H%MZ").replace(tzinfo=dt.timezone.utc).timestamp())

# ---- Reading values ----------------------------------------------------------------------------------------------
def clean(x):
    x = float(x)
    return NAN if (math.isnan(x) or abs(x) > 1e20) else x

def main_var(h):
    return [k for k in h if getattr(h[k], "ndim", 0) >= 2 and not k.endswith("bnds") and k != "flag"][0]

def read_job(args):
    """Runs in its own process (the HDF5 library lets one thread use it at a time). Reads only the tiles we need.
    pts: [(i, j)], levels: None, or [(first, last+1)] per point. Returns values (and the units)."""
    u, pts, levels = args
    for attempt in range(4):
        try:
            with fs.open(u, "rb", cache_type="readahead") as fh, h5py.File(fh, "r") as h:
                v = h[main_var(h)]; units = v.attrs.get("units", b""); units = units.decode() if isinstance(units, bytes) else str(units)
                if levels is None: return [clean(v[i, j]) for (i, j) in pts], units
                return [[clean(x) for x in v[a:b, i, j]] for (i, j), (a, b) in zip(pts, levels)], units
        except Exception as e:
            time.sleep(3 * (attempt + 1)); err = e
    raise err

def read_many(jobs, procs=16):
    with cf.ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as ex:   # fresh processes: the web library can't be forked
        return list(ex.map(read_job, jobs, chunksize=1))

def to_mm(v, units):
    return v * 1000 if units.strip() == "m" else v          # "kg m-2" is already mm

# ---- Choosing the squares --------------------------------------------------------------------------------------------
def pick_cell(orog, ic, jc, level, km_per_cell, reach=3):
    """The nearby square whose ground best suits this height: close to it (or just under it), and not far away."""
    best, bc = None, 1e18
    for i in range(ic - reach, ic + reach + 1):
        for j in range(jc - reach, jc + reach + 1):
            g = float(orog[i, j]); d = math.hypot(i - ic, j - jc) * km_per_cell
            cost = abs(level - g) + 40 * d
            if cost < bc: bc, best = cost, (i, j, g)
    return best

# ---- One run of a model, at its own steps --------------------------------------------------------------------------
def read_ukv(run, max_step):
    files = run_files(UKV, run)
    steps = sorted(s for s in files if s <= max_step and "wind_speed_on_height_levels" in files[s])
    print(f"UKV {run}: {len(steps)} steps to +{steps[-1]} h", flush=True)
    with fs.open(url(UKV, run, steps[0], "height_of_orography"), "rb") as fh, h5py.File(fh, "r") as h:
        X = h["projection_x_coordinate"][:]; Y = h["projection_y_coordinate"][:]
        gm = h["lambert_azimuthal_equal_area"].attrs
        crs = pyproj.CRS.from_cf({k: (v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") else v)) for k, v in gm.items()})
        orog = np.array(h["surface_altitude"][:], dtype=float)
    with fs.open(url(UKV, run, steps[0], "wind_speed_on_height_levels"), "rb") as fh, h5py.File(fh, "r") as h:
        H = np.array(h["height"][:], dtype=float)
    tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    cells = []                                                # per place: [(i, j, ground, agl, (a, b))] per height
    for name, lat, lon, alt, lv in PLACES:
        x, y = tr.transform(lon, lat); ic = int(np.abs(Y - y).argmin()); jc = int(np.abs(X - x).argmin())
        row = []
        for L in lv:
            i, j, g = pick_cell(orog, ic, jc, L, 2.0)
            agl = max(10.0, L - g); k = int(np.searchsorted(H, agl))
            row.append((i, j, g, agl, (max(0, k - 1), min(len(H), k + 1))))
        cells.append(row)
    return generic_read(UKV, run, steps, files, cells, H, profile=None)

def read_global(run, from_step):
    files = run_files(GLB, run)
    steps = sorted(s for s in files if s >= from_step and "wind_speed_on_pressure_levels" in files[s])
    print(f"Global {run}: {len(steps)} steps +{steps[0]}..+{steps[-1]} h", flush=True)
    with fs.open(url(GLB, run, 0, "height_of_orography"), "rb") as fh, h5py.File(fh, "r") as h:
        la = h["latitude"][:]; lo = h["longitude"][:]; orog_v = h["surface_altitude"]
        cells = []
        for name, lat, lon, alt, lv in PLACES:
            i = int(np.abs(la - lat).argmin()); j = int(np.abs(lo - lon).argmin()); g = float(orog_v[i, j])
            cells.append([(i, j, g, max(5.0, L - g), None) for L in lv])
    with fs.open(url(GLB, run, steps[0], "cloud_amount_on_height_levels"), "rb") as fh, h5py.File(fh, "r") as h:
        H = np.array(h["height"][:], dtype=float)
    return generic_read(GLB, run, steps, files, cells, H, profile=(0, 11))     # 1000 to 600 hPa

def generic_read(model, run, steps, files, cells, H, profile):
    """Every field we need at every step: {step: {key: per place [per height] or per place}}."""
    t1 = time.time()
    lv_pts = [(i, j) for row in cells for (i, j, *_ ) in row]               # every (place, height) square, in order
    top_pts = [row[-1][:2] for row in cells]                                 # the top square of each place
    jobs, keys = [], []
    def add(step, field, key, pts, levels=None):
        if field in files.get(step, ()): jobs.append((url(model, run, step, field), pts, levels)); keys.append((step, key))
    for s in steps:
        acc = [f for f in files[s] if f.startswith("precipitation_accumulation-PT")]
        sfa = [f for f in files[s] if f.startswith("snowfall_accumulation-PT")]
        for field, key in (("wind_gust_at_10m", "g10"), ("wind_speed_at_10m", "w10"), ("wind_direction_at_10m", "d10"),
                           ("temperature_at_screen_level", "ts"), ("visibility_at_screen_level", "vis"),
                           ("snow_depth_water_equivalent", "sd")):
            add(s, field, key, lv_pts)
        if acc: add(s, acc[0], "pr", lv_pts)
        if sfa: add(s, sfa[0], "sf", lv_pts)
        for field, key in (("height_AGL_at_freezing_level", "frz"), ("height_AGL_at_wet_bulb_freezing_level", "wbf"),
                           ("height_AGL_at_cloud_base_where_cloud_cover_2p5_oktas", "cb"), ("cloud_amount_of_total_cloud", "ct"),
                           ("cloud_amount_of_low_cloud", "cl"), ("cloud_amount_of_medium_cloud", "cm"),
                           ("cloud_amount_of_high_cloud", "ch"), ("pressure_at_mean_sea_level", "p"),
                           # for drying (Wheels): sunshine and humidity near the ground
                           ("radiation_flux_in_shortwave_total_downward_at_surface", "sw"), ("relative_humidity_at_screen_level", "rh")):
            add(s, field, key, top_pts)
        if profile is None:                                                  # UKV: the two height levels either side
            lvl = [r[4] for row in cells for r in row]
            for field, key in (("wind_speed_on_height_levels", "ws"), ("wind_direction_on_height_levels", "wd"),
                               ("temperature_on_height_levels", "T"), ("cloud_amount_on_height_levels", "cld")):
                add(s, field, key, lv_pts, lvl)
        else:                                                                # global: the lowest pressure levels, and cloud to 3 km
            for field, key in (("wind_speed_on_pressure_levels", "ws"), ("wind_direction_on_pressure_levels", "wd"),
                               ("temperature_on_pressure_levels", "T"), ("geopotential_height_on_pressure_levels", "z")):
                add(s, field, key, top_pts, [profile] * len(top_pts))
            add(s, "cloud_amount_on_height_levels", "cld", top_pts, [(0, 25)] * len(top_pts))
    got = read_many(jobs)
    print(f"{model[:-1]}: {len(jobs)} reads in {time.time() - t1:.0f} s", flush=True)
    raw = {s: {} for s in steps}
    for (s, key), (vals, units) in zip(keys, got):
        if key in ("pr", "sf"):                                              # an accumulation over the step's period: mm an hour
            per = int(re.search(r"PT(\d+)H", [f for f in files[s] if f.startswith("precipitation_accumulation-PT" if key == "pr" else "snowfall_accumulation-PT")][0]).group(1))
            vals = [to_mm(v, units) / per for v in vals]
        if key == "sd": vals = [to_mm(v, units) for v in vals]
        raw[s][key] = vals
    return {"run": run, "t0": t_of(run), "steps": steps, "cells": cells, "H": H, "raw": raw, "profile": profile is not None}

# ---- Turning a run's raw values into numbers at each place and height ---------------------------------------------------
def rv(raw, key, k):
    """A value read at this step, or NaN when the step has no such field (e.g. no rain total at the first step)."""
    v = raw.get(key)
    return v[k] if v is not None else NAN

def place_values(R, s):
    """At one step: per place, {per-height lists} and {place values}, in our units."""
    raw, cells, H = R["raw"][s], R["cells"], R["H"]
    out, n = [], 0
    for p, row in enumerate(cells):
        lv = PLACES[p][4]; per = {k: [] for k in ("T", "ws", "wg", "wd", "cld", "vis", "pr", "sf", "sd")}
        top_g = row[-1][2]
        for h, (i, j, g, agl, lvl) in enumerate(row):
            L = lv[h]; k = n + h
            g10, w10 = rv(raw, "g10", k), rv(raw, "w10", k)
            ratio = min(2.2, max(1.2, g10 / w10)) if (w10 == w10 and g10 == g10 and w10 > 1.5) else 1.5
            if not R["profile"]:                                             # UKV: interpolate between the two height levels
                hs = H[lvl[0]:lvl[1]]
                lin = lambda key: float(np.interp(agl, hs, raw[key][k])) if len(raw[key][k]) > 1 else raw[key][k][0]
                ws = lin("ws"); T = lin("T") - 273.15 + 6.5 * max(0, g + 10 - L) / 1000
                d = raw["wd"][k]; wd = d[0] if len(d) == 1 else (d[0] + ((d[1] - d[0] + 540) % 360 - 180) * (agl - hs[0]) / max(1, hs[1] - hs[0])) % 360
                cld = lin("cld")
            else:                                                            # global: from the pressure-level profile
                z, Tz, Wz, Dz = (np.array(raw[key][p]) for key in ("z", "T", "ws", "wd"))
                ok = z > g + 10
                if L >= g + 10 and ok.sum() >= 2 and L <= z[ok].max():
                    zz = z[ok]; ws = float(np.interp(L, zz, Wz[ok])); T = float(np.interp(L, zz, Tz[ok])) - 273.15
                    kk = int(np.clip(np.searchsorted(zz, L), 1, len(zz) - 1)); dd = Dz[ok]; f = (L - zz[kk - 1]) / max(1, zz[kk] - zz[kk - 1])
                    wd = (dd[kk - 1] + ((dd[kk] - dd[kk - 1] + 540) % 360 - 180) * f) % 360
                else:
                    ws = w10; wd = raw["d10"][k]; T = raw["ts"][k] - 273.15 - 6.5 * (L - g) / 1000
                cl = np.array(raw["cld"][p]); hs = H[:len(cl)]
                cld = float(np.interp(max(5.0, L - g), hs, cl))
            # Gusts: near the ground, the model's own gust/wind ratio at that square; in free air above a summit that
            # ratio (from 10 m over rough ground) is far too big, so use a typical exposed-summit factor (est.).
            # 12 Dec 2026: changing gradually from 30 m to 150 m above the model's ground (was a jump at 30 m: Fuar
            # Bheinn's 500 m, 42 m above its 458 m square, took the summit factor). Checked against summit gusts by
            # tools/validate/validate.py (Met Office land observations).
            near = ws * ratio
            free = max(ws * FREE_GUST, g10 if g10 == g10 else 0)
            w_free = min(1.0, max(0.0, (L - g - 30) / 120))
            gust = near + (free - near) * w_free
            per["T"].append(T); per["ws"].append(ws * MPH); per["wg"].append(gust * MPH); per["wd"].append(wd)
            per["cld"].append(100 * cld); per["vis"].append(raw["vis"][k]); per["pr"].append(rv(raw, "pr", k))
            per["sd"].append(raw["sd"][k]); per["sf"].append(rv(raw, "sf", k))
        n += len(row)
        one = {k: raw[k][p] if k in raw else NAN for k in ("ct", "cl", "cm", "ch", "p", "sw", "rh")}
        if not R["profile"]:
            one["frz"] = (raw["frz"][p] if raw["frz"][p] == raw["frz"][p] else 0) + top_g
            one["wbf"] = (raw["wbf"][p] if raw["wbf"][p] == raw["wbf"][p] else 0) + top_g
            cb = raw["cb"][p]; one["cb"] = cb + top_g if (cb == cb and cb < 6000) else NAN
        else:
            z, Tz = np.array(raw["z"][p]), np.array(raw["T"][p]) - 273.15
            ts = raw["ts"][n - 1] - 273.15                                   # screen temperature at the top square
            zs, tsx = np.concatenate([[top_g], z[z > top_g + 10]]), np.concatenate([[ts], Tz[z > top_g + 10]])
            frz = top_g
            for a in range(len(zs) - 1):
                if tsx[a] > 0 >= tsx[a + 1]: frz = zs[a] + (zs[a + 1] - zs[a]) * tsx[a] / (tsx[a] - tsx[a + 1]); break
            else:
                if tsx[-1] > 0: frz = zs[-1]
            one["frz"] = frz; one["wbf"] = NAN
            cl = np.array(raw["cld"][p]); hs = H[:len(cl)]; idx = np.where(cl >= 0.31)[0]
            one["cb"] = float(hs[idx[0]]) + top_g if len(idx) else NAN
        for k in ("ct", "cl", "cm", "ch"): one[k] = 100 * one[k]
        one["p"] = one["p"] / 100
        if one["rh"] == one["rh"] and one["rh"] <= 1.5: one["rh"] *= 100              # some files give 0..1
        out.append((per, one))
    return out

def hourly(R):
    """{unix hour: per place (per-height dict, place dict)}, filled in between the model's steps."""
    steps = R["steps"]; at = {s: place_values(R, s) for s in steps}; out = {}
    circ = {"wd"}
    for a, b in zip(steps, steps[1:] + [None]):
        for h in range(a, (b if b is not None else a + 1)):
            f = 0 if b is None else (h - a) / (b - a)
            row = []
            for (pa, oa), (pb, ob) in zip(at[a], at[b if b is not None else a]):
                per = {}
                for k in pa:
                    if k in circ: per[k] = [(x + ((y - x + 540) % 360 - 180) * f) % 360 for x, y in zip(pa[k], pb[k])]
                    elif k in ("pr", "sf"): per[k] = list(pb[k]) if b is not None else list(pa[k])   # the rate over the coming period
                    else: per[k] = [x + (y - x) * f if (x == x and y == y) else (x if f < 0.5 else y) for x, y in zip(pa[k], pb[k])]
                one = {k: (oa[k] + (ob[k] - oa[k]) * f) if (oa[k] == oa[k] and ob[k] == ob[k]) else (oa[k] if f < 0.5 else ob[k]) for k in oa}
                row.append((per, one))
            out[R["t0"] + h * 3600] = row
    return out

def mix(ra, rb, w):
    """Weight w of row ra plus (1 - w) of row rb, place by place. Gaps take the other side; "no cloud base" and
    visibility switch half-way rather than blend."""
    out = []
    for (pa, oa), (pb, ob) in zip(ra, rb):
        def m(x, y, k):
            if x != x: return y if (k != "cb" or w < 0.5) else x
            if y != y: return x if (k != "cb" or w >= 0.5) else y
            if k == "wd": return (y + ((x - y + 540) % 360 - 180) * w) % 360
            if k in ("vis", "cb"): return x if w >= 0.5 else y
            return y + (x - y) * w
        out.append(({k: [m(x, y, k) for x, y in zip(pa[k], pb[k])] for k in pa}, {k: m(oa[k], ob[k], k) for k in oa}))
    return out

# ---- Main ------------------------------------------------------------------------------------------------------------
def newest(model, hours_ok, need_step, field):
    """The newest run from the given hours whose file at need_step is there (so the run is complete)."""
    for r in runs(model):
        if int(r[9:11]) in hours_ok:
            try:
                if fs.exists(url(model, r, need_step, field)): return r
            except Exception: pass
    return None

def add_wanted():
    """v1.55: the hills (and other places) boards have chosen, from the Worker's list (GET /v1/mo/wanted). Each gets its
    own forecast at the board's own heights; a place within 3 km of one of ours (and a similar height) is ours already."""
    u, tok = os.environ.get("BOTHY_URL"), os.environ.get("INGEST_TOKEN")
    if not u or not tok: return
    try:
        req = urllib.request.Request(u.rstrip("/") + "/v1/mo/wanted", headers={"X-Ingest-Token": tok, "User-Agent": UA})
        wanted = json.loads(urllib.request.urlopen(req, timeout=60).read().decode()).get("places", [])
    except Exception as e:
        print("wanted list not read:", e, flush=True); return              # our own places still go out
    fixed = list(PLACES); added = 0
    for w in wanted[:30]:
        try:
            lat, lon, alt, lv = float(w["lat"]), float(w["lon"]), int(w["alt"]), [int(x) for x in w["lv"]]
        except Exception: continue
        if not (1 <= len(lv) <= 3 and all(0 <= x <= 1400 for x in lv) and lv == sorted(set(lv))): continue
        if any(km(lat, lon, f[1], f[2]) < 3 and abs(f[3] - alt) < 300 for f in fixed): continue
        PLACES.append((f"Wanted {lat:.3f},{lon:.3f}", lat, lon, alt, lv)); added += 1
    print(f"wanted: {len(wanted)} asked for, {added} added", flush=True)

def add_hills():
    """Every hill on the board's list (HILLS_FILE, made by tools/feeds/make_hills_json.py from firmware/src/hills_list.h),
    at the same three heights the board asks for (firmware/src/hills.cpp hillsApplyChoice), so choosing a hill on the
    board finds its Met Office forecast ready. Named by the hill; one within 3 km of one of ours is ours already."""
    f = os.environ.get("HILLS_FILE")
    if not f or not os.path.exists(f): return
    fixed = list(PLACES); added = 0
    for name, lat, lon, m in json.load(open(f)):
        glen = max(100, min(300, m // 3 // 50 * 50))
        lv = [glen, (glen + m) // 2 // 50 * 50, m]
        if any(km(lat, lon, p[1], p[2]) < 3 and abs(p[3] - m) < 300 for p in fixed): continue
        PLACES.append((name, lat, lon, m, lv)); added += 1
    print(f"hills: {added} added", flush=True)

# Weather stations to check our forecasts against (tools/validate/validate.py, NOAA GHCNh hourly observations):
# a forecast at each station's own height, as the board would show it. Added last, so they never stand in for a hill.
OBS_STATIONS = [("Obs Aonach Mor", 56.8167, -4.9667, 1130), ("Obs Cairnwell", 56.8833, -3.4167, 933),
                ("Obs Great Dun Fell", 54.6833, -2.45, 847)]
def add_obs():
    for name, lat, lon, alt in OBS_STATIONS: PLACES.append((name, lat, lon, alt, [alt]))

def km(a, b, c, d):
    r = math.pi / 180; x = (c - a) * r; y = (d - b) * r
    h = math.sin(x / 2) ** 2 + math.cos(a * r) * math.cos(c * r) * math.sin(y / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))

def main():
    t_start = time.time()
    add_hills()
    add_wanted()
    add_obs()
    long_run = newest(UKV, (3, 15), 120, "wind_speed_on_height_levels")
    if not long_run: raise SystemExit("no complete 5-day UKV run found")
    glb_run = newest(GLB, (0, 12), 168, "wind_speed_on_pressure_levels")
    short_run = newest(UKV, range(24), SHORT_H, "wind_speed_on_height_levels")
    print("runs: UKV long", long_run, "· UKV newest", short_run, "· global", glb_run, flush=True)

    L = read_ukv(long_run, 120); Lh = hourly(L)
    t0 = L["t0"]; ukv_end = max(Lh)
    table = {t: (Lh[t], "u") for t in Lh}
    if glb_run:                                                              # after the UKV: global, faded in over BLEND_H hours
        G = read_global(glb_run, max(0, (ukv_end - t_of(glb_run)) // 3600 - BLEND_H - 3)); Gh = hourly(G)
        for t in Gh:
            if t > ukv_end and t < t0 + HOURS * 3600: table[t] = (Gh[t], "g")
            elif t in table and t > ukv_end - BLEND_H * 3600:
                w = (ukv_end - t) / 3600 / BLEND_H; table[t] = (mix(table[t][0], Gh[t], w), "u" if w >= 0.5 else "g")
    if short_run and short_run > long_run:                                   # a newer UKV run over the first hours
        S = read_ukv(short_run, SHORT_H); Sh = hourly(S); s_end = max(Sh)
        for t in Sh:
            if t in table: table[t] = (mix(Sh[t], table[t][0], min(1.0, (s_end - t) / 3600 / BLEND_H)), "u")
    hours = sorted(t for t in table if t >= t0)[:HOURS]
    places = make_places(table, hours, L["cells"])
    try:                                                     # optional: a failure here never stops the forecast
        ch = rain_chance(hours)
        for key in ch:
            for q, v in zip(places, ch[key]): q[key] = v
    except Exception as e:
        print("rain chance skipped:", e, flush=True)
    doc = {"v": 2, "src": "Met Office", "credit": CREDIT,
           # "run" names the newest run behind the first day (boards show it in footers); "runs" lists all three
           "run": t_of(short_run) if (short_run and short_run > long_run) else t_of(long_run), "runs": {"ukv": t_of(long_run), "ukvNew": t_of(short_run) if short_run else None,
                                            "global": t_of(glb_run) if glb_run else None},
           "made": int(time.time()), "places": places}
    post(doc, t_start)

# ---- Chance of rain (v1.68): the Met Office Blended Probabilistic Forecast -------------------------------------------
# Gridded probabilities (AWS met-office-uk-gridded-probabilities, CC BY-SA 4.0, the same 2 km grid as the UKV). Each
# file is one hour of one field for the whole UK, the chance of passing each of a list of thresholds; a new folder
# comes every 15 minutes with only some hours in it, so for each hour we take the newest file from the last few hours'
# folders. We read the chance of at least 0.2 mm of rain or snow (water) in the hour, in the 2 km square at each place.
# It is a ground-level number for the square: fair for "will it rain on the hill", which is all we use it for (not
# wind: docs/probabilities.md). Hourly files run out about 5 days ahead, so later hours stay unknown (-1).
PROB_BUCKET = "https://met-office-uk-gridded-probabilities.s3.eu-west-2.amazonaws.com"
# (document key, file name ending, threshold in metres of water in the hour)
PROB_FIELDS = [("pp", "precipitation_accumulation-PT01H.nc", 0.0002),   # rain or snow, 0.2 mm
               ("ps", "snowfall_accumulation-PT01H.nc", 0.00025)]       # v1.71: snow falling, 0.25 mm of water (~3 mm of snow)
PROB_FIELD = PROB_FIELDS[0][1]
PROB_AHEAD_H = 121

def prob_files(now, back_h=8, fields=None):
    """{(valid time (unix), field): key}: the newest blend for each hour ahead, from the folders of the last back_h hours."""
    fields = fields or [PROB_FIELD]
    best = {}
    for h in range(back_h, -1, -1):
        t = now - dt.timedelta(hours=h)
        prefix = f"uk-gridded-probabilities/{t:%Y/%m/%d}/T{t:%H}"
        out, tok = [], None
        while True:
            q = f"{PROB_BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
            if tok: q += "&continuation-token=" + urllib.parse.quote(tok, safe="")
            xml = get(q).decode()
            out += re.findall(r"<Key>([^<]+)</Key>", xml)
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
            if not m: break
            tok = m.group(1)
        for k in out:
            m = re.search(r"/(\d{8}T\d{4}Z)-B(\d{8}T\d{4}Z)-(.+)$", k)
            if not m or m.group(3) not in fields: continue
            valid = t_of(m.group(1)); blend = m.group(2)
            if valid <= now.timestamp() or valid > now.timestamp() + PROB_AHEAD_H * 3600: continue
            kk = (valid, m.group(3))
            if kk not in best or blend > best[kk][0]: best[kk] = (blend, k)
    return {v: b[1] for v, b in best.items()}

def rain_chance(hours):
    """{"pp": per place [...], "ps": per place [...]}: the chance (%) of rain or snow, and of snow, in the hour starting
    at each of `hours`, or -1 where unknown. The file for valid time T holds the hour ending at T, so the hour starting
    at t is the file at t + 1 h."""
    res = {key: [[-1] * len(hours) for _ in PLACES] for key, _, _ in PROB_FIELDS}
    files = prob_files(dt.datetime.now(dt.timezone.utc), fields=[f for _, f, _ in PROB_FIELDS])
    want = [(key, thr, i, files[(t + 3600, f)]) for key, f, thr in PROB_FIELDS for i, t in enumerate(hours) if (t + 3600, f) in files]
    if not want: print("rain chance: no files found", flush=True); return res
    cells, blends = None, set()
    t1 = time.time()
    with cf.ThreadPoolExecutor(8) as ex:                       # downloads in parallel; reading each file is quick
        for (field, threshold, i, key), body in zip(want, ex.map(lambda w: get(f"{PROB_BUCKET}/{w[3]}"), want)):
            with h5py.File(io.BytesIO(body), "r") as h:
                if cells is None:
                    gm = h["lambert_azimuthal_equal_area"].attrs
                    crs = pyproj.CRS.from_cf({k: (v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") else v)) for k, v in gm.items()})
                    tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
                    X, Y = h["projection_x_coordinate"][:], h["projection_y_coordinate"][:]
                    cells = []
                    for name, lat, lon, alt, lv in PLACES:
                        x, y = tr.transform(lon, lat); cells.append((int(np.abs(Y - y).argmin()), int(np.abs(X - x).argmin())))
                var = next(k for k in h if k.startswith("probability_of_"))
                thr = h["threshold"][:]; ti = int(np.abs(thr - threshold).argmin())
                plane = h[var][ti]                                     # one threshold, the whole UK
                for p, (a, b) in enumerate(cells):
                    v = float(plane[a, b])
                    if v == v and 0 <= v <= 1: res[field][p][i] = int(round(v * 100))
                blends.add(re.search(r"-B(\d{8}T\d{4}Z)-", key).group(1))
    print(f"rain and snow chance: {len(want)} files from {len(blends)} blends (newest {max(blends)}), {time.time() - t1:.0f} s", flush=True)
    return res

CREDIT = ("Contains Met Office data © British Crown copyright 2023-2025, the Met Office, licensed under CC BY-SA 4.0 "
          "(https://creativecommons.org/licenses/by-sa/4.0/). Modified by SignalGlow: values picked out for each place and height, "
          "freezing level, cloud base and gusts worked out. Provided as is, with no warranty.")   # as worker/src/index.js MO_CREDIT

def make_places(table, hours, cells):
    places = []
    for p, (name, lat, lon, alt, lv) in enumerate(PLACES):
        per = lambda k, sc=1, lo=-1e9, hi=1e9, none=-1: [[none if (v != v) else int(round(min(hi, max(lo, v * sc)))) for v in
                                                         (table[t][0][p][0][k][h] for t in hours)] for h in range(len(lv))]
        one = lambda k, sc=1, none=-1: [none if (table[t][0][p][1][k] != table[t][0][p][1][k]) else int(round(table[t][0][p][1][k] * sc)) for t in hours]
        places.append({"name": name, "lat": lat, "lon": lon, "alt": alt, "t0": hours[0], "n": len(hours), "lv": lv,
                       "gr": [round(c[2]) for c in cells[p]],
                       "T": per("T", 10), "ws": per("ws", lo=0), "wg": per("wg", lo=0), "wd": per("wd", hi=359), "cld": per("cld", lo=0, hi=100),
                       "vis": per("vis", 0.1, 0, 6000), "pr": per("pr", 10, 0), "sf": per("sf", 10, 0), "sd": per("sd", 1, 0),
                       "frz": one("frz"), "wbf": one("wbf"), "cb": one("cb"), "ct": one("ct"), "cl": one("cl"), "cm": one("cm"),
                       "ch": one("ch"), "p": one("p", 10), "sw": one("sw"), "rh": one("rh"), "src": "".join(table[t][1] for t in hours)})
        q = places[-1]; k = min(range(len(hours)), key=lambda i: abs(hours[i] - time.time()))
        if name.startswith("Wanted"): continue           # the job's log is public: don't list the hills customers chose
        print(f"{name:14s} heights {lv} ground {q['gr']} now: T {[x[k]/10 for x in q['T']]} wind {[x[k] for x in q['ws']]} "
              f"gust {[x[k] for x in q['wg']]} cloud% {[x[k] for x in q['cld']]} frz {q['frz'][k]} cb {q['cb'][k]} src {q['src'][k]}", flush=True)
    return places

def post(doc, t_start):
    body = json.dumps(doc, separators=(",", ":"))
    print(f"bytes {len(body)}, {time.time() - t_start:.0f} s in all")
    u, tok = os.environ.get("BOTHY_URL"), os.environ.get("INGEST_TOKEN")
    if not u:
        name = "ukv_backfill.json" if doc.get("archiveOnly") else "ukv.json"
        open(name, "w").write(body); print("wrote", name); return
    def send(d):
        req = urllib.request.Request(u.rstrip("/") + "/v1/ingest", data=json.dumps(d, separators=(",", ":")).encode(), method="POST",
                                     headers={"content-type": "application/json", "X-Ingest-Token": tok or "",
                                              # Cloudflare turns away Python's default "Python-urllib" name with a 403
                                              "User-Agent": UA})
        for attempt in range(3):
            try: return urllib.request.urlopen(req, timeout=120).read().decode()
            except Exception as e:
                if attempt == 2: raise
                print("Worker didn't take it:", e, "- trying again", flush=True); time.sleep(10)
    places = doc["places"]
    if doc.get("archiveOnly") or len(places) <= BATCH:
        print("Worker:", send(doc)); return
    # Every listed hill: in batches (a Worker request may make only 1,000 storage calls); the Worker moves boards
    # over to this run when the last batch is in, so a failed batch leaves the last full run in place.
    parts = [places[i:i + BATCH] for i in range(0, len(places), BATCH)]
    for i, part in enumerate(parts):
        r = send({**doc, "places": part, "batch": {"i": i, "of": len(parts), "k0": i * BATCH}})
        if i == len(parts) - 1 or i % 5 == 0: print(f"Worker, batch {i + 1}/{len(parts)}:", r, flush=True)

def backfill(days):
    """Fill the Worker's Met Office archive for the past `days` days, once: the first 6 hours of each 00, 06, 12
    and 18 UTC UKV run (the freshest forecast for each hour), sent as one archive-only document."""
    t_start = time.time()
    add_obs()                                    # the weather stations too, so the forecast check has past days at once
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = (now - dt.timedelta(days=days)).replace(hour=0)
    table, cells, r = {}, None, start
    while r + dt.timedelta(hours=6) <= now:
        run = f"{r:%Y%m%dT%H%MZ}"
        try:
            R = read_ukv(run, 6); Rh = hourly(R); cells = cells or R["cells"]
            for t, row in Rh.items():
                if t - t_of(run) >= 3600: table[t] = (row, "u")         # steps +1 to +6 (+0 has no height levels)
        except Exception as e:
            print("skipped", run, e, flush=True)
        r += dt.timedelta(hours=6)
    end = max(t for t in table if t <= now.timestamp()); first = end
    while first - 3600 in table: first -= 3600                     # the newest unbroken stretch of hours
    hours = list(range(first, end + 1, 3600))
    print(f"backfill: {len(hours)} hours from {len(range(0, int((now - start).total_seconds()) // 21600))} runs", flush=True)
    places = make_places(table, hours, cells)
    post({"v": 2, "archiveOnly": True, "src": "Met Office", "credit": CREDIT, "run": hours[-1], "made": int(time.time()), "places": places}, t_start)

if __name__ == "__main__":
    if os.environ.get("BACKFILL_DAYS"): backfill(int(os.environ["BACKFILL_DAYS"]))
    else: main()
