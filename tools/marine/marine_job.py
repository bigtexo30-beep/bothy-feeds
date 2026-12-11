#!/usr/bin/env python3
"""Copernicus Marine (North-West Shelf, 1.5 km, run by the Met Office) -> the Bothy Worker.

For each coast place: 7 days of hourly waves (height, peak period, direction, and the main swell)
and sea surface temperature, plus the last 30 days of sea temperature as daily means. The Forth buoy's
place also gets the 48 h before (hsPrev), so the Worker can draw the model alongside the buoy.
Run by .github/workflows/ukv.yml (job "marine") in the public repository bothy-feeds (copied there by tools/feeds/publish.sh).

Needs: COPERNICUSMARINE_SERVICE_USERNAME / _PASSWORD (GitHub secrets: the toolbox reads them itself),
       BOTHY_URL and INGEST_TOKEN. With DRY_RUN=1 it prints the document instead of sending it.
       Without the Copernicus login it reads the same public files directly (used for testing).

pip install copernicusmarine xarray zarr fsspec aiohttp numpy
"""
import json, math, os, sys, time, urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import xarray as xr
import copernicusmarine as cm

WAVES = "cmems_mod_nws_wav_anfc_1.5km_PT1H-i"
SST = "cmems_mod_nws_phy-sst_anfc_1.5km-2D_PT1H-i"
WAVE_VARS = ["VHM0", "VTPK", "VMDR", "VHM0_SW1", "VTM01_SW1", "VMDR_SW1"]
# Licence (Copernicus Marine Service licence, cl. 2.4(a)): credit with the product DOIs. See docs/licences/copernicus-marine.md
CREDIT = ("Generated using E.U. Copernicus Marine Service Information; "
          "https://doi.org/10.48670/moi-00055 (NWSHELF_ANALYSISFORECAST_WAV_004_014), "
          "https://doi.org/10.48670/moi-00054 (NWSHELF_ANALYSISFORECAST_PHY_004_013)")

# id, name, lat, lon: the surf breaks (surf_data.h BREAKS) and the sea swimming spots (water_data.h SPOTS)
PLACES = [
    ("belhaven",   "Belhaven Bay",  56.005, -2.548),
    ("pease",      "Pease Bay",     55.930, -2.350),
    ("coldingham", "Coldingham",    55.890, -2.140),
    ("tynemouth",  "Tynemouth",     55.020, -1.420),
    ("thurso",     "Thurso East",   58.595, -3.510),
    ("milsey",     "Milsey Bay",    56.060, -2.704),
    ("gullane",    "Gullane Bents", 56.040, -2.840),
    ("portobello", "Portobello",    55.955, -3.105),
    ("forthbuoy",  "Forth Buoy",    56.188, -2.504),   # Cefas WaveNet FORTHWN: the model alongside what the buoy measured
]
PREV_FOR = {"forthbuoy"}   # places that also get the 48 h before t0 (hsPrev), to compare with the buoy
MAX_KM = 6.0          # the nearest sea point must be this close, or the place gets no marine data


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def info(dataset_id):
    """The public Zarr address and when Copernicus last updated the dataset."""
    r = cm.describe(dataset_id=dataset_id, disable_progress_bar=True)
    part = r.products[0].datasets[0].versions[-1].parts[0]
    uri = next(s.uri for s in part.services if str(getattr(s.service_name, "value", s.service_name)) == "arco-time-series")
    return uri, part.arco_updated_date


def open_ds(dataset_id, uri, variables):
    if os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
        try:
            ds = cm.open_dataset(dataset_id=dataset_id, variables=variables, service="arco-time-series")
            log(dataset_id, "opened with the Copernicus login")
            return ds
        except Exception as e:                                  # keep going on the public files
            log(dataset_id, "toolbox open failed, reading the public files:", repr(e)[:300])
    # The store leaves out tiles that are all land, and its server answers 403 (not 404) for them: read that as "no data"
    from fsspec.implementations.http import HTTPFileSystem
    if not getattr(HTTPFileSystem, "_bothy_patched", False):
        orig = HTTPFileSystem._raise_not_found_for_status
        def not_found(self, response, url):
            if response.status == 403:
                raise FileNotFoundError(url)
            return orig(self, response, url)
        HTTPFileSystem._raise_not_found_for_status = not_found
        HTTPFileSystem._bothy_patched = True
    ds = xr.open_zarr(uri, storage_options={"client_kwargs": {"trust_env": True}}, zarr_format=2,
                      drop_variables=["forecast_period"])
    return ds[variables]


def km(lat1, lon1, lat2, lon2):
    return math.hypot((lat2 - lat1) * 111.2, (lon2 - lon1) * 111.2 * math.cos(math.radians(lat1)))


def nearest_sea(da, lat, lon, when):
    """The closest grid point with data (the model's sea), within MAX_KM."""
    box = da.sel(time=when, method="nearest").sel(latitude=slice(lat - 0.07, lat + 0.07),
                                                  longitude=slice(lon - 0.12, lon + 0.12)).load()
    v, la, lo = box.values, box.latitude.values, box.longitude.values
    best = None
    for i in range(len(la)):
        for j in range(len(lo)):
            if np.isfinite(v[i, j]):
                d = km(lat, lon, float(la[i]), float(lo[j]))
                if best is None or d < best[0]:
                    best = (d, float(la[i]), float(lo[j]))
    return best if best and best[0] <= MAX_KM else None


def ints(a, scale, missing=-1):
    return [int(round(float(x) * scale)) if np.isfinite(x) else missing for x in np.asarray(a, dtype="float64")]


def main():
    now = datetime.now(timezone.utc)
    t0 = now.replace(hour=0, minute=0, second=0, microsecond=0)          # today's midnight, UTC
    t_end = t0 + timedelta(hours=167)
    s30 = t0 - timedelta(days=30)
    wuri, wupd = info(WAVES)
    suri, supd = info(SST)
    log("waves updated", wupd, "· sea temperature updated", supd)
    W = open_ds(WAVES, wuri, WAVE_VARS)
    S = open_ds(SST, suri, ["thetao"])
    hours = [t0 + timedelta(hours=h) for h in range(168)]
    places = []
    for pid, name, lat, lon in PLACES:
        t = time.time()
        p = {"id": pid, "name": name, "lat": lat, "lon": lon}
        g = nearest_sea(W["VHM0"], lat, lon, np.datetime64(t0.replace(tzinfo=None)))
        if g:
            p.update(km=round(g[0], 1), glat=round(g[1], 4), glon=round(g[2], 4))
            w = W.sel(latitude=g[1], longitude=g[2]).sel(time=slice(t0.replace(tzinfo=None), t_end.replace(tzinfo=None))).load()
            w = w.reindex(time=[np.datetime64(h.replace(tzinfo=None)) for h in hours])     # missing hours -> NaN -> -1
            p.update(hs=ints(w.VHM0, 100), tp=ints(w.VTPK, 10), dir=ints(w.VMDR, 1),
                     sw=ints(w.VHM0_SW1, 100), swp=ints(w.VTM01_SW1, 10), swd=ints(w.VMDR_SW1, 1))
            if pid in PREV_FOR:
                prev = [t0 - timedelta(hours=48 - h) for h in range(48)]
                hp = W["VHM0"].sel(latitude=g[1], longitude=g[2]).sel(time=slice(prev[0].replace(tzinfo=None), prev[-1].replace(tzinfo=None))).load()
                hp = hp.reindex(time=[np.datetime64(h.replace(tzinfo=None)) for h in prev])
                p.update(hsPrev=ints(hp, 100))
        gs = nearest_sea(S["thetao"], lat, lon, np.datetime64(t0.replace(tzinfo=None)))
        if gs:
            p.update(skm=round(gs[0], 1))
            s = S["thetao"].sel(latitude=gs[1], longitude=gs[2]).sel(time=slice(s30.replace(tzinfo=None), t_end.replace(tzinfo=None))).load()
            ahead = s.reindex(time=[np.datetime64(h.replace(tzinfo=None)) for h in hours], method="nearest", tolerance=np.timedelta64(1, "h"))
            past = s.sel(time=slice(s30.replace(tzinfo=None), (t0 - timedelta(seconds=1)).replace(tzinfo=None))).resample(time="1D").mean()
            past = past.reindex(time=[np.datetime64((s30 + timedelta(days=d)).replace(tzinfo=None)) for d in range(30)])
            p.update(sst=ints(ahead, 10), sst30=ints(past, 10))
        log(f"{name}: waves {'%.1f km' % g[0] if g else 'none'}, sea {'%.1f km' % gs[0] if gs else 'none'} ({time.time() - t:.1f} s)")
        places.append(p)
    doc = {"v": "marine", "src": "Copernicus Marine", "credit": CREDIT, "model": "North-West Shelf 1.5 km (Met Office)",
           "got": int(now.timestamp()), "t0": int(t0.timestamp()),
           "issuedWaves": wupd, "issuedSea": supd, "places": places}
    body = json.dumps(doc, separators=(",", ":"))
    log("document", len(body), "bytes,", sum(1 for p in places if "hs" in p), "places with waves")
    if os.environ.get("DRY_RUN"):
        print(body)
        return
    req = urllib.request.Request(os.environ["BOTHY_URL"].rstrip("/") + "/v1/ingest", data=body.encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Ingest-Token": os.environ["INGEST_TOKEN"],
                                          "User-Agent": "bothy-marine-job"})
    with urllib.request.urlopen(req, timeout=60) as r:
        log("Worker said", r.status, r.read()[:200].decode())


if __name__ == "__main__":
    main()
