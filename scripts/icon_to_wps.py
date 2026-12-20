import os
import re
import sys
import math
import struct
import tempfile
import urllib.request
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.spatial import cKDTree
from eccodes import (
    codes_grib_new_from_file,
    codes_get,
    codes_get_array,
    codes_release,
)

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p/"
P_LEVELS_HPA = [1000, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30]
T_SO_MAP = [("ST000010", "0.06"), ("ST010040", "0.18"), ("ST040100", "0.54"), ("ST100200", "1.62")]
W_SO_MAP = [("SM000010", "0.03", 0.06), ("SM010040", "0.09", 0.18), ("SM040100", "0.27", 0.54), ("SM100200", "0.81", 1.62)]

LAT_MIN, LAT_MAX, DLAT = -36.0, -19.0, 0.125
LON_MIN, LON_MAX, DLON = -61.0, -40.0, 0.125


def list_dir(url):
    req = urllib.request.Request(url, headers={"User-Agent": "wrf-sc-icon/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        html = r.read().decode("utf-8", "ignore")
    return [x for x in re.findall(r'href="([^"]+)"', html) if not x.startswith(("..", "?"))]


def url_exists(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "wrf-sc-icon/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception:
        return False


def download_grib_values(url):
    req = urllib.request.Request(url, headers={"User-Agent": "wrf-sc-icon/1.0"})
    for tentativa in range(4):
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read()
            break
        except Exception as e:
            if tentativa == 3:
                raise RuntimeError(f"Falha ao descarregar {url}: {e}")
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
        tf.write(data)
        tmp_path = tf.name
    try:
        with open(tmp_path, "rb") as f:
            gid = codes_grib_new_from_file(f)
            if gid is None:
                raise RuntimeError(f"GRIB2 vazio: {url}")
            vals = np.asarray(codes_get_array(gid, "values"), dtype=np.float64)
            try:
                miss = float(codes_get(gid, "missingValue"))
                vals[vals == miss] = np.nan
            except Exception:
                pass
            meta = {}
            for k in (
                "scaledValueOfFirstFixedSurface",
                "scaleFactorOfFirstFixedSurface",
                "scaledValueOfSecondFixedSurface",
                "scaleFactorOfSecondFixedSurface",
            ):
                try:
                    meta[k] = codes_get(gid, k)
                except Exception:
                    meta[k] = None
            codes_release(gid)
            return vals, meta
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def find_latest_complete_cycle(max_fh, forced_hour="auto"):
    runs = sorted([x.rstrip("/") for x in list_dir(f"{BASE}T/lvt1/100/lv1/85000/r/") if x.endswith("/")], reverse=True)
    step_last = f"PT{max_fh:03d}H00M.grib2"
    for run in runs:
        run_dt_str = run.replace("%3A", ":")
        if forced_hour != "auto" and not run_dt_str.endswith(f"T{forced_hour}:00"):
            continue
        checks = [
            f"{BASE}CLAT/r/{run}/s/PT000H00M.grib2",
            f"{BASE}T/lvt1/100/lv1/85000/r/{run}/s/{step_last}",
            f"{BASE}T/lvt1/100/lv1/3000/r/{run}/s/{step_last}",
            f"{BASE}T_2M/r/{run}/s/{step_last}",
            f"{BASE}T_SO/lvt1/106/lv1/1.62/r/{run}/s/{step_last}",
            f"{BASE}W_SO/lvt1/106/lv1/0.81/r/{run}/s/{step_last}",
        ]
        if all(url_exists(u) for u in checks):
            dt0 = datetime.strptime(run_dt_str, "%Y-%m-%dT%H:%M")
            return run, dt0
    raise RuntimeError(f"Nenhum ciclo ICON completo encontrado para +{max_fh}h (ciclos vistos: {runs[:4]})")


def pack_record(payload: bytes) -> bytes:
    n = struct.pack(">I", len(payload))
    return n + payload + n


def write_wps_field(f, hdate, xfcst, field, units_str, desc, xlvl, slab_2d):
    ny, nx = slab_2d.shape
    f.write(pack_record(struct.pack(">i", 5)))
    rec2 = (
        f"{hdate:<24}"[:24].encode("ascii")
        + struct.pack(">f", float(xfcst))
        + f"{'ICON_GLOBAL':<32}"[:32].encode("ascii")
        + f"{field:<9}"[:9].encode("ascii")
        + f"{units_str:<25}"[:25].encode("ascii")
        + f"{desc:<46}"[:46].encode("ascii")
        + struct.pack(">fiii", float(xlvl), nx, ny, 0)
    )
    f.write(pack_record(rec2))
    rec3 = b"SWCORNER" + struct.pack(">fffff", LAT_MIN, LON_MIN, DLAT, DLON, 6371.229)
    f.write(pack_record(rec3))
    f.write(pack_record(struct.pack(">i", 1)))
    arr = np.nan_to_num(slab_2d, nan=0.0).astype(">f4")
    f.write(pack_record(arr.tobytes(order="C")))


def build_regridder(lats_sub, lons_sub, grid_pts, k=4):
    tree = cKDTree(np.column_stack([lats_sub, lons_sub]))
    dists, idxs = tree.query(grid_pts, k=k)
    weights = 1.0 / np.maximum(dists, 1e-6) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    return idxs, weights


def apply_regrid(vals_sub, idxs, weights, ny, nx):
    v = vals_sub[idxs]
    valid = np.isfinite(v)
    w = np.where(valid, weights, 0.0)
    wsum = w.sum(axis=1)
    out = np.where(wsum > 0, np.nansum(np.where(valid, v, 0.0) * w, axis=1) / np.where(wsum > 0, wsum, 1.0), np.nan)
    return out.reshape(ny, nx)


def compute_rh_from_t_td(t_k, td_k):
    tc = t_k - 273.15
    tdc = td_k - 273.15
    es = np.exp((17.625 * tc) / (243.04 + tc))
    e = np.exp((17.625 * tdc) / (243.04 + tdc))
    return np.clip(100.0 * e / np.maximum(es, 1e-6), 0.0, 100.0)


def main():
    max_fh = int(sys.argv[1])
    out_dir = sys.argv[2]
    forced_hour = sys.argv[3] if len(sys.argv) > 3 else "auto"
    os.makedirs(out_dir, exist_ok=True)

    run_enc, dt0 = find_latest_complete_cycle(max_fh, forced_hour)
    print(f"Ciclo ICON selecionado: {dt0:%Y-%m-%d %H:%M} UTC ({run_enc})", flush=True)
    with open(os.path.join(out_dir, "cycle_info.txt"), "w") as cf:
        cf.write(dt0.strftime("%Y-%m-%d_%H:%M:%S\n"))

    # Coordenadas e campos estáticos
    clat, _ = download_grib_values(f"{BASE}CLAT/r/{run_enc}/s/PT000H00M.grib2")
    clon, _ = download_grib_values(f"{BASE}CLON/r/{run_enc}/s/PT000H00M.grib2")
    hsurf_raw, _ = download_grib_values(f"{BASE}HSURF/r/{run_enc}/s/PT000H00M.grib2")
    frland_raw, _ = download_grib_values(f"{BASE}FR_LAND/r/{run_enc}/s/PT000H00M.grib2")

    mask = (
        (clat >= LAT_MIN - 1.5) & (clat <= LAT_MAX + 1.5)
        & (clon >= LON_MIN - 1.5) & (clon <= LON_MAX + 1.5)
    )
    lats_sub = clat[mask]
    lons_sub = clon[mask]
    hsurf_sub = hsurf_raw[mask]
    frland_sub = frland_raw[mask]

    lats_g = np.arange(LAT_MIN, LAT_MAX + DLAT * 0.5, DLAT)
    lons_g = np.arange(LON_MIN, LON_MAX + DLON * 0.5, DLON)
    ny, nx = len(lats_g), len(lons_g)
    lon2d, lat2d = np.meshgrid(lons_g, lats_g)
    grid_pts = np.column_stack([lat2d.ravel(), lon2d.ravel()])

    idxs_all, w_all = build_regridder(lats_sub, lons_sub, grid_pts, k=4)
    land_idx = np.where(frland_sub >= 0.5)[0]
    idxs_land, w_land = build_regridder(lats_sub[land_idx], lons_sub[land_idx], grid_pts, k=4)

    soilhgt_2d = apply_regrid(hsurf_sub, idxs_all, w_all, ny, nx)
    landsea_2d = (apply_regrid(frland_sub, idxs_all, w_all, ny, nx) >= 0.5).astype(np.float64)

    steps = list(range(0, max_fh + 1, 3))
    for fh in steps:
        dt_val = dt0 + timedelta(hours=fh)
        hdate = dt_val.strftime("%Y-%m-%d_%H:%M:%S")
        step_str = f"PT{fh:03d}H00M.grib2"
        out_file = os.path.join(out_dir, f"FILE:{dt_val:%Y-%m-%d_%H}")
        print(f"A processar +{fh:02d}h ({hdate})...", flush=True)

        tasks = {}
        for p in P_LEVELS_HPA:
            ppa = p * 100
            for var in ("T", "U", "V", "RELHUM", "FI"):
                tasks[(var, p)] = f"{BASE}{var}/lvt1/100/lv1/{ppa}/r/{run_enc}/s/{step_str}"
        for var in ("PMSL", "PS", "T_2M", "TD_2M", "RELHUM_2M", "U_10M", "V_10M", "T_G", "W_SNOW"):
            tasks[(var, 0)] = f"{BASE}{var}/r/{run_enc}/s/{step_str}"
        for _, depth in T_SO_MAP:
            tasks[("T_SO", depth)] = f"{BASE}T_SO/lvt1/106/lv1/{depth}/r/{run_enc}/s/{step_str}"
        for _, depth, _ in W_SO_MAP:
            tasks[("W_SO", depth)] = f"{BASE}W_SO/lvt1/106/lv1/{depth}/r/{run_enc}/s/{step_str}"

        results = {}
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(download_grib_values, url): key for key, url in tasks.items()}
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    vals, meta = fut.result()
                    results[key] = (vals[mask], meta)
                except Exception as e:
                    if key[0] in ("W_SNOW", "RELHUM_2M", "TD_2M"):
                        results[key] = None
                    else:
                        raise RuntimeError(f"Erro em {key} (+{fh}h): {e}")

        with open(out_file, "wb") as f:
            # Níveis de pressão
            for p in P_LEVELS_HPA:
                xlvl = p * 100.0
                tt = apply_regrid(results[("T", p)][0], idxs_all, w_all, ny, nx)
                uu = apply_regrid(results[("U", p)][0], idxs_all, w_all, ny, nx)
                vv = apply_regrid(results[("V", p)][0], idxs_all, w_all, ny, nx)
                rh = np.clip(apply_regrid(results[("RELHUM", p)][0], idxs_all, w_all, ny, nx), 0.0, 100.0)
                fi = apply_regrid(results[("FI", p)][0], idxs_all, w_all, ny, nx)
                ght = fi / 9.80665 if (p <= 700 and np.nanmedian(fi) > 15000.0) or (p > 700 and np.nanmedian(np.abs(fi)) > 4000.0) else fi / 9.80665
                write_wps_field(f, hdate, fh, "TT", "K", "Temperature", xlvl, tt)
                write_wps_field(f, hdate, fh, "UU", "m s-1", "U wind", xlvl, uu)
                write_wps_field(f, hdate, fh, "VV", "m s-1", "V wind", xlvl, vv)
                write_wps_field(f, hdate, fh, "RH", "%", "Relative Humidity", xlvl, rh)
                write_wps_field(f, hdate, fh, "GHT", "m", "Geopotential Height", xlvl, ght)

            # Superfície e Nível do Mar
            pmsl = apply_regrid(results[("PMSL", 0)][0], idxs_all, w_all, ny, nx)
            psfc = apply_regrid(results[("PS", 0)][0], idxs_all, w_all, ny, nx)
            t2m = apply_regrid(results[("T_2M", 0)][0], idxs_all, w_all, ny, nx)
            u10 = apply_regrid(results[("U_10M", 0)][0], idxs_all, w_all, ny, nx)
            v10 = apply_regrid(results[("V_10M", 0)][0], idxs_all, w_all, ny, nx)
            tg = apply_regrid(results[("T_G", 0)][0], idxs_all, w_all, ny, nx)
            if results.get(("RELHUM_2M", 0)) is not None:
                rh2 = np.clip(apply_regrid(results[("RELHUM_2M", 0)][0], idxs_all, w_all, ny, nx), 0.0, 100.0)
            else:
                td2 = apply_regrid(results[("TD_2M", 0)][0], idxs_all, w_all, ny, nx)
                rh2 = compute_rh_from_t_td(t2m, td2)
            snow = apply_regrid(results[("W_SNOW", 0)][0], idxs_all, w_all, ny, nx) if results.get(("W_SNOW", 0)) is not None else np.zeros((ny, nx))

            write_wps_field(f, hdate, fh, "PMSL", "Pa", "Sea-level Pressure", 201300.0, pmsl)
            write_wps_field(f, hdate, fh, "PSFC", "Pa", "Surface Pressure", 200100.0, psfc)
            write_wps_field(f, hdate, fh, "TT", "K", "Temperature at 2 m", 200100.0, t2m)
            write_wps_field(f, hdate, fh, "RH", "%", "Relative Humidity at 2 m", 200100.0, rh2)
            write_wps_field(f, hdate, fh, "UU", "m s-1", "U at 10 m", 200100.0, u10)
            write_wps_field(f, hdate, fh, "VV", "m s-1", "V at 10 m", 200100.0, v10)
            write_wps_field(f, hdate, fh, "SKINTEMP", "K", "Skin Temperature", 200100.0, tg)
            write_wps_field(f, hdate, fh, "SST", "K", "Sea Surface Temperature", 200100.0, tg)
            write_wps_field(f, hdate, fh, "LANDSEA", "proprtn", "Land/Sea flag", 200100.0, landsea_2d)
            write_wps_field(f, hdate, fh, "SOILHGT", "m", "Terrain Height", 200100.0, soilhgt_2d)
            write_wps_field(f, hdate, fh, "SNOW", "kg m-2", "Water Equivalent Snow Depth", 200100.0, snow)

            # Solo (4 camadas Noah, interpolado apenas a partir de pontos de terra)
            for wps_name, depth in T_SO_MAP:
                arr_sub = results[("T_SO", depth)][0][land_idx]
                st_2d = np.clip(apply_regrid(arr_sub, idxs_land, w_land, ny, nx), 250.0, 340.0)
                write_wps_field(f, hdate, fh, wps_name, "K", f"Soil Temp {wps_name}", 200100.0, st_2d)

            for wps_name, depth, dz_default in W_SO_MAP:
                raw_sub, meta = results[("W_SO", depth)]
                dz = dz_default
                try:
                    v1, f1 = meta["scaledValueOfFirstFixedSurface"], meta["scaleFactorOfFirstFixedSurface"]
                    v2, f2 = meta["scaledValueOfSecondFixedSurface"], meta["scaleFactorOfSecondFixedSurface"]
                    if None not in (v1, f1, v2, f2):
                        calc_dz = abs(v2 * (10.0 ** (-f2)) - v1 * (10.0 ** (-f1)))
                        if 0.005 <= calc_dz <= 5.0:
                            dz = calc_dz
                except Exception:
                    pass
                arr_sub = raw_sub[land_idx] / (dz * 1000.0)
                sm_2d = np.clip(apply_regrid(arr_sub, idxs_land, w_land, ny, nx), 0.08, 0.45)
                write_wps_field(f, hdate, fh, wps_name, "m3 m-3", f"Soil Moisture {wps_name}", 200100.0, sm_2d)

    print("Ficheiros intermediários WPS gerados com sucesso!", flush=True)


if __name__ == "__main__":
    main()
