import os
import re
import sys
import shutil
import subprocess

BASE_URL = "https://www2.mmm.ucar.edu/wrf/src/wps_files"
DATASETS = [
    ("topo_gmted2010_30s", "topo_gmted2010_30s.tar.bz2"),
    ("modis_landuse_20class_30s_with_lakes", "modis_landuse_20class_30s_with_lakes.tar.bz2"),
    ("soiltype_top_30s", "soiltype_top_30s.tar.bz2"),
    ("soiltype_bot_30s", "soiltype_bot_30s.tar.bz2"),
]

# Caixa generosa a cobrir Santa Catarina e toda a região Sul
LAT_MIN, LAT_MAX = -36.0, -19.0
LON_MIN, LON_MAX = -61.0, -40.0
MARGIN_PTS = 240  # ~2 graus extra em cada lado
TILE_RE = re.compile(r"^(\d+)-(\d+)\.(\d+)-(\d+)$")


def parse_index(path):
    meta = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta


def calc_range(v_min, v_max, k_idx, k_val, step, bound_min, bound_max, is_lon=False):
    p1 = k_idx + (v_min - k_val) / step
    p2 = k_idx + (v_max - k_val) / step
    lo, hi = min(p1, p2), max(p1, p2)
    if hi >= bound_min and lo <= bound_max:
        return lo - MARGIN_PTS, hi + MARGIN_PTS

    if is_lon:
        for shift in (360.0, -360.0):
            p1 = k_idx + ((v_min + shift) - k_val) / step
            p2 = k_idx + ((v_max + shift) - k_val) / step
            lo, hi = min(p1, p2), max(p1, p2)
            if hi >= bound_min and lo <= bound_max:
                return lo - MARGIN_PTS, hi + MARGIN_PTS
    else:
        p1 = k_idx + (k_val - v_max) / abs(step)
        p2 = k_idx + (k_val - v_min) / abs(step)
        lo, hi = min(p1, p2), max(p1, p2)
        if hi >= bound_min and lo <= bound_max:
            return lo - MARGIN_PTS, hi + MARGIN_PTS

    return lo - MARGIN_PTS, hi + MARGIN_PTS


def main():
    geog_dir = sys.argv[1]
    os.makedirs(geog_dir, exist_ok=True)
    stage_dir = "/tmp/geog_30s_stage"
    tar_path = "/tmp/geog_30s.tar.bz2"

    for ds_name, archive in DATASETS:
        dst_dir = os.path.join(geog_dir, ds_name)
        if os.path.isfile(os.path.join(dst_dir, "index")):
            print(f"[30s] {ds_name} já existe em cache, a saltar.", flush=True)
            continue

        url = f"{BASE_URL}/{archive}"
        print(f"[30s] A descarregar {url} ...", flush=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
        os.makedirs(stage_dir, exist_ok=True)

        subprocess.run(["curl", "-fSL", "--retry", "3", url, "-o", tar_path], check=True)
        subprocess.run(["tar", "-xjf", tar_path, "-C", stage_dir], check=True)
        os.remove(tar_path)

        src_dir = None
        for root, _, files in os.walk(stage_dir):
            if "index" in files:
                src_dir = root
                break
        if not src_dir:
            raise RuntimeError(f"Ficheiro index não encontrado em {archive}")

        tiles = []
        for fname in os.listdir(src_dir):
            m = TILE_RE.match(fname)
            if m:
                tiles.append((fname, *map(int, m.groups())))
        if not tiles:
            sample = sorted(os.listdir(src_dir))[:10]
            raise RuntimeError(f"Nenhum tile compatível em {src_dir}. Exemplos: {sample}")

        all_x_min = min(t[1] for t in tiles)
        all_x_max = max(t[2] for t in tiles)
        all_y_min = min(t[3] for t in tiles)
        all_y_max = max(t[4] for t in tiles)

        meta = parse_index(os.path.join(src_dir, "index"))
        dx = float(meta["dx"])
        dy = float(meta["dy"])
        kx = float(meta.get("known_x", 1.0))
        ky = float(meta.get("known_y", 1.0))
        klat = float(meta["known_lat"])
        klon = float(meta["known_lon"])

        x_min, x_max = calc_range(LON_MIN, LON_MAX, kx, klon, dx, all_x_min, all_x_max, is_lon=True)
        y_min, y_max = calc_range(LAT_MIN, LAT_MAX, ky, klat, dy, all_y_min, all_y_max, is_lon=False)
        print(
            f"[30s] {ds_name}: known=({kx},{ky} -> {klat},{klon}) d=({dx},{dy}) "
            f"| alvo X=[{x_min:.0f},{x_max:.0f}] Y=[{y_min:.0f},{y_max:.0f}]",
            flush=True,
        )

        shutil.rmtree(dst_dir, ignore_errors=True)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(os.path.join(src_dir, "index"), os.path.join(dst_dir, "index"))

        kept = 0
        kept_bytes = 0
        for fname, tx0, tx1, ty0, ty1 in tiles:
            if tx1 >= x_min and tx0 <= x_max and ty1 >= y_min and ty0 <= y_max:
                src_f = os.path.join(src_dir, fname)
                kept_bytes += os.path.getsize(src_f)
                shutil.move(src_f, os.path.join(dst_dir, fname))
                kept += 1

        shutil.rmtree(stage_dir, ignore_errors=True)
        if kept < 4:
            raise RuntimeError(f"Recorte de {ds_name} manteve apenas {kept} tiles (esperado >= 4).")
        print(f"[30s] {ds_name} pronto: {kept} tiles ({kept_bytes / 1e6:.1f} MB).", flush=True)


if __name__ == "__main__":
    main()
