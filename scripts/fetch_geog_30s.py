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
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta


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

        meta = parse_index(os.path.join(src_dir, "index"))
        dx = float(meta["dx"])
        dy = float(meta["dy"])
        kx = float(meta.get("known_x", 1.0))
        ky = float(meta.get("known_y", 1.0))
        klat = float(meta["known_lat"])
        klon = float(meta["known_lon"])

        x_min = kx + (LON_MIN - klon) / dx - MARGIN_PTS
        x_max = kx + (LON_MAX - klon) / dx + MARGIN_PTS
        if klat < 0:
            y_min = ky + (LAT_MIN - klat) / dy - MARGIN_PTS
            y_max = ky + (LAT_MAX - klat) / dy + MARGIN_PTS
        else:
            y_min = ky + (klat - LAT_MAX) / dy - MARGIN_PTS
            y_max = ky + (klat - LAT_MIN) / dy + MARGIN_PTS

        shutil.rmtree(dst_dir, ignore_errors=True)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(os.path.join(src_dir, "index"), os.path.join(dst_dir, "index"))

        kept = 0
        kept_bytes = 0
        for fname in os.listdir(src_dir):
            m = TILE_RE.match(fname)
            if not m:
                continue
            tx0, tx1, ty0, ty1 = map(int, m.groups())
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
