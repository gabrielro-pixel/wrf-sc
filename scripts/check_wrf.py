import glob
import os
import re
from netCDF4 import Dataset

valid = []
for p in sorted(glob.glob("/tmp/wrf_work/wrf/wrfout_d02_*")):
    try:
        with Dataset(p) as nc:
            _ = nc.variables["Times"][0]
            _ = nc.variables["REFL_10CM"][0, 0, 0, 0]
        valid.append(p)
    except Exception as e:
        print(f"A remover wrfout incompleto/corrompido: {p} ({e})")
        try:
            os.remove(p)
        except Exception:
            pass

print(f"wrfout_d02 válidos prontos para pós-processamento: {len(valid)}")

pat = re.compile(r"Timing for main:.*elapsed seconds")
sec_pat = re.compile(r"([0-9.]+)\s+elapsed seconds")
total_s = 0.0
n_steps = 0
for rsl in ("/tmp/wrf_work/wrf/rsl.out.0000", "/tmp/wrf_work/wrf/rsl.error.0000"):
    if not os.path.exists(rsl):
        continue
    with open(rsl, errors="ignore") as f:
        for line in f:
            if pat.search(line):
                m = sec_pat.search(line)
                if m:
                    total_s += float(m.group(1))
                    n_steps += 1
    if n_steps > 0:
        break

sim_h = max(len(valid) - 1, 1)
if total_s > 0:
    min_per_h = (total_s / 60.0) / sim_h
    print(f"[Benchmark WRF] {n_steps} passos | Total main: {total_s / 60.0:.1f} min em {sim_h}h simuladas")
    print(f"[Benchmark WRF] Ritmo real: {min_per_h:.2f} min/h simulada | Proj 24h: {min_per_h * 24 / 60:.2f}h | Proj 36h: {min_per_h * 36 / 60:.2f}h")

gh_out = os.environ.get("GITHUB_OUTPUT")
if gh_out:
    with open(gh_out, "a", encoding="utf-8") as out:
        out.write(f"has_wrfout={'true' if len(valid) > 0 else 'false'}\n")
