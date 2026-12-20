import os
import sys
import json
import glob
from datetime import datetime, timedelta
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from netCDF4 import Dataset
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import metpy.calc as mpcalc
from metpy.plots import SkewT, Hodograph
from metpy.units import units

CIDADES_MAPA = {
    "Florianópolis": (-27.60, -48.55, 0.06, -0.02, "left"),
    "Joinville": (-26.30, -48.85, 0.06, 0.03, "left"),
    "Blumenau": (-26.92, -49.07, -0.06, 0.04, "right"),
    "Chapecó": (-27.10, -52.62, 0.06, 0.05, "left"),
    "S. M. do Oeste": (-26.73, -53.52, 0.05, -0.06, "left"),
    "Lages": (-27.82, -50.33, 0.06, 0.04, "left"),
    "São Joaquim": (-28.29, -49.93, -0.06, -0.05, "right"),
    "Criciúma": (-28.68, -49.37, -0.06, 0.03, "right"),
    "Imaruí": (-28.34, -48.82, 0.06, 0.05, "left"),
    "Laguna": (-28.48, -48.78, 0.06, -0.06, "left"),
}

CIDADES_SONDAGEM = [
    ("imarui", "Imaruí / Laguna", -28.34, -48.82),
    ("criciuma", "Criciúma", -28.68, -49.37),
    ("sao_joaquim", "São Joaquim", -28.29, -49.93),
    ("florianopolis", "Florianópolis", -27.60, -48.55),
    ("joinville", "Joinville", -26.30, -48.85),
    ("chapeco", "Chapecó", -27.10, -52.62),
]

RADAR_LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
RADAR_COLORS = [
    "#04e9e7", "#019ff4", "#0300f4", "#02fd02", "#01c501", "#008e00",
    "#fdf802", "#e5bc00", "#fd9500", "#fd0000", "#d40000", "#bc0000", "#f800fd"
]
RAIN_LEVELS = [0.5, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150]
RAIN_COLORS = [
    "#d0f0fd", "#8fd3fe", "#4aa8f8", "#1e6ef0", "#1fd15a", "#0fa838",
    "#f7e831", "#f5a623", "#f05a1e", "#d91e2a", "#9c1670"
]
BORDA = 6


def desenhar_base(ax, lons, lats, hgt, landmask, relevo_cor=True):
    ax.set_extent([float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#f5f3ed", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#d8e8f6", zorder=0)
    hgt_terra = np.where(landmask > 0.5, hgt, np.nan)
    if relevo_cor:
        ax.contourf(
            lons, lats, hgt_terra,
            levels=[200, 500, 800, 1100, 1400, 1800],
            colors=["#ece8dc", "#e2dac6", "#d5c8ad", "#c7b593", "#b8a17a"],
            extend="max", alpha=0.52, transform=ccrs.PlateCarree(), zorder=1
        )
    ax.contour(lons, lats, hgt_terra, levels=[600, 1100], colors="#5c5346", linewidths=0.45, alpha=0.5, transform=ccrs.PlateCarree(), zorder=3)
    ax.coastlines(resolution="10m", linewidth=0.9, color="#1f1f1f", zorder=4)
    estados = cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none")
    ax.add_feature(estados, edgecolor="#222222", linewidth=0.9, linestyle="--", zorder=4)
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="gray", alpha=0.4, linestyle=":")
    gl.top_labels = False
    gl.right_labels = False
    for nome, (clat, clon, dx, dy, ha) in CIDADES_MAPA.items():
        if lats.min() + 0.05 <= clat <= lats.max() - 0.05 and lons.min() + 0.05 <= clon <= lons.max() - 0.05:
            ax.plot(clon, clat, "ko", markersize=3.0, transform=ccrs.PlateCarree(), zorder=6)
            ax.text(
                clon + dx, clat + dy, nome, fontsize=6.8, fontweight="bold", ha=ha, va="center",
                color="#111111", transform=ccrs.PlateCarree(), zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.72, edgecolor="none")
            )


def processar_hora(args):
    idx, arq, arq_ant, out_dir, res_label, dt_ini_brt = args
    sl = slice(BORDA, -BORDA)
    with Dataset(arq) as nc:
        nc.set_auto_mask(False)
        raw = b"".join(nc.variables["Times"][0]).decode("utf-8").strip()
        dt_utc = datetime.strptime(raw, "%Y-%m-%d_%H:%M:%S")
        dt_brt = dt_utc - timedelta(hours=3)
        lats = np.asarray(nc.variables["XLAT"][0, sl, sl], dtype=float)
        lons = np.asarray(nc.variables["XLONG"][0, sl, sl], dtype=float)
        hgt = np.asarray(nc.variables["HGT"][0, sl, sl], dtype=float)
        lmask = np.asarray(nc.variables["LANDMASK"][0, sl, sl], dtype=float)
        cosa = np.asarray(nc.variables["COSALPHA"][0, sl, sl], dtype=float)
        sina = np.asarray(nc.variables["SINALPHA"][0, sl, sl], dtype=float)
        u_ms = np.asarray(nc.variables["U10"][0, sl, sl], dtype=float) * cosa - np.asarray(nc.variables["V10"][0, sl, sl], dtype=float) * sina
        v_ms = np.asarray(nc.variables["V10"][0, sl, sl], dtype=float) * cosa + np.asarray(nc.variables["U10"][0, sl, sl], dtype=float) * sina
        u_kt, v_kt = u_ms * 1.94384, v_ms * 1.94384
        rain_tot = np.asarray(nc.variables["RAINC"][0, sl, sl] + nc.variables["RAINNC"][0, sl, sl], dtype=float)
        refl = np.max(np.asarray(nc.variables["REFL_10CM"][0, :, sl, sl], dtype=float), axis=0)
        t2 = np.asarray(nc.variables["T2"][0, sl, sl], dtype=float) - 273.15
        q2 = np.maximum(np.asarray(nc.variables["Q2"][0, sl, sl], dtype=float), 1e-7)
        psfc_hpa = np.asarray(nc.variables["PSFC"][0, sl, sl], dtype=float) / 100.0
        e_hpa = np.maximum((psfc_hpa * q2) / (0.622 + q2), 1e-4)
        td2 = np.minimum((243.5 * np.log(e_hpa / 6.112)) / (17.67 - np.log(e_hpa / 6.112)), t2)
        wmax = np.max(np.asarray(nc.variables["W"][0, :, sl, sl], dtype=float), axis=0)
        wspd = np.hypot(u_ms, v_ms) * 3.6

        rain_1h = np.zeros_like(rain_tot)
        if arq_ant is not None:
            with Dataset(arq_ant) as nc_ant:
                nc_ant.set_auto_mask(False)
                rprev = np.asarray(nc_ant.variables["RAINC"][0, sl, sl] + nc_ant.variables["RAINNC"][0, sl, sl], dtype=float)
                rain_1h = np.maximum(rain_tot - rprev, 0.0)

        step_barbs = max(6, lons.shape[1] // 22)

        def salvar_mapa(var_id, func_plot, titulo, relevo_cor=True):
            fig = plt.figure(figsize=(8.6, 6.2), dpi=120)
            ax = plt.axes(projection=ccrs.PlateCarree())
            desenhar_base(ax, lons, lats, hgt, lmask, relevo_cor=relevo_cor)
            func_plot(ax)
            ax.barbs(lons[::step_barbs, ::step_barbs], lats[::step_barbs, ::step_barbs],
                     u_kt[::step_barbs, ::step_barbs], v_kt[::step_barbs, ::step_barbs],
                     length=4.5, linewidth=0.5, color="#1a1a1a", transform=ccrs.PlateCarree(), zorder=5)
            ax.set_title(titulo, fontsize=9.8, fontweight="bold")
            plt.tight_layout()
            path = os.path.join(out_dir, "maps", var_id, f"f{idx:02d}.png")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)

        def p_radar(ax):
            cmap, norm = ListedColormap(RADAR_COLORS), BoundaryNorm(RADAR_LEVELS, len(RADAR_COLORS))
            if np.nanmax(refl) >= RADAR_LEVELS[0]:
                ax.contourf(lons, lats, refl, levels=RADAR_LEVELS, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.86)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=RADAR_LEVELS, extend="max").set_label("dBZ")

        def p_rain1h(ax):
            lv = [0.2, 1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100]
            cmap, norm = ListedColormap(RAIN_COLORS), BoundaryNorm(lv, len(RAIN_COLORS))
            if np.nanmax(rain_1h) >= lv[0]:
                ax.contourf(lons, lats, rain_1h, levels=lv, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=lv, extend="max").set_label("mm/h")

        def p_rainacc(ax):
            cmap, norm = ListedColormap(RAIN_COLORS), BoundaryNorm(RAIN_LEVELS, len(RAIN_COLORS))
            if np.nanmax(rain_tot) >= RAIN_LEVELS[0]:
                ax.contourf(lons, lats, rain_tot, levels=RAIN_LEVELS, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=RAIN_LEVELS, extend="max").set_label("mm")

        def p_t2(ax):
            cf = ax.contourf(lons, lats, t2, levels=np.arange(4, 41, 1.5), cmap="turbo", extend="both", transform=ccrs.PlateCarree(), zorder=2, alpha=0.85)
            plt.colorbar(cf, ax=ax, shrink=0.82, pad=0.02).set_label("°C")

        def p_td2(ax):
            cf = ax.contourf(lons, lats, td2, levels=np.arange(4, 28, 1.0), cmap="YlGn", extend="both", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
            plt.colorbar(cf, ax=ax, shrink=0.82, pad=0.02).set_label("°C")

        def p_wind(ax):
            cf = ax.contourf(lons, lats, wspd, levels=[5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90], cmap="plasma", extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.85)
            plt.colorbar(cf, ax=ax, shrink=0.82, pad=0.02).set_label("km/h")

        def p_updraft(ax):
            lv = [0.5, 1, 2, 4, 6, 8, 12, 16, 20, 25]
            if np.nanmax(wmax) >= lv[0]:
                cf = ax.contourf(lons, lats, wmax, levels=lv, cmap="magma_r", extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
                plt.colorbar(cf, ax=ax, shrink=0.82, pad=0.02).set_label("m/s")

        tag = f"WRF-ICON {res_label} | {dt_brt:%d/%m %H:%M} BRT ({dt_utc:%H}Z)"
        salvar_mapa("radar", p_radar, f"Radar Simulado (dBZ) — {tag} | Máx: {np.nanmax(refl):.1f} dBZ")
        salvar_mapa("rain1h", p_rain1h, f"Chuva Horária (mm/h) — {tag} | Máx: {np.nanmax(rain_1h):.1f} mm/h")
        salvar_mapa("rainacc", p_rainacc, f"Chuva Acumulada (mm) — {tag} | Máx: {np.nanmax(rain_tot):.1f} mm")
        salvar_mapa("t2", p_t2, f"Temperatura 2 m (°C) — {tag} | {np.nanmin(t2):.1f}° a {np.nanmax(t2):.1f}°C", relevo_cor=False)
        salvar_mapa("td2", p_td2, f"Ponto de Orvalho 2 m (°C) — {tag} | Máx: {np.nanmax(td2):.1f}°C", relevo_cor=False)
        salvar_mapa("wind", p_wind, f"Vento 10 m (km/h) — {tag} | Máx: {np.nanmax(wspd):.1f} km/h", relevo_cor=False)
        salvar_mapa("updraft", p_updraft, f"Corrente Ascendente Máx. (m/s) — {tag} | Pico: {np.nanmax(wmax):.1f} m/s")

        # Extrair série do meteograma e sondagens (a cada 3h)
        lats_full = np.asarray(nc.variables["XLAT"][0], dtype=float)
        lons_full = np.asarray(nc.variables["XLONG"][0], dtype=float)
        meteo_hora = {}
        for cid, cname, clat, clon in CIDADES_SONDAGEM:
            iy, ix = np.unravel_index(np.argmin((lats_full - clat) ** 2 + (lons_full - clon) ** 2), lats_full.shape)
            ct2 = float(nc.variables["T2"][0, iy, ix]) - 273.15
            cq2 = max(float(nc.variables["Q2"][0, iy, ix]), 1e-7)
            cps = float(nc.variables["PSFC"][0, iy, ix]) / 100.0
            ce = max((cps * cq2) / (0.622 + cq2), 1e-4)
            ctd = min((243.5 * np.log(ce / 6.112)) / (17.67 - np.log(ce / 6.112)), ct2)
            cw = float(np.hypot(nc.variables["U10"][0, iy, ix], nc.variables["V10"][0, iy, ix])) * 3.6
            crtot = float(nc.variables["RAINC"][0, iy, ix] + nc.variables["RAINNC"][0, iy, ix])
            meteo_hora[cid] = {"t2": round(ct2, 1), "td2": round(ctd, 1), "wind": round(cw, 1), "rtot": round(crtot, 2)}

            if idx % 3 == 0:
                p_pa = np.asarray(nc.variables["P"][0, :, iy, ix] + nc.variables["PB"][0, :, iy, ix], dtype=float)
                p_hpa = p_pa / 100.0
                theta = np.asarray(nc.variables["T"][0, :, iy, ix], dtype=float) + 300.0
                t_c = theta * (p_pa / 100000.0) ** (287.05 / 1004.0) - 273.15
                qv = np.maximum(np.asarray(nc.variables["QVAPOR"][0, :, iy, ix], dtype=float), 1e-7)
                e_c = (p_hpa * qv) / (0.622 + qv)
                td_c = np.minimum(mpcalc.dewpoint(e_c * units.hPa).to("degC").magnitude, t_c)
                ph_stag = np.asarray(nc.variables["PH"][0, :, iy, ix] + nc.variables["PHB"][0, :, iy, ix], dtype=float) / 9.81
                z_msl = 0.5 * (ph_stag[:-1] + ph_stag[1:])
                h_pt = float(nc.variables["HGT"][0, iy, ix])
                z_agl = np.maximum(z_msl - h_pt, 10.0)
                u_m = 0.5 * (np.asarray(nc.variables["U"][0, :, iy, ix], dtype=float) + np.asarray(nc.variables["U"][0, :, iy, ix + 1], dtype=float))
                v_m = 0.5 * (np.asarray(nc.variables["V"][0, :, iy, ix], dtype=float) + np.asarray(nc.variables["V"][0, :, iy + 1, ix], dtype=float))
                ca = float(nc.variables["COSALPHA"][0, iy, ix])
                sa = float(nc.variables["SINALPHA"][0, iy, ix])
                uk = (u_m * ca - v_m * sa) * 1.94384
                vk = (v_m * ca + u_m * sa) * 1.94384

                p_u, T_u, Td_u = p_hpa * units.hPa, t_c * units.degC, td_c * units.degC
                z_u, u_u, v_u = z_agl * units.meter, uk * units.knots, vk * units.knots
                fig = plt.figure(figsize=(8.6, 7.6), dpi=115)
                skew = SkewT(fig, rotation=45)
                skew.plot(p_u, T_u, "r", linewidth=2.0)
                skew.plot(p_u, Td_u, "g", linewidth=2.0)
                mb = p_hpa >= 150
                skew.plot_barbs(p_u[mb][::2], u_u[mb][::2], v_u[mb][::2], length=5.2)
                skew.ax.set_ylim(1020, 100)
                skew.ax.set_xlim(-35, 40)
                skew.plot_dry_adiabats(alpha=0.22, linewidth=0.7)
                skew.plot_moist_adiabats(alpha=0.22, linewidth=0.7)
                skew.plot_mixing_lines(alpha=0.22, linewidth=0.7)

                resumo = [f"Elev: {h_pt:.0f} m"]
                try:
                    prof = mpcalc.parcel_profile(p_u, T_u[0], Td_u[0]).to("degC")
                    skew.plot(p_u, prof, "k--", linewidth=1.3)
                    skew.shade_cape(p_u, T_u, prof, alpha=0.22)
                    skew.shade_cin(p_u, T_u, prof, alpha=0.18)
                    cape, cin = mpcalc.surface_based_cape_cin(p_u, T_u, Td_u)
                    lcl_p, _ = mpcalc.lcl(p_u[0], T_u[0], Td_u[0])
                    lcl_m = float(np.interp(-lcl_p.magnitude, -p_hpa, z_agl))
                    resumo.append(f"SBCAPE: {cape.magnitude:.0f} | CIN: {cin.magnitude:.0f} J/kg | LCL: {lcl_m:.0f} m")
                except Exception:
                    pass
                lm = None
                try:
                    su, sv = mpcalc.bulk_shear(p_u, u_u, v_u, height=z_u, depth=6 * units.km)
                    shr06 = float(np.hypot(su.magnitude, sv.magnitude))
                    _, lm, _ = mpcalc.bunkers_storm_motion(p_u, u_u, v_u, z_u)
                    _, _, srh1 = mpcalc.storm_relative_helicity(z_u, u_u, v_u, 1 * units.km, storm_u=lm[0], storm_v=lm[1])
                    _, _, srh3 = mpcalc.storm_relative_helicity(z_u, u_u, v_u, 3 * units.km, storm_u=lm[0], storm_v=lm[1])
                    resumo.append(f"Shear 0-6 km: {shr06:.0f} kt | SRH(LM) 0-1: {srh1.magnitude:.0f} / 0-3: {srh3.magnitude:.0f} m²/s²")
                except Exception:
                    pass

                ax_h = inset_axes(skew.ax, "35%", "35%", loc="upper right")
                h = Hodograph(ax_h, component_range=60)
                h.add_grid(increment=15)
                m10 = z_agl <= 10000
                h.plot_colormapped(uk[m10], vk[m10], z_agl[m10] / 1000.0, cmap="turbo", linewidth=2.0)
                if lm is not None:
                    ax_h.plot(lm[0].magnitude, lm[1].magnitude, "ko", markersize=4.5)
                    ax_h.text(lm[0].magnitude + 2, lm[1].magnitude + 2, "LM", fontsize=7, fontweight="bold")
                ax_h.set_title("Hodógrafo 0-10 km (kt)", fontsize=8)
                skew.ax.set_title(f"Sondagem WRF-ICON {res_label} — {cname} | {dt_brt:%d/%m %H:%M} BRT ({dt_utc:%H}Z)\n" + " • ".join(resumo), fontsize=9.2, fontweight="bold", loc="left")
                skew.ax.set_xlabel("Temperatura (°C)")
                skew.ax.set_ylabel("Pressão (hPa)")
                spath = os.path.join(out_dir, "soundings", cid, f"f{idx:02d}.png")
                os.makedirs(os.path.dirname(spath), exist_ok=True)
                fig.savefig(spath, bbox_inches="tight")
                plt.close(fig)

    return idx, dt_utc.strftime("%Y-%m-%d %H:%MZ"), dt_brt.strftime("%d/%m %Hh BRT"), meteo_hora


def main():
    wrf_dir, out_dir, res_label, cycle_str = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    arqs = sorted(glob.glob(os.path.join(wrf_dir, "wrfout_d02_*")))
    if not arqs:
        raise RuntimeError("Nenhum wrfout_d02_* encontrado!")

    with Dataset(arqs[0]) as nc0:
        raw0 = b"".join(nc0.variables["Times"][0]).decode("utf-8").strip()
        dt_ini_brt = datetime.strptime(raw0, "%Y-%m-%d_%H:%M:%S") - timedelta(hours=3)

    jobs = [(i, arqs[i], arqs[i - 1] if i > 0 else None, out_dir, res_label, dt_ini_brt) for i in range(len(arqs))]
    resultados = []
    for feat in (
        cfeature.LAND.with_scale("10m"),
        cfeature.OCEAN.with_scale("10m"),
        cfeature.COASTLINE.with_scale("10m"),
        cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none"),
    ):
        list(feat.geometries())
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(processar_hora, jobs):
            resultados.append(res)
    resultados.sort(key=lambda x: x[0])

    steps_meta = []
    meteograms = {cid: {"name": cname, "times": [], "t2": [], "td2": [], "wind": [], "rain1h": []} for cid, cname, _, _ in CIDADES_SONDAGEM}
    prev_rtot = {cid: None for cid, _, _, _ in CIDADES_SONDAGEM}

    for idx, utc_s, brt_s, mdata in resultados:
        steps_meta.append({"idx": idx, "code": f"f{idx:02d}", "utc": utc_s, "brt": brt_s, "has_sounding": (idx % 3 == 0)})
        for cid, _, _, _ in CIDADES_SONDAGEM:
            d = mdata[cid]
            r1h = max(d["rtot"] - prev_rtot[cid], 0.0) if prev_rtot[cid] is not None else 0.0
            prev_rtot[cid] = d["rtot"]
            meteograms[cid]["times"].append(brt_s.replace(" BRT", ""))
            meteograms[cid]["t2"].append(d["t2"])
            meteograms[cid]["td2"].append(d["td2"])
            meteograms[cid]["wind"].append(d["wind"])
            meteograms[cid]["rain1h"].append(round(r1h, 2))

    meta = {
        "model": f"WRF-ICON ({res_label})",
        "cycle_utc": cycle_str.replace("_", " ") + " UTC",
        "updated_brt": (datetime.utcnow() - timedelta(hours=3)).strftime("%d/%m/%Y %H:%M BRT"),
        "steps": steps_meta,
        "cities": [{"id": cid, "name": cname} for cid, cname, _, _ in CIDADES_SONDAGEM],
        "variables": [
            {"id": "radar", "name": "Radar Simulado (dBZ)"},
            {"id": "rain1h", "name": "Chuva Horária (mm/h)"},
            {"id": "rainacc", "name": "Chuva Acumulada (mm)"},
            {"id": "t2", "name": "Temperatura 2 m (°C)"},
            {"id": "td2", "name": "Ponto de Orvalho 2 m (°C)"},
            {"id": "wind", "name": "Vento 10 m (km/h)"},
            {"id": "updraft", "name": "Corrente Ascendente Máx. (m/s)"},
        ],
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "meteograms.json"), "w", encoding="utf-8") as f:
        json.dump(meteograms, f, ensure_ascii=False)
    print(f"Pós-processamento concluído: {len(steps_meta)} horários publicados.")


if __name__ == "__main__":
    main()
