import os
import sys
import json
import glob
from datetime import datetime, timedelta, timezone
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch
from netCDF4 import Dataset
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import metpy.calc as mpcalc
from metpy.plots import SkewT, Hodograph
from metpy.units import units

CIDADES_MAPA = {
    "Florianópolis": (-27.60, -48.55, 0.07, -0.02, "left"),
    "Joinville": (-26.30, -48.85, 0.07, 0.03, "left"),
    "Blumenau": (-26.92, -49.07, -0.07, 0.04, "right"),
    "Chapecó": (-27.10, -52.62, 0.07, 0.05, "left"),
    "S. M. do Oeste": (-26.73, -53.52, 0.06, -0.06, "left"),
    "Lages": (-27.82, -50.33, 0.07, 0.04, "left"),
    "São Joaquim": (-28.29, -49.93, -0.07, -0.05, "right"),
    "Criciúma": (-28.68, -49.37, -0.07, 0.03, "right"),
    "Imaruí": (-28.34, -48.82, 0.07, 0.05, "left"),
    "Laguna": (-28.48, -48.78, 0.07, -0.06, "left"),
}

CIDADES_SONDAGEM = [
    ("imarui", "Imaruí / Laguna", -28.34, -48.82),
    ("criciuma", "Criciúma", -28.68, -49.37),
    ("sao_joaquim", "São Joaquim", -28.29, -49.93),
    ("lages", "Lages", -27.82, -50.33),
    ("florianopolis", "Florianópolis", -27.60, -48.55),
    ("blumenau", "Blumenau", -26.92, -49.07),
    ("joinville", "Joinville", -26.30, -48.85),
    ("mafra", "Mafra / Planalto Norte", -26.11, -49.81),
    ("joacaba", "Joaçaba / Meio-Oeste", -27.18, -51.50),
    ("xanxere", "Xanxerê", -26.88, -52.40),
    ("chapeco", "Chapecó", -27.10, -52.62),
    ("smo", "São Miguel do Oeste", -26.73, -53.52),
]

RADAR_LEVELS = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
RADAR_COLORS = [
    "#019ff4", "#0300f4", "#02fd02", "#01c501", "#008e00",
    "#fdf802", "#e5bc00", "#fd9500", "#fd0000", "#d40000", "#bc0000", "#f800fd"
]
RAIN_LEVELS = [0.5, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150]
RAIN_COLORS = [
    "#d0f0fd", "#8fd3fe", "#4aa8f8", "#1e6ef0", "#1fd15a", "#0fa838",
    "#f7e831", "#f5a623", "#f05a1e", "#d91e2a", "#9c1670"
]
CAPE_LEVELS = [500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 3500, 4000, 5000]
CAPE_COLORS = [
    "#93c5fd", "#38bdf8", "#4ade80", "#facc15", "#fb923c",
    "#f97316", "#ef4444", "#dc2626", "#a855f7", "#d946ef"
]
BORDA = 6

RD = 287.05
CP = 1004.0
LV = 2.501e6
EPS = 0.622


def interp_z_level(arr3d, z_agl, h_target):
    nz, ny, nx = z_agl.shape
    idx = np.clip(np.sum(z_agl < h_target, axis=0) - 1, 0, nz - 2)
    jg, ig = np.indices((ny, nx))
    z0 = z_agl[idx, jg, ig]
    z1 = z_agl[idx + 1, jg, ig]
    frac = np.clip((h_target - z0) / np.maximum(z1 - z0, 1.0), 0.0, 1.0)
    v0 = arr3d[idx, jg, ig]
    v1 = arr3d[idx + 1, jg, ig]
    return v0 + frac * (v1 - v0)


def integrate_parcel_2d(p_pa, t_k, qv, z_agl, dz, p0, t0, q0, z0):
    nz, ny, nx = p_pa.shape
    e0_hpa = np.maximum((p0 / 100.0) * q0 / (EPS + q0), 1e-4)
    t_lcl = 55.0 + 2840.0 / (3.5 * np.log(np.maximum(t0, 200.0)) - np.log(e0_hpa) - 4.805)
    t_lcl = np.minimum(t_lcl, t0)
    p_lcl = p0 * (t_lcl / np.maximum(t0, 200.0)) ** (CP / RD)
    z_lcl = np.maximum(z0 + (t0 - t_lcl) / 0.00976, 0.0)

    tp = t0.copy()
    p_prev = p0.copy()
    cape = np.zeros((ny, nx), dtype=np.float64)
    cin = np.zeros((ny, nx), dtype=np.float64)
    reached_lfc = np.zeros((ny, nx), dtype=bool)

    for k in range(nz):
        pk = p_pa[k]
        above = pk < p0
        if not np.any(above):
            continue

        dry = above & (pk >= p_lcl)
        tp_dry = t0 * (pk / np.maximum(p0, 100.0)) ** (RD / CP)

        moist = above & (pk < p_lcl)
        if np.any(moist):
            p_start = np.where(p_prev > p_lcl, p_lcl, p_prev)
            t_start = np.where(p_prev > p_lcl, t_lcl, tp)
            dp_half = 0.5 * (pk - p_start)
            tc = t_start
            pc = p_start
            for _ in range(2):
                es = 611.2 * np.exp(17.67 * (tc - 273.15) / np.maximum(tc - 29.65, 10.0))
                qs = EPS * es / np.maximum(pc - es, 100.0)
                dtdp = (RD * tc + LV * qs) / (np.maximum(pc, 100.0) * (CP + (LV * LV * qs * EPS) / (RD * tc * tc)))
                tc = np.maximum(tc + dtdp * dp_half, 170.0)
                pc = pc + dp_half
            tp_new = np.where(moist, tc, np.where(dry, tp_dry, tp))
        else:
            tp_new = np.where(dry, tp_dry, tp)

        es_k = 611.2 * np.exp(17.67 * (tp_new - 273.15) / np.maximum(tp_new - 29.65, 10.0))
        qs_k = EPS * es_k / np.maximum(pk - es_k, 100.0)
        qp_k = np.where(pk < p_lcl, np.minimum(q0, qs_k), q0)

        tv_env = t_k[k] * (1.0 + 0.61 * qv[k])
        tv_p = tp_new * (1.0 + 0.61 * qp_k)
        buoy = 9.80665 * ((tv_p - tv_env) / np.maximum(tv_env, 150.0)) * dz[k]
        buoy = np.where(above, buoy, 0.0)

        pos = buoy > 0.0
        cape += np.where(pos, buoy, 0.0)
        reached_lfc |= (cape > 15.0)
        cin += np.where((~pos) & (~reached_lfc), buoy, 0.0)

        tp = np.where(above, tp_new, tp)
        p_prev = np.where(above, pk, p_prev)

    cin = np.where(cape >= 15.0, cin, 0.0)
    return cape, cin, z_lcl


def calc_severe_2d(p_pa, t_k, qv, z_agl, dz, u_ms, v_ms, u_grid, v_grid, w_ms, dx_m, dy_m):
    nz, ny, nx = p_pa.shape

    m_ml = p_pa >= (p_pa[0:1] - 10000.0)
    dp_w = np.maximum(-np.gradient(p_pa, axis=0), 1.0)
    w_ml = np.where(m_ml, dp_w, 0.0)
    w_sum = np.maximum(np.sum(w_ml, axis=0), 1.0)
    theta_3d = t_k * (100000.0 / np.maximum(p_pa, 100.0)) ** (RD / CP)
    theta_ml = np.sum(theta_3d * w_ml, axis=0) / w_sum
    q0_ml = np.sum(qv * w_ml, axis=0) / w_sum
    t0_ml = theta_ml * (p_pa[0] / 100000.0) ** (RD / CP)
    mlcape, mlcin, mllcl = integrate_parcel_2d(p_pa, t_k, qv, z_agl, dz, p_pa[0], t0_ml, q0_ml, z_agl[0])

    theta_e = theta_3d * np.exp((LV * qv) / (CP * np.maximum(t_k, 180.0)))
    theta_e_low = np.where(p_pa >= (p_pa[0:1] - 30000.0), theta_e, -999.0)
    k_mu = np.argmax(theta_e_low, axis=0)
    jg, ig = np.indices((ny, nx))
    mucape, _, _ = integrate_parcel_2d(
        p_pa, t_k, qv, z_agl, dz,
        p_pa[k_mu, jg, ig], t_k[k_mu, jg, ig], qv[k_mu, jg, ig], z_agl[k_mu, jg, ig]
    )

    hs = [10.0, 250.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 4000.0, 5000.0, 6000.0]
    u_lv = np.stack([interp_z_level(u_ms, z_agl, h) for h in hs], axis=0)
    v_lv = np.stack([interp_z_level(v_ms, z_agl, h) for h in hs], axis=0)

    su6 = u_lv[-1] - 0.5 * (u_lv[0] + u_lv[2])
    sv6 = v_lv[-1] - 0.5 * (v_lv[0] + v_lv[2])
    shr6_ms = np.hypot(su6, sv6)
    shr6_kt = shr6_ms * 1.94384

    h_arr = np.array(hs)
    dh = np.diff(h_arr)[:, None, None]
    mean_u = np.sum(0.5 * (u_lv[:-1] + u_lv[1:]) * dh, axis=0) / (hs[-1] - hs[0])
    mean_v = np.sum(0.5 * (v_lv[:-1] + v_lv[1:]) * dh, axis=0) / (hs[-1] - hs[0])

    smag = np.maximum(shr6_ms, 0.5)
    lm_u = mean_u - 7.5 * (sv6 / smag)
    lm_v = mean_v + 7.5 * (su6 / smag)

    srh1 = np.zeros((ny, nx), dtype=np.float64)
    srh3 = np.zeros((ny, nx), dtype=np.float64)
    for idx_h in range(len(hs) - 1):
        term = (u_lv[idx_h + 1] - lm_u) * (v_lv[idx_h] - lm_v) - (u_lv[idx_h] - lm_u) * (v_lv[idx_h + 1] - lm_v)
        if hs[idx_h + 1] <= 1000.0:
            srh1 += term
        if hs[idx_h + 1] <= 3000.0:
            srh3 += term

    srh1_hs = np.maximum(-srh1, 0.0)
    srh3_hs = np.maximum(-srh3, 0.0)

    shr_scp = np.where(shr6_ms < 10.0, 0.0, np.minimum(shr6_ms / 20.0, 1.0))
    scp = (mucape / 1000.0) * (srh3_hs / 50.0) * shr_scp

    lcl_term = np.where(mllcl <= 1000.0, 1.0, np.where(mllcl >= 2000.0, 0.0, (2000.0 - mllcl) / 1000.0))
    shr_stp = np.where(shr6_ms < 12.5, 0.0, np.where(shr6_ms > 30.0, 1.5, shr6_ms / 20.0))
    cin_term = np.where(mlcin >= -50.0, 1.0, np.where(mlcin <= -200.0, 0.0, (200.0 + mlcin) / 150.0))
    stp = (mlcape / 1500.0) * lcl_term * (srh1_hs / 150.0) * shr_stp * cin_term

    dv_dx = np.gradient(v_grid, dx_m, axis=2)
    du_dy = np.gradient(u_grid, dy_m, axis=1)
    zeta = dv_dx - du_dy
    m25 = (z_agl >= 2000.0) & (z_agl <= 5000.0) & (w_ms > 0.0)
    uh_hs = np.maximum(np.sum(np.where(m25, -w_ms * zeta * dz, 0.0), axis=0), 0.0)

    return {
        "mlcape": mlcape,
        "shr6_kt": shr6_kt,
        "scp": scp,
        "stp": stp,
        "uh": uh_hs,
    }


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
            extend="max", alpha=0.45, transform=ccrs.PlateCarree(), zorder=1
        )
    ax.contour(lons, lats, hgt_terra, levels=[600, 1100], colors="#6e6456", linewidths=0.4, alpha=0.42, transform=ccrs.PlateCarree(), zorder=3)

    estados = cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none")
    fronteiras = cfeature.BORDERS.with_scale("10m")
    costa = cfeature.COASTLINE.with_scale("10m")

    ax.add_feature(costa, edgecolor="white", linewidth=2.6, zorder=5)
    ax.add_feature(estados, edgecolor="white", linewidth=2.8, zorder=5)
    ax.add_feature(fronteiras, edgecolor="white", linewidth=3.0, zorder=5)

    ax.add_feature(costa, edgecolor="#111111", linewidth=1.35, zorder=6)
    ax.add_feature(estados, edgecolor="#0f172a", linewidth=1.45, zorder=6)
    ax.add_feature(fronteiras, edgecolor="#000000", linewidth=1.65, zorder=6)

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="gray", alpha=0.35, linestyle=":")
    gl.top_labels = False
    gl.right_labels = False

    for nome, (clat, clon, dx, dy, ha) in CIDADES_MAPA.items():
        if lats.min() + 0.05 <= clat <= lats.max() - 0.05 and lons.min() + 0.05 <= clon <= lons.max() - 0.05:
            ax.plot(clon, clat, "ko", markersize=3.2, markeredgecolor="white", markeredgewidth=0.5, transform=ccrs.PlateCarree(), zorder=7)
            ax.text(
                clon + dx, clat + dy, nome, fontsize=6.9, fontweight="bold", ha=ha, va="center",
                color="#0f172a", transform=ccrs.PlateCarree(), zorder=7,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.80, edgecolor="none")
            )


def gerar_sondagem(nc, iy, ix, cname, cid, idx, out_dir, res_label, dt_brt, dt_utc):
    from matplotlib.patches import Circle
    import matplotlib.patheffects as pe

    BG = "#060912"
    CARD_BG = "#0f172a"
    CARD_EC = "#1e293b"
    TXT = "#f1f5f9"
    MUTED = "#94a3b8"
    HALO = [pe.withStroke(linewidth=2.4, foreground=BG)]

    p_pa = np.asarray(nc.variables["P"][0, :, iy, ix] + nc.variables["PB"][0, :, iy, ix], dtype=float)
    p_hpa = p_pa / 100.0
    theta = np.asarray(nc.variables["T"][0, :, iy, ix], dtype=float) + 300.0
    t_c = theta * (p_pa / 100000.0) ** (RD / CP) - 273.15
    qv = np.maximum(np.asarray(nc.variables["QVAPOR"][0, :, iy, ix], dtype=float), 1e-7)
    e_c = (p_hpa * qv) / (EPS + qv)
    td_c = np.minimum(mpcalc.dewpoint(e_c * units.hPa).to("degC").magnitude, t_c)

    ph_stag = np.asarray(nc.variables["PH"][0, :, iy, ix] + nc.variables["PHB"][0, :, iy, ix], dtype=float) / 9.80665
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

    fig = plt.figure(figsize=(13.6, 8.9), dpi=125, facecolor=BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.42, 1.18], height_ratios=[1.02, 1.06], wspace=0.14, hspace=0.14)

    # --- Skew-T estilo SHARPpy escuro ---
    skew = SkewT(fig, rotation=45, subplot=gs[:, 0])
    skew.ax.set_facecolor(BG)
    for sp in skew.ax.spines.values():
        sp.set_edgecolor("#334155")
    skew.ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    skew.ax.grid(True, color="#1e293b", linewidth=0.65, alpha=0.85)

    skew.plot_dry_adiabats(color="#7f1d1d", alpha=0.38, linewidth=0.7)
    skew.plot_moist_adiabats(color="#14532d", alpha=0.38, linewidth=0.7)
    skew.plot_mixing_lines(color="#15803d", alpha=0.32, linewidth=0.7, linestyle="--")
    skew.ax.axvline(0, color="#38bdf8", linestyle="--", linewidth=1.0, alpha=0.78)
    skew.ax.axvline(-20, color="#60a5fa", linestyle=":", linewidth=1.0, alpha=0.72)

    skew.plot(p_u, T_u, "#ef4444", linewidth=2.3)
    skew.plot(p_u, Td_u, "#22c55e", linewidth=2.3)

    p_fixos = np.array([950, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150], dtype=float)
    p_sel = p_fixos[(p_fixos <= p_hpa[0] - 35.0) & (p_fixos >= max(p_hpa[-1], 140.0))]
    p_barbs = np.concatenate([[p_hpa[0]], p_sel])
    u_barbs = np.interp(-p_barbs, -p_hpa, uk)
    v_barbs = np.interp(-p_barbs, -p_hpa, vk)
    skew.plot_barbs(
        p_barbs * units.hPa, u_barbs * units.knots, v_barbs * units.knots,
        length=5.6, linewidth=0.85, xloc=1.0, barbcolor="#e2e8f0", flagcolor="#e2e8f0"
    )

    skew.ax.set_ylim(1020, 100)
    skew.ax.set_xlim(-35, 42)
    skew.ax.set_xlabel("Temperatura (°C)", fontsize=9.5, color="#cbd5e1")
    skew.ax.set_ylabel("Pressão (hPa)", fontsize=9.5, color="#cbd5e1")

    # Altitudes AGL na margem esquerda (estilo SHARPpy)
    trans_y = skew.ax.get_yaxis_transform()
    for h_km in (1, 3, 6, 9, 12):
        hm = h_km * 1000.0
        if z_agl[0] <= hm <= z_agl[-1]:
            p_hm = float(np.interp(hm, z_agl, p_hpa))
            if 105.0 <= p_hm <= 990.0:
                skew.ax.plot([0.0, 0.025], [p_hm, p_hm], color="#f87171", lw=1.0, transform=trans_y, alpha=0.85)
                skew.ax.text(0.032, p_hm, f"{h_km} km", color="#f87171", fontsize=7.6, fontweight="bold",
                             va="center", ha="left", transform=trans_y, path_effects=HALO)

    sbcape = sbcin = mlcape = mlcin = mucape = mucin = np.nan
    mllcl_m = lfc_m = el_m = pwat_mm = np.nan
    mllcl_p_val = lfc_p_val = el_p_val = np.nan
    shr01 = shr03 = shr06 = srh1_lm = srh3_lm = crit_ang = np.nan
    scp_val = stp_val = 0.0
    lm = rm = None

    try:
        prof = mpcalc.parcel_profile(p_u, T_u[0], Td_u[0]).to("degC")
        skew.plot(p_u, prof, color="#f8fafc", linestyle="--", linewidth=1.35, alpha=0.92)
        skew.shade_cape(p_u, T_u, prof, facecolor="#ef4444", alpha=0.22)
        skew.shade_cin(p_u, T_u, prof, facecolor="#38bdf8", alpha=0.18)
        c, ci = mpcalc.surface_based_cape_cin(p_u, T_u, Td_u)
        sbcape, sbcin = float(c.magnitude), float(ci.magnitude)
    except Exception:
        pass

    try:
        c, ci = mpcalc.mixed_layer_cape_cin(p_u, T_u, Td_u, depth=100 * units.hPa)
        mlcape, mlcin = float(c.magnitude), float(ci.magnitude)
        ml_t, ml_td = mpcalc.mixed_layer(p_u, T_u, Td_u, depth=100 * units.hPa)
        mllcl_p, _ = mpcalc.lcl(p_u[0], ml_t, ml_td)
        mllcl_p_val = float(mllcl_p.magnitude)
        mllcl_m = float(np.interp(-mllcl_p_val, -p_hpa, z_agl))
    except Exception:
        pass

    try:
        c, ci = mpcalc.most_unstable_cape_cin(p_u, T_u, Td_u)
        mucape, mucin = float(c.magnitude), float(ci.magnitude)
    except Exception:
        pass

    try:
        lfc_p, _ = mpcalc.lfc(p_u, T_u, Td_u)
        if np.isfinite(lfc_p.magnitude):
            lfc_p_val = float(lfc_p.magnitude)
            lfc_m = float(np.interp(-lfc_p_val, -p_hpa, z_agl))
    except Exception:
        pass

    try:
        el_p, _ = mpcalc.el(p_u, T_u, Td_u)
        if np.isfinite(el_p.magnitude):
            el_p_val = float(el_p.magnitude)
            el_m = float(np.interp(-el_p_val, -p_hpa, z_agl))
    except Exception:
        pass

    try:
        pwat_mm = float(mpcalc.precipitable_water(p_u, Td_u).to("mm").magnitude)
    except Exception:
        pass

    t_0km, t_3km = np.interp([10.0, 3000.0], z_agl, t_c)
    lr03 = (t_0km - t_3km) / 3.0
    t_700, t_500 = np.interp([-700.0, -500.0], -p_hpa, t_c)
    z_700, z_500 = np.interp([-700.0, -500.0], -p_hpa, z_agl)
    lr75 = (t_700 - t_500) / max((z_500 - z_700) / 1000.0, 0.1)

    idx_0 = np.where(t_c <= 0.0)[0]
    z_0c = float(z_agl[idx_0[0]]) if len(idx_0) else np.nan
    p_0c = float(p_hpa[idx_0[0]]) if len(idx_0) else np.nan
    idx_m20 = np.where(t_c <= -20.0)[0]
    z_m20c = float(z_agl[idx_m20[0]]) if len(idx_m20) else np.nan
    p_m20c = float(p_hpa[idx_m20[0]]) if len(idx_m20) else np.nan

    # Marcações diretas de níveis no lado direito do Skew-T
    for p_lvl, lbl, cor in (
        (mllcl_p_val, "MLLCL", "#4ade80"),
        (lfc_p_val, "LFC", "#facc15"),
        (el_p_val, "EL", "#e879f9"),
        (p_0c, f"0°C ({z_0c/1000:.1f} km)" if np.isfinite(z_0c) else "0°C", "#38bdf8"),
        (p_m20c, f"-20°C ({z_m20c/1000:.1f} km)" if np.isfinite(z_m20c) else "-20°C", "#60a5fa"),
    ):
        if np.isfinite(p_lvl) and 110.0 <= p_lvl <= 995.0:
            skew.ax.plot([0.85, 0.90], [p_lvl, p_lvl], color=cor, lw=1.1, transform=trans_y, alpha=0.9)
            skew.ax.text(0.84, p_lvl, lbl, color=cor, fontsize=7.5, fontweight="bold",
                         va="center", ha="right", transform=trans_y, path_effects=HALO)

    u850, v850 = np.interp(-850.0, -p_hpa, uk), np.interp(-850.0, -p_hpa, vk)
    u500, v500 = np.interp(-500.0, -p_hpa, uk), np.interp(-500.0, -p_hpa, vk)
    w850 = float(np.hypot(u850, v850))
    w500 = float(np.hypot(u500, v500))

    try:
        su1, sv1 = mpcalc.bulk_shear(p_u, u_u, v_u, height=z_u, depth=1 * units.km)
        su3, sv3 = mpcalc.bulk_shear(p_u, u_u, v_u, height=z_u, depth=3 * units.km)
        su6, sv6 = mpcalc.bulk_shear(p_u, u_u, v_u, height=z_u, depth=6 * units.km)
        shr01 = float(np.hypot(su1.magnitude, sv1.magnitude))
        shr03 = float(np.hypot(su3.magnitude, sv3.magnitude))
        shr06 = float(np.hypot(su6.magnitude, sv6.magnitude))
        rm, lm, _ = mpcalc.bunkers_storm_motion(p_u, u_u, v_u, z_u)
        _, _, s1 = mpcalc.storm_relative_helicity(z_u, u_u, v_u, 1 * units.km, storm_u=lm[0], storm_v=lm[1])
        _, _, s3 = mpcalc.storm_relative_helicity(z_u, u_u, v_u, 3 * units.km, storm_u=lm[0], storm_v=lm[1])
        srh1_lm, srh3_lm = float(s1.magnitude), float(s3.magnitude)

        try:
            crit_ang = float(mpcalc.critical_angle(p_u, u_u, v_u, z_u, lm[0], lm[1]).to("degree").magnitude)
        except Exception:
            pass

        if np.isfinite(mucape) and np.isfinite(shr06):
            shr6_ms = shr06 * 0.514444
            srh3_hs = max(-srh3_lm, 0.0)
            shr_scp = 0.0 if shr6_ms < 10.0 else min(shr6_ms / 20.0, 1.0)
            scp_val = (mucape / 1000.0) * (srh3_hs / 50.0) * shr_scp
        if np.isfinite(mlcape) and np.isfinite(mllcl_m) and np.isfinite(shr06):
            shr6_ms = shr06 * 0.514444
            srh1_hs = max(-srh1_lm, 0.0)
            lcl_t = 1.0 if mllcl_m <= 1000.0 else (0.0 if mllcl_m >= 2000.0 else (2000.0 - mllcl_m) / 1000.0)
            shr_t = 0.0 if shr6_ms < 12.5 else (1.5 if shr6_ms > 30.0 else shr6_ms / 20.0)
            c_val = mlcin if np.isfinite(mlcin) else 0.0
            cin_t = 1.0 if c_val >= -50.0 else (0.0 if c_val <= -200.0 else (200.0 + c_val) / 150.0)
            stp_val = (mlcape / 1500.0) * lcl_t * (srh1_hs / 150.0) * shr_t * cin_t
    except Exception:
        pass

    # --- Hodógrafo estilo Pivotal / SHARPpy (topo direito) ---
    ax_h = fig.add_subplot(gs[0, 1])
    ax_h.set_facecolor(BG)
    for sp in ax_h.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.0)
    ax_h.set_xticks([])
    ax_h.set_yticks([])

    z_fine = np.arange(10.0, 10001.0, 100.0)
    uf = np.interp(z_fine, z_agl, uk)
    vf = np.interp(z_fine, z_agl, vk)

    # Enquadramento dinâmico focado no perfil do dia (como no Pivotal)
    pts_u = [0.0, float(np.min(uf)), float(np.max(uf))]
    pts_v = [0.0, float(np.min(vf)), float(np.max(vf))]
    if lm is not None:
        pts_u.append(float(lm[0].magnitude))
        pts_v.append(float(lm[1].magnitude))
    if rm is not None:
        pts_u.append(float(rm[0].magnitude))
        pts_v.append(float(rm[1].magnitude))

    cx = 0.5 * (min(pts_u) + max(pts_u))
    cy = 0.5 * (min(pts_v) + max(pts_v))
    half = max((max(pts_u) - min(pts_u)) * 0.62, (max(pts_v) - min(pts_v)) * 0.62, 28.0)

    ax_h.set_aspect("equal", adjustable="datalim")
    ax_h.set_xlim(cx - half, cx + half)
    ax_h.set_ylim(cy - half, cy + half)

    # Anéis concêntricos de 10 em 10 kt + eixos centrais com rótulos diretos
    ax_h.axhline(0, color="#64748b", linewidth=1.0, zorder=2)
    ax_h.axvline(0, color="#64748b", linewidth=1.0, zorder=2)
    for r in range(10, 130, 10):
        ax_h.add_patch(Circle((0, 0), r, fill=False, edgecolor="#334155", linestyle=":", linewidth=0.85, zorder=1))
        for rx, ry, ha, va in (
            (r, -1.8, "center", "top"),
            (-r, -1.8, "center", "top"),
            (1.6, r, "left", "center"),
            (1.6, -r, "left", "center"),
        ):
            ax_h.text(rx, ry, str(r), fontsize=7.0, color="#94a3b8", ha=ha, va=va,
                      clip_on=True, zorder=2, path_effects=HALO)

    # Setor de SRH 0-1 km relativo ao Bunkers LM (HS)
    lm_txt = "--"
    if lm is not None:
        lm_u_kt, lm_v_kt = float(lm[0].magnitude), float(lm[1].magnitude)
        lm_spd = float(np.hypot(lm_u_kt, lm_v_kt))
        lm_dir = (270.0 - np.degrees(np.arctan2(lm_v_kt, lm_u_kt))) % 360.0
        lm_txt = f"{lm_dir:03.0f}° / {lm_spd:.0f} kt"

        m01 = z_fine <= 1000.0
        poly_u = np.concatenate([[lm_u_kt], uf[m01], [lm_u_kt]])
        poly_v = np.concatenate([[lm_v_kt], vf[m01], [lm_v_kt]])
        ax_h.fill(poly_u, poly_v, color="#ec4899", alpha=0.18, zorder=3)
        ax_h.plot([lm_u_kt, uf[0]], [lm_v_kt, vf[0]], color="#f472b6", linestyle="--", linewidth=1.05, alpha=0.85, zorder=4)
        u_1k, v_1k = float(np.interp(1000.0, z_fine, uf)), float(np.interp(1000.0, z_fine, vf))
        ax_h.plot([lm_u_kt, u_1k], [lm_v_kt, v_1k], color="#f472b6", linestyle="--", linewidth=1.05, alpha=0.85, zorder=4)
        u_3k, v_3k = float(np.interp(3000.0, z_fine, uf)), float(np.interp(3000.0, z_fine, vf))
        ax_h.plot([lm_u_kt, u_3k], [lm_v_kt, v_3k], color="#94a3b8", linestyle=":", linewidth=0.85, alpha=0.65, zorder=4)

        ax_h.plot(lm_u_kt, lm_v_kt, "o", mfc="none", mec="#f8fafc", mew=1.6, markersize=6.8, zorder=8)
        ax_h.text(lm_u_kt + 2.2, lm_v_kt + 2.0, f"{lm_dir:03.0f}/{lm_spd:.0f} LM",
                  fontsize=7.8, fontweight="bold", color="#f8fafc", zorder=9, path_effects=HALO)

    if rm is not None:
        rm_u_kt, rm_v_kt = float(rm[0].magnitude), float(rm[1].magnitude)
        rm_spd = float(np.hypot(rm_u_kt, rm_v_kt))
        rm_dir = (270.0 - np.degrees(np.arctan2(rm_v_kt, rm_u_kt))) % 360.0
        ax_h.plot(rm_u_kt, rm_v_kt, "o", mfc="none", mec="#94a3b8", mew=1.2, markersize=5.2, zorder=7)
        ax_h.text(rm_u_kt + 2.0, rm_v_kt - 2.6, f"{rm_dir:03.0f}/{rm_spd:.0f} RM",
                  fontsize=7.2, color="#94a3b8", zorder=8, path_effects=HALO)

    # Curva colorida por camada (alto contraste no escuro)
    camadas = [
        (0, 1000, "#ff2a85", "0–1 km", 2.8),
        (1000, 3000, "#f97316", "1–3 km", 2.6),
        (3000, 6000, "#22c55e", "3–6 km", 2.4),
        (6000, 10000, "#38bdf8", "6–10 km", 2.1),
    ]
    for zmin, zmax, cor, lbl, lw in camadas:
        mc = (z_fine >= zmin) & (z_fine <= zmax)
        ax_h.plot(uf[mc], vf[mc], color=cor, linewidth=lw, label=lbl, zorder=5)

    # Marcadores de altura (km) direto na curva
    for h_km in (1, 2, 3, 5, 6, 8):
        uh = float(np.interp(h_km * 1000.0, z_fine, uf))
        vh = float(np.interp(h_km * 1000.0, z_fine, vf))
        ax_h.plot(uh, vh, "o", mfc=BG, mec="#f8fafc", mew=1.0, markersize=4.6, zorder=7)
        ax_h.text(uh + 1.4, vh + 1.4, str(h_km), fontsize=6.9, fontweight="bold",
                  color="#f8fafc", zorder=8, path_effects=HALO)

    if np.isfinite(crit_ang):
        ca_col = "#4ade80" if 70.0 <= crit_ang <= 110.0 else "#38bdf8"
        ax_h.text(0.03, 0.04, f"Ângulo Crítico (LM) = {crit_ang:.0f}°", transform=ax_h.transAxes,
                  fontsize=8.2, fontweight="bold", color=ca_col, va="bottom", ha="left", path_effects=HALO)

    leg = ax_h.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True,
                      facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", handlelength=1.4, columnspacing=0.9)
    leg.get_frame().set_alpha(0.88)
    ax_h.set_title("Hodógrafo 0–10 km (kt) • Bunkers LM & SRH 0–1 km (HS)", fontsize=9.2, fontweight="bold", color=TXT, pad=6)

    # --- Painel estruturado em 3 cartões escuros (base direita) ---
    ax_p = fig.add_subplot(gs[1, 1])
    ax_p.set_facecolor(BG)
    ax_p.set_xlim(0, 1)
    ax_p.set_ylim(0, 1)
    ax_p.axis("off")

    def fmt(v, dec=0, suf=""):
        return f"{v:.{dec}f}{suf}" if np.isfinite(v) else "--"

    def card(y0, y1, bg=CARD_BG, ec=CARD_EC):
        ax_p.add_patch(FancyBboxPatch(
            (0.02, y0), 0.96, y1 - y0,
            boxstyle="round,pad=0.012,rounding_size=0.022",
            facecolor=bg, edgecolor=ec, linewidth=1.0
        ))

    def kv(x_lbl, x_val, y, lbl, val, val_color=TXT, bold_val=True):
        ax_p.text(x_lbl, y, lbl, fontsize=8.1, color=MUTED, va="center", ha="left")
        ax_p.text(x_val, y, val, fontsize=8.3, color=val_color, fontweight="bold" if bold_val else "normal", va="center", ha="right")

    t2_pt = float(nc.variables["T2"][0, iy, ix]) - 273.15
    q2_pt = max(float(nc.variables["Q2"][0, iy, ix]), 1e-7)
    ps_pt = float(nc.variables["PSFC"][0, iy, ix]) / 100.0
    e2_pt = max((ps_pt * q2_pt) / (EPS + q2_pt), 1e-4)
    td2_pt = min((243.5 * np.log(e2_pt / 6.112)) / (17.67 - np.log(e2_pt / 6.112)), t2_pt)
    es2_pt = 6.112 * np.exp((17.67 * t2_pt) / (t2_pt + 243.5))
    rh2_pt = np.clip(100.0 * e2_pt / es2_pt, 0.0, 100.0)
    w10_pt = float(np.hypot(nc.variables["U10"][0, iy, ix], nc.variables["V10"][0, iy, ix])) * 3.6
    z0_txt = f"{z_0c / 1000.0:.1f}" if np.isfinite(z_0c) else "--"
    zm20_txt = f"{z_m20c / 1000.0:.1f}" if np.isfinite(z_m20c) else "--"

    # Cartão 1: Superfície
    card(0.855, 0.985)
    ax_p.text(0.04, 0.962, f"SUPERFÍCIE  •  Elevação: {h_pt:.0f} m", fontsize=8.4, fontweight="bold", color="#38bdf8", va="center", ha="left")
    kv(0.04, 0.32, 0.912, "Temp 2m", f"{t2_pt:.1f} °C")
    kv(0.37, 0.66, 0.912, "Orvalho 2m", f"{td2_pt:.1f} °C")
    kv(0.71, 0.96, 0.912, "UR", f"{rh2_pt:.0f}%")
    kv(0.04, 0.47, 0.870, "Vento 10m", f"{w10_pt:.1f} km/h")
    kv(0.53, 0.96, 0.870, "PWAT", fmt(pwat_mm, 1, " mm"))

    # Cartão 2: Termodinâmica
    card(0.425, 0.815)
    ax_p.text(0.04, 0.796, "TERMODINÂMICA", fontsize=8.4, fontweight="bold", color="#38bdf8", va="center", ha="left")
    ax_p.text(0.04, 0.752, "Parcela", fontsize=7.8, fontweight="bold", color=MUTED, va="center", ha="left")
    ax_p.text(0.66, 0.752, "CAPE (J/kg)", fontsize=7.8, fontweight="bold", color=MUTED, va="center", ha="right")
    ax_p.text(0.96, 0.752, "CIN (J/kg)", fontsize=7.8, fontweight="bold", color=MUTED, va="center", ha="right")

    parcelas = [
        (0.710, "Superfície (SB)", sbcape, sbcin),
        (0.668, "Camada Mista (ML 100 hPa)", mlcape, mlcin),
        (0.626, "Mais Instável (MU)", mucape, mucin),
    ]
    for yp, nome_p, vcape, vcin in parcelas:
        c_col = "#f87171" if (np.isfinite(vcape) and vcape >= 2000) else ("#fb923c" if (np.isfinite(vcape) and vcape >= 1000) else TXT)
        ax_p.text(0.04, yp, nome_p, fontsize=8.2, color="#cbd5e1", va="center", ha="left")
        ax_p.text(0.66, yp, fmt(vcape, 0), fontsize=8.4, fontweight="bold", color=c_col, va="center", ha="right")
        ax_p.text(0.96, yp, fmt(vcin, 0), fontsize=8.3, color="#cbd5e1", va="center", ha="right")

    ax_p.plot([0.04, 0.96], [0.594, 0.594], color="#1e293b", linewidth=0.9)
    kv(0.04, 0.47, 0.556, "MLLCL", fmt(mllcl_m, 0, " m"))
    kv(0.53, 0.96, 0.556, "LR 0–3 km", fmt(lr03, 1, " °C/km"))
    kv(0.04, 0.47, 0.506, "LFC", fmt(lfc_m, 0, " m"))
    kv(0.53, 0.96, 0.506, "LR 700–500", fmt(lr75, 1, " °C/km"))
    kv(0.04, 0.47, 0.456, "Equilíbrio (EL)", fmt(el_m, 0, " m"))
    kv(0.53, 0.96, 0.456, "0°C / -20°C", f"{z0_txt} / {zm20_txt} km")

    # Cartão 3: Cinemática & Compostos
    card(0.020, 0.385)
    ax_p.text(0.04, 0.366, "CINEMÁTICA & COMPOSTOS  •  Hemisfério Sul (LM)", fontsize=8.4, fontweight="bold", color="#38bdf8", va="center", ha="left")
    shr6_col = "#f87171" if (np.isfinite(shr06) and shr06 >= 45) else ("#fb923c" if (np.isfinite(shr06) and shr06 >= 35) else TXT)
    srh1_col = "#f87171" if (np.isfinite(srh1_lm) and srh1_lm <= -150) else ("#fb923c" if (np.isfinite(srh1_lm) and srh1_lm <= -100) else TXT)
    srh3_col = "#f87171" if (np.isfinite(srh3_lm) and srh3_lm <= -200) else ("#fb923c" if (np.isfinite(srh3_lm) and srh3_lm <= -150) else TXT)

    kv(0.04, 0.47, 0.312, "Shear 0–1 km", fmt(shr01, 0, " kt"))
    kv(0.53, 0.96, 0.312, "SRH 0–1 km (LM)", fmt(srh1_lm, 0, " m²/s²"), val_color=srh1_col)
    kv(0.04, 0.47, 0.264, "Shear 0–3 km", fmt(shr03, 0, " kt"))
    kv(0.53, 0.96, 0.264, "SRH 0–3 km (LM)", fmt(srh3_lm, 0, " m²/s²"), val_color=srh3_col)
    kv(0.04, 0.47, 0.216, "Shear 0–6 km", fmt(shr06, 0, " kt"), val_color=shr6_col)
    kv(0.53, 0.96, 0.216, "Vento 850 hPa", f"{w850:.0f} kt")
    kv(0.04, 0.47, 0.168, "Vento 500 hPa", f"{w500:.0f} kt")
    kv(0.53, 0.96, 0.168, "Bunkers LM", lm_txt)

    ax_p.plot([0.04, 0.96], [0.132, 0.132], color="#1e293b", linewidth=0.9)

    scp_bg, scp_fg = ("#7f1d1d", "#fca5a5") if scp_val >= 4.0 else (("#7c2d12", "#fdba74") if scp_val >= 1.0 else ("#1e293b", "#f1f5f9"))
    stp_bg, stp_fg = ("#7f1d1d", "#fca5a5") if stp_val >= 1.0 else (("#7c2d12", "#fdba74") if stp_val >= 0.5 else ("#1e293b", "#f1f5f9"))

    ax_p.add_patch(FancyBboxPatch((0.04, 0.042), 0.43, 0.068, boxstyle="round,pad=0.008,rounding_size=0.018", facecolor=scp_bg, edgecolor="none"))
    ax_p.text(0.255, 0.076, f"SCP (HS):  {scp_val:.2f}", fontsize=9.2, fontweight="bold", color=scp_fg, va="center", ha="center")

    ax_p.add_patch(FancyBboxPatch((0.53, 0.042), 0.43, 0.068, boxstyle="round,pad=0.008,rounding_size=0.018", facecolor=stp_bg, edgecolor="none"))
    ax_p.text(0.745, 0.076, f"STP (HS):  {stp_val:.2f}", fontsize=9.2, fontweight="bold", color=stp_fg, va="center", ha="center")

    fig.suptitle(
        f"Sondagem WRF-ICON {res_label} — {cname} | {dt_brt:%d/%m/%Y %H:%M} BRT ({dt_utc:%H}Z)",
        fontsize=11.6, fontweight="bold", color=TXT, y=0.968
    )

    spath = os.path.join(out_dir, "soundings", cid, f"f{idx:02d}.png")
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    fig.savefig(spath, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

def processar_hora(args):
    idx, arq, arq_ant, out_dir, res_label = args
    sl = slice(BORDA, -BORDA)
    with Dataset(arq) as nc:
        nc.set_auto_mask(False)
        raw = b"".join(nc.variables["Times"][0]).decode("utf-8").strip()
        dt_utc = datetime.strptime(raw, "%Y-%m-%d_%H:%M:%S")
        dt_brt = dt_utc - timedelta(hours=3)
        dx_m = float(getattr(nc, "DX", 4000.0))
        dy_m = float(getattr(nc, "DY", 4000.0))

        lats = np.asarray(nc.variables["XLAT"][0, sl, sl], dtype=float)
        lons = np.asarray(nc.variables["XLONG"][0, sl, sl], dtype=float)
        hgt = np.asarray(nc.variables["HGT"][0, sl, sl], dtype=float)
        lmask = np.asarray(nc.variables["LANDMASK"][0, sl, sl], dtype=float)
        cosa = np.asarray(nc.variables["COSALPHA"][0, sl, sl], dtype=float)
        sina = np.asarray(nc.variables["SINALPHA"][0, sl, sl], dtype=float)

        u10_raw = np.asarray(nc.variables["U10"][0, sl, sl], dtype=float)
        v10_raw = np.asarray(nc.variables["V10"][0, sl, sl], dtype=float)
        u_ms10 = u10_raw * cosa - v10_raw * sina
        v_ms10 = v10_raw * cosa + u10_raw * sina
        u_kt, v_kt = u_ms10 * 1.94384, v_ms10 * 1.94384

        rain_tot = np.asarray(nc.variables["RAINC"][0, sl, sl] + nc.variables["RAINNC"][0, sl, sl], dtype=float)
        refl = np.max(np.asarray(nc.variables["REFL_10CM"][0, :, sl, sl], dtype=float), axis=0)
        t2 = np.asarray(nc.variables["T2"][0, sl, sl], dtype=float) - 273.15
        q2 = np.maximum(np.asarray(nc.variables["Q2"][0, sl, sl], dtype=float), 1e-7)
        psfc_hpa = np.asarray(nc.variables["PSFC"][0, sl, sl], dtype=float) / 100.0
        e_hpa = np.maximum((psfc_hpa * q2) / (EPS + q2), 1e-4)
        td2 = np.minimum((243.5 * np.log(e_hpa / 6.112)) / (17.67 - np.log(e_hpa / 6.112)), t2)

        w_stag = np.asarray(nc.variables["W"][0, :, sl, sl], dtype=float)
        wmax = np.max(w_stag, axis=0)
        w_ms = 0.5 * (w_stag[:-1] + w_stag[1:])
        wspd = np.hypot(u_ms10, v_ms10) * 3.6

        p_pa = np.asarray(nc.variables["P"][0, :, sl, sl] + nc.variables["PB"][0, :, sl, sl], dtype=float)
        theta = np.asarray(nc.variables["T"][0, :, sl, sl], dtype=float) + 300.0
        t_k = theta * (p_pa / 100000.0) ** (RD / CP)
        qv = np.maximum(np.asarray(nc.variables["QVAPOR"][0, :, sl, sl], dtype=float), 1e-7)
        ph_stag = np.asarray(nc.variables["PH"][0, :, sl, sl] + nc.variables["PHB"][0, :, sl, sl], dtype=float) / 9.80665
        dz = np.maximum(ph_stag[1:] - ph_stag[:-1], 1.0)
        z_agl = np.maximum(0.5 * (ph_stag[:-1] + ph_stag[1:]) - hgt[None, :, :], 5.0)

        if idx == 0:
            diff_t0_t2 = float(np.mean((t_k[0] - 273.15) - t2))
            print(f"[Sanidade f00] Media (T_nivel0 - T2) = {diff_t0_t2:+.2f} °C")

        u_3d_raw = np.asarray(nc.variables["U"][0, :, sl, :], dtype=float)
        u_3d_m = 0.5 * (u_3d_raw[:, :, BORDA:-(BORDA + 1)] + u_3d_raw[:, :, BORDA + 1:-BORDA])
        v_3d_raw = np.asarray(nc.variables["V"][0, :, :, sl], dtype=float)
        v_3d_m = 0.5 * (v_3d_raw[:, BORDA:-(BORDA + 1), :] + v_3d_raw[:, BORDA + 1:-BORDA, :])
        u_3d = u_3d_m * cosa[None, :, :] - v_3d_m * sina[None, :, :]
        v_3d = v_3d_m * cosa[None, :, :] + u_3d_m * sina[None, :, :]

        sev = calc_severe_2d(p_pa, t_k, qv, z_agl, dz, u_3d, v_3d, u_3d_m, v_3d_m, w_ms, dx_m, dy_m)
        uh_plot = sev["uh"]

        tag_radar = tag_wind = tag_updraft = tag_uh = ""
        if idx == 1:
            diag_ok = [v for v in ("REFD_MAX", "W_UP_MAX", "WSPD10MAX", "UP_HELI_MAX", "UP_HELI_MIN") if v in nc.variables]
            print(f"[nwp_diagnostics f01] Variaveis presentes: {diag_ok}")

        if idx > 0:
            # Radar principal mantido instantaneo (REFL_10CM) para comparacao direta com radar real
            if "W_UP_MAX" in nc.variables:
                wmax = np.maximum(wmax, np.asarray(nc.variables["W_UP_MAX"][0, sl, sl], dtype=float))
                tag_updraft = " • máx 1h"
            if "WSPD10MAX" in nc.variables:
                wspd = np.maximum(wspd, np.asarray(nc.variables["WSPD10MAX"][0, sl, sl], dtype=float) * 3.6)
                tag_wind = " • máx 1h"
            if "UP_HELI_MIN" in nc.variables:
                uh_min_hs = np.maximum(-np.asarray(nc.variables["UP_HELI_MIN"][0, sl, sl], dtype=float), 0.0)
                uh_plot = np.maximum(uh_plot, uh_min_hs)
                tag_uh = " • máx 1h"

        rain_1h = np.zeros_like(rain_tot)
        if arq_ant is not None:
            with Dataset(arq_ant) as nc_ant:
                nc_ant.set_auto_mask(False)
                rprev = np.asarray(nc_ant.variables["RAINC"][0, sl, sl] + nc_ant.variables["RAINNC"][0, sl, sl], dtype=float)
                rain_1h = np.maximum(rain_tot - rprev, 0.0)

        step_barbs = max(7, lons.shape[1] // 20)

        def salvar_mapa(var_id, func_plot, titulo, relevo_cor=True, mostrar_barbs=True):
            fig = plt.figure(figsize=(8.8, 6.3), dpi=120)
            ax = plt.axes(projection=ccrs.PlateCarree())
            desenhar_base(ax, lons, lats, hgt, lmask, relevo_cor=relevo_cor)
            func_plot(ax)
            if mostrar_barbs:
                ax.barbs(
                    lons[::step_barbs, ::step_barbs], lats[::step_barbs, ::step_barbs],
                    u_kt[::step_barbs, ::step_barbs], v_kt[::step_barbs, ::step_barbs],
                    length=4.4, linewidth=0.5, color="#1e293b", alpha=0.78,
                    transform=ccrs.PlateCarree(), zorder=4
                )
            ax.set_title(titulo, fontsize=9.5, fontweight="bold")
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

        def p_mlcape(ax):
            cmap = ListedColormap(CAPE_COLORS)
            cmap.set_over("#831843")
            norm = BoundaryNorm(CAPE_LEVELS, len(CAPE_COLORS))
            if np.nanmax(sev["mlcape"]) >= CAPE_LEVELS[0]:
                ax.contourf(lons, lats, sev["mlcape"], levels=CAPE_LEVELS, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.86)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=CAPE_LEVELS, extend="max").set_label("J/kg (500+)")

        def p_shear(ax):
            lv = [15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80]
            cmap = plt.get_cmap("YlOrRd")
            norm = BoundaryNorm(lv, cmap.N)
            if np.nanmax(sev["shr6_kt"]) >= lv[0]:
                ax.contourf(lons, lats, sev["shr6_kt"], levels=lv, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.84)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=lv, extend="max").set_label("kt")

        def p_scp(ax):
            lv = [0.5, 1, 2, 4, 6, 8, 10, 14, 18, 24]
            cmap = plt.get_cmap("inferno_r")
            norm = BoundaryNorm(lv, cmap.N)
            if np.nanmax(sev["scp"]) >= lv[0]:
                ax.contourf(lons, lats, sev["scp"], levels=lv, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.86)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=lv, extend="max").set_label("SCP (HS)")

        def p_stp(ax):
            lv = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10]
            cmap = plt.get_cmap("magma_r")
            norm = BoundaryNorm(lv, cmap.N)
            if np.nanmax(sev["stp"]) >= lv[0]:
                ax.contourf(lons, lats, sev["stp"], levels=lv, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=lv, extend="max").set_label("STP (HS)")

        def p_uh(ax):
            lv = [15, 25, 40, 60, 80, 100, 150, 200, 300]
            cmap = plt.get_cmap("plasma_r")
            norm = BoundaryNorm(lv, cmap.N)
            if np.nanmax(uh_plot) >= lv[0]:
                ax.contourf(lons, lats, uh_plot, levels=lv, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=lv, extend="max").set_label("m²/s² (|UH| ciclônica)")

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
            cmap = plt.get_cmap("magma_r")
            norm = BoundaryNorm(lv, cmap.N)
            if np.nanmax(wmax) >= lv[0]:
                ax.contourf(lons, lats, wmax, levels=lv, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
            sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
            plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=lv, extend="max").set_label("m/s")

        tag = f"WRF-ICON {res_label} | {dt_brt:%d/%m %H:%M} BRT ({dt_utc:%H}Z)"
        salvar_mapa("radar", p_radar, f"Radar Simulado (dBZ{tag_radar}) — {tag} | Máx: {np.nanmax(refl):.1f} dBZ")
        salvar_mapa("rain1h", p_rain1h, f"Chuva Horária (mm/h) — {tag} | Máx: {np.nanmax(rain_1h):.1f} mm/h")
        salvar_mapa("rainacc", p_rainacc, f"Chuva Acumulada (mm) — {tag} | Máx: {np.nanmax(rain_tot):.1f} mm")
        salvar_mapa("mlcape", p_mlcape, f"MLCAPE 500+ J/kg (100 hPa) — {tag} | Máx: {np.nanmax(sev['mlcape']):.0f} J/kg", relevo_cor=True)
        salvar_mapa("shear06", p_shear, f"Cisalhamento 0–6 km (kt) — {tag} | Máx: {np.nanmax(sev['shr6_kt']):.0f} kt", relevo_cor=False)
        salvar_mapa("scp", p_scp, f"SCP — Horário (HS) — {tag} | Máx: {np.nanmax(sev['scp']):.1f}")
        salvar_mapa("stp", p_stp, f"STP — Horário (HS) — {tag} | Máx: {np.nanmax(sev['stp']):.2f}")
        salvar_mapa("uh", p_uh, f"UH 2–5 km Ciclônica (HS{tag_uh}) — {tag} | Máx: {np.nanmax(uh_plot):.0f} m²/s²")
        salvar_mapa("t2", p_t2, f"Temperatura 2 m (°C) — {tag} | {np.nanmin(t2):.1f}° a {np.nanmax(t2):.1f}°C", relevo_cor=False)
        salvar_mapa("td2", p_td2, f"Ponto de Orvalho 2 m (°C) — {tag} | Máx: {np.nanmax(td2):.1f}°C", relevo_cor=False)
        salvar_mapa("wind", p_wind, f"Vento 10 m (km/h{tag_wind}) — {tag} | Máx: {np.nanmax(wspd):.1f} km/h", relevo_cor=False)
        salvar_mapa("updraft", p_updraft, f"Corrente Ascendente Máx. (m/s{tag_updraft}) — {tag} | Pico: {np.nanmax(wmax):.1f} m/s")

        # Meteogramas e sondagens em TODAS as horas e 12 cidades
        lats_full = np.asarray(nc.variables["XLAT"][0], dtype=float)
        lons_full = np.asarray(nc.variables["XLONG"][0], dtype=float)
        meteo_hora = {}
        for cid, cname, clat, clon in CIDADES_SONDAGEM:
            iy, ix = np.unravel_index(np.argmin((lats_full - clat) ** 2 + (lons_full - clon) ** 2), lats_full.shape)
            ct2 = float(nc.variables["T2"][0, iy, ix]) - 273.15
            cq2 = max(float(nc.variables["Q2"][0, iy, ix]), 1e-7)
            cps = float(nc.variables["PSFC"][0, iy, ix]) / 100.0
            ce = max((cps * cq2) / (EPS + cq2), 1e-4)
            ctd = min((243.5 * np.log(ce / 6.112)) / (17.67 - np.log(ce / 6.112)), ct2)
            cw = float(np.hypot(nc.variables["U10"][0, iy, ix], nc.variables["V10"][0, iy, ix])) * 3.6
            crtot = float(nc.variables["RAINC"][0, iy, ix] + nc.variables["RAINNC"][0, iy, ix])
            meteo_hora[cid] = {"t2": round(ct2, 1), "td2": round(ctd, 1), "wind": round(cw, 1), "rtot": round(crtot, 2)}

            if idx % 2 == 0:
                gerar_sondagem(nc, iy, ix, cname, cid, idx, out_dir, res_label, dt_brt, dt_utc)

    return (
        idx,
        dt_utc.strftime("%Y-%m-%d %H:%MZ"),
        dt_brt.strftime("%d/%m %Hh BRT"),
        meteo_hora,
        sev["scp"].astype(np.float32),
        sev["stp"].astype(np.float32),
        uh_plot.astype(np.float32),
    )


def processar_swath_hora(args):
    idx, brt_s, scp_acc, stp_acc, uh_acc, lons, lats, hgt, lmask, out_dir, res_label = args
    specs = [
        ("scp_max", scp_acc, [0.5, 1, 2, 4, 6, 8, 10, 14, 18, 24], "inferno_r", "SCP Máx. (HS)", f"SCP Máx. Acumulado (00–{idx:02d}h) — WRF-ICON {res_label} | até {brt_s} | Pico: {np.nanmax(scp_acc):.1f}"),
        ("stp_max", stp_acc, [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10], "magma_r", "STP Máx. (HS)", f"STP Máx. Acumulado (00–{idx:02d}h) — WRF-ICON {res_label} | até {brt_s} | Pico: {np.nanmax(stp_acc):.2f}"),
        ("uh_max", uh_acc, [15, 25, 40, 60, 80, 100, 150, 200, 300], "plasma_r", "m²/s² (|UH| máx.)", f"UH 2–5 km Máx. Acumulada (00–{idx:02d}h) — WRF-ICON {res_label} | até {brt_s} | Pico: {np.nanmax(uh_acc):.0f} m²/s²"),
    ]
    for var_id, arr, lv, cmap_name, cbar_lbl, titulo in specs:
        fig = plt.figure(figsize=(8.8, 6.3), dpi=120)
        ax = plt.axes(projection=ccrs.PlateCarree())
        desenhar_base(ax, lons, lats, hgt, lmask, relevo_cor=True)
        cmap = plt.get_cmap(cmap_name)
        norm = BoundaryNorm(lv, cmap.N)
        if np.nanmax(arr) >= lv[0]:
            ax.contourf(lons, lats, arr, levels=lv, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2, alpha=0.88)
        sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
        plt.colorbar(sm, ax=ax, shrink=0.82, pad=0.02, ticks=lv, extend="max").set_label(cbar_lbl)
        ax.set_title(titulo, fontsize=9.3, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(out_dir, "maps", var_id, f"f{idx:02d}.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return idx


def main():
    wrf_dir, out_dir, res_label, cycle_str = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    arqs = sorted(glob.glob(os.path.join(wrf_dir, "wrfout_d02_*")))
    if not arqs:
        raise RuntimeError("Nenhum wrfout_d02_* encontrado!")

    for feat in (
        cfeature.LAND.with_scale("10m"),
        cfeature.OCEAN.with_scale("10m"),
        cfeature.COASTLINE.with_scale("10m"),
        cfeature.BORDERS.with_scale("10m"),
        cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none"),
    ):
        list(feat.geometries())

    jobs = [(i, arqs[i], arqs[i - 1] if i > 0 else None, out_dir, res_label) for i in range(len(arqs))]
    resultados = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(processar_hora, jobs):
            resultados.append(res)
    resultados.sort(key=lambda x: x[0])

    # Gerar mapas de Máximo Acumulado (Swath) para SCP, STP e UH 2-5 km
    sl = slice(BORDA, -BORDA)
    with Dataset(arqs[0]) as nc0:
        nc0.set_auto_mask(False)
        lats = np.asarray(nc0.variables["XLAT"][0, sl, sl], dtype=float)
        lons = np.asarray(nc0.variables["XLONG"][0, sl, sl], dtype=float)
        hgt = np.asarray(nc0.variables["HGT"][0, sl, sl], dtype=float)
        lmask = np.asarray(nc0.variables["LANDMASK"][0, sl, sl], dtype=float)

    scp_run = np.zeros_like(resultados[0][4], dtype=np.float32)
    stp_run = np.zeros_like(resultados[0][5], dtype=np.float32)
    uh_run = np.zeros_like(resultados[0][6], dtype=np.float32)
    swath_jobs = []
    for idx, utc_s, brt_s, mdata, scp_h, stp_h, uh_h in resultados:
        scp_run = np.maximum(scp_run, scp_h)
        stp_run = np.maximum(stp_run, stp_h)
        uh_run = np.maximum(uh_run, uh_h)
        swath_jobs.append((idx, brt_s, scp_run.copy(), stp_run.copy(), uh_run.copy(), lons, lats, hgt, lmask, out_dir, res_label))

    with ProcessPoolExecutor(max_workers=4) as ex:
        list(ex.map(processar_swath_hora, swath_jobs))

    steps_meta = []
    meteograms = {cid: {"name": cname, "times": [], "t2": [], "td2": [], "wind": [], "rain1h": []} for cid, cname, _, _ in CIDADES_SONDAGEM}
    prev_rtot = {cid: None for cid, _, _, _ in CIDADES_SONDAGEM}

    for idx, utc_s, brt_s, mdata, _, _, _ in resultados:
        steps_meta.append({"idx": idx, "code": f"f{idx:02d}", "utc": utc_s, "brt": brt_s, "has_sounding": (idx % 2 == 0)})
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
        "model": f"WRF-ICON ({res_label} • MYNN 2.5)",
        "cycle_utc": cycle_str.replace("_", " ") + " UTC",
        "updated_brt": (datetime.now(timezone.utc) - timedelta(hours=3)).strftime("%d/%m/%Y %H:%M BRT"),
        "disclaimer": "SCP e STP são calibrados para tempestades dos EUA; em SC indicam ambiente favorável, não probabilidade direta.",
        "steps": steps_meta,
        "cities": [{"id": cid, "name": cname} for cid, cname, _, _ in CIDADES_SONDAGEM],
        "variables": [
            {"id": "radar", "name": "Radar Simulado (dBZ)"},
            {"id": "rain1h", "name": "Chuva Horária (mm/h)"},
            {"id": "rainacc", "name": "Chuva Acumulada (mm)"},
            {"id": "mlcape", "name": "MLCAPE 500+ J/kg (100 hPa)"},
            {"id": "shear06", "name": "Cisalhamento 0–6 km (kt)"},
            {"id": "scp", "name": "SCP — Horário (HS)"},
            {"id": "scp_max", "name": "SCP — Máx. Acumulado / Swath (HS)"},
            {"id": "stp", "name": "STP — Horário (HS)"},
            {"id": "stp_max", "name": "STP — Máx. Acumulado / Swath (HS)"},
            {"id": "uh", "name": "UH 2–5 km — Horária (HS)"},
            {"id": "uh_max", "name": "UH 2–5 km — Máx. Acumulada / Swath (HS)"},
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
    print(f"Pós-processamento concluído: {len(steps_meta)} horários, {len(CIDADES_SONDAGEM)} cidades e swaths publicados.")


if __name__ == "__main__":
    main()
