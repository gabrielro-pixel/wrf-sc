import sys
from datetime import datetime, timedelta

cycle_str = sys.argv[1].strip()
run_hours = int(sys.argv[2])
res_mode = sys.argv[3].strip()
out_wps = sys.argv[4]
out_wrf = sys.argv[5]
num_met_levels = int(sys.argv[6]) if len(sys.argv) > 6 else 19
num_soil_levels = int(sys.argv[7]) if len(sys.argv) > 7 else 4

dt0 = datetime.strptime(cycle_str, "%Y-%m-%d_%H:%M:%S")
dt1 = dt0 + timedelta(hours=run_hours)
s0 = dt0.strftime("%Y-%m-%d_%H:%M:%S")
s1 = dt1.strftime("%Y-%m-%d_%H:%M:%S")

if res_mode == "3km":
    dx1, dy1, e_we1, e_sn1 = 9000, 9000, 120, 100
    i_start, j_start, e_we2, e_sn2 = 21, 21, 235, 175
    dx2, dy2, dt_step = 3000, 3000, 45
    radt1, radt2 = 9, 3
    min_dt1, min_dt2 = 9, 3
    cu2, cu_fb2 = 0, ".false."
else:
    dx1, dy1, e_we1, e_sn1 = 12000, 12000, 100, 85
    i_start, j_start, e_we2, e_sn2 = 18, 18, 190, 148
    dx2, dy2, dt_step = 4000, 4000, 60
    radt1, radt2 = 12, 4
    min_dt1, min_dt2 = 12, 4
    cu2, cu_fb2 = 3, ".true."

wps_txt = f"""&share
 wrf_core = 'ARW',
 max_dom = 2,
 start_date = '{s0}', '{s0}',
 end_date   = '{s1}', '{s1}',
 interval_seconds = 10800,
/

&geogrid
 parent_id         =   1,   1,
 parent_grid_ratio =   1,   3,
 i_parent_start    =   1,  {i_start},
 j_parent_start    =   1,  {j_start},
 e_we              = {e_we1}, {e_we2},
 e_sn              = {e_sn1}, {e_sn2},
 geog_data_res     = 'lowres', 'sc30s+lowres',
 dx = {dx1},
 dy = {dy1},
 map_proj = 'lambert',
 ref_lat   = -27.45,
 ref_lon   = -50.85,
 truelat1  = -27.45,
 truelat2  = -27.45,
 stand_lon = -50.85,
 geog_data_path = '/work/geog/WPS_GEOG_LOW_RES',
/

&ungrib
 out_format = 'WPS',
 prefix = 'FILE',
/

&metgrid
 fg_name = 'FILE',
/
"""

wrf_txt = f"""&time_control
 run_days                            = 0,
 run_hours                           = {run_hours},
 run_minutes                         = 0,
 run_seconds                         = 0,
 start_year                          = {dt0.year}, {dt0.year},
 start_month                         = {dt0.month:02d}, {dt0.month:02d},
 start_day                           = {dt0.day:02d}, {dt0.day:02d},
 start_hour                          = {dt0.hour:02d}, {dt0.hour:02d},
 end_year                            = {dt1.year}, {dt1.year},
 end_month                           = {dt1.month:02d}, {dt1.month:02d},
 end_day                             = {dt1.day:02d}, {dt1.day:02d},
 end_hour                            = {dt1.hour:02d}, {dt1.hour:02d},
 interval_seconds                    = 10800,
 input_from_file                     = .true., .true.,
 history_interval                    = 180, 60,
 frames_per_outfile                  = 1, 1,
 restart                             = .false.,
 io_form_history                     = 2,
 io_form_restart                     = 2,
 io_form_input                       = 2,
 io_form_boundary                    = 2,
 nwp_diagnostics                     = 1,
/

&domains
 time_step                           = {dt_step},
 use_adaptive_time_step              = .true.,
 step_to_output_time                 = .true.,
 target_cfl                          = 1.2, 1.2,
 target_hcfl                         = 0.84, 0.84,
 max_step_increase_pct               = 5, 51,
 starting_time_step                  = -1, -1,
 max_time_step                       = -1, -1,
 min_time_step                       = {min_dt1}, {min_dt2},
 max_dom                             = 2,
 e_we                                = {e_we1}, {e_we2},
 e_sn                                = {e_sn1}, {e_sn2},
 e_vert                              = 40, 40,
 p_top_requested                     = 5000,
 num_metgrid_levels                  = {num_met_levels},
 num_metgrid_soil_levels             = {num_soil_levels},
 dx                                  = {dx1}, {dx2},
 dy                                  = {dy1}, {dy2},
 grid_id                             = 1, 2,
 parent_id                           = 0, 1,
 i_parent_start                      = 1, {i_start},
 j_parent_start                      = 1, {j_start},
 parent_grid_ratio                   = 1, 3,
 parent_time_step_ratio              = 1, 3,
 feedback                            = 0,
 smooth_option                       = 0,
/

&physics
 mp_physics                          = 8, 8,
 do_radar_ref                        = 1,
 ra_lw_physics                       = 4, 4,
 ra_sw_physics                       = 4, 4,
 radt                                = {radt1}, {radt2},
 sf_sfclay_physics                   = 5, 5,
 sf_surface_physics                  = 2, 2,
 bl_pbl_physics                      = 5, 5,
 bl_mynn_edmf                        = 1, 1,
 icloud_bl                           = 1,
 bldt                                = 0, 0,
 cu_physics                          = 3, {cu2},
 cu_rad_feedback                     = .true., {cu_fb2},
 cudt                                = 0, 0,
 num_soil_layers                     = 4,
/

&dynamics
 hybrid_opt                          = 2,
 w_damping                           = 1,
 diff_opt                            = 1, 1,
 km_opt                              = 4, 4,
 diff_6th_opt                        = 2, 2,
 diff_6th_factor                     = 0.12, 0.12,
 base_temp                           = 290.,
 damp_opt                            = 3,
 zdamp                               = 5000., 5000.,
 dampcoef                            = 0.2, 0.2,
 khdif                               = 0, 0,
 kvdif                               = 0, 0,
 non_hydrostatic                     = .true., .true.,
 moist_adv_opt                       = 1, 1,
 scalar_adv_opt                      = 1, 1,
 epssm                               = 0.2, 0.2,
/

&bdy_control
 spec_bdy_width                      = 5,
 specified                           = .true., .false.,
 nested                              = .false., .true.,
/

&namelist_quilt
 nio_tasks_per_group                 = 0,
 nio_groups                          = 1,
/
"""

with open(out_wps, "w", encoding="utf-8") as f:
    f.write(wps_txt)
with open(out_wrf, "w", encoding="utf-8") as f:
    f.write(wrf_txt)
print(f"Namelists gerados (MYNN 2.5 + GF + adaptativo + nwp_diagnostics): {res_mode}, {run_hours}h, {s0} -> {s1}")
