# TPOSE-Vel-tiw

Tropical-wave / TIW analysis of the final **TPOSE-Vel** product (Sep 2012 – Jun 2013, daily,
1/6°, 20S–20N, upper ~500 m): the 4 assimilation windows (sep2012/run_iter14, nov2012/run_iter20,
jan2013/run_iter14, mar2013/run_iter16) blended linearly across their 2-month overlaps.

- Product: `/data/SO3/edavenport/tpose6/TPOSE-Vel/tpose_vel_<VAR>_<mon>_daily_20Sto20N.nc`
  (blending recipe: `vel-assim-manuscript/process_tpose_vel.py`)
- Cache: `/data/SO3/edavenport/tpose6/cache/TPOSE-Vel-tiw/` (written by `extract.py`)

| file | what |
|---|---|
| `extract.py` | one pass over the product → 170/140/110°W meridional sections and 5°S/0°/5°N zonal sections (0–525 m), near-surface maps, 20 °C depth + v(95 m) maps, ETAN |
| `fig_overview.py` | `figs/tiw_overview_140W.png`: 3 SSH′ peak snapshots, SSH(5°N, 0°), θ(5°N), v(0°), u′(0°) at 140°W |
| `fig_wave_id.py` | Yanai vs Rossby at 140°W (Sep–Feb): `wave_id_spectra.png` (lat × period), `wave_id_symmetry_{yanai,rossby}.png` (N–S correlation by band, 170/140/110°W) |

| `fig_wave_cycle.py` | lag-regression wave cycle per band (index: SSH 5°N or v 0° at 140°W): `wave_cycle_maps_{yanai,rossby}.png` (SSH′+currents, SST′, 20 °C depth′+v′95 m), `wave_cycle_sec140w[_500m]_{yanai,rossby}.png` (θ′, u′, v′ lat–depth, 0–250 m and 0–500 m) |
| `anim3d.py` | 3D box movies 170–110°W, 5°S–10°N, 0–400 m (θ′ + daily 20 °C, SSH′, u′, v′), one per band: `anim3d_{rossby,yanai}_110W.mp4`; `anim3d.py still` → check frames |

Run with `~/miniforge3/envs/tpose/bin/python <script>`.
