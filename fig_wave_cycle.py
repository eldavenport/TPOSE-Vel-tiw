"""Composite wave cycle by lag regression, one band at a time (TIW season, Sep 2012 - Feb 2013).

Index (band-passed, unit std):  Rossby band (25-45 d): SSH at 140W, 5N
                                Yanai band  (12-22 d): v (16.5 m) at 140W, 0N
Every field is band-passed in the same band and regressed onto the index at lags
(field at t + lag vs index at t), so values are "per 1 std of the index".
Lags step a quarter period: Rossby -8, 0, 8, 16 d; Yanai -4, 0, 4, 8 d.

Fig 1  wave_cycle_maps_<band>.png    rows = lags; SSH' + 16.5 m currents | SST' | 20 C depth' (+ v at 95 m contours)
Fig 2  wave_cycle_sec140w[_500m]_<band>.png rows = same lags; theta' | u' | v' on the 140W lat-depth section (0-250 m, 0-500 m)

Reads caches from extract.py (incl. sub_z20, sub_v95). Run: ~/miniforge3/envs/tpose/bin/python fig_wave_cycle.py
"""
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from fig_overview import load, CACHE, OUT, FIG_SCALE, DPI, LON   # also sets rcParams
from fig_wave_id import bandpass

WINDOW = slice('2012-09-09', '2013-02-10')      # starts late enough for the -8 d lag
BOX = dict(lat=(-8, 10), lon=(180, 260))        # 180 - 100W
CASES = {'rossby': dict(band=(25, 45), lags=(-8, 0, 8, 16), idx=('SSH', 5), name='Rossby band (25–45 d)'),
         'yanai': dict(band=(12, 22), lags=(-4, 0, 4, 8), idx=('v', 0), name='Yanai band (12–22 d)')}


def region(da):
    """Crop to BOX by C-grid index (G-points: same index = SW face) and rename dims to lat/lon."""
    y = 'YC' if 'YC' in da.dims else 'YG'
    x = 'XC' if 'XC' in da.dims else 'XG'
    g = load('surf', 'THETA')                       # C-grid defines the indices for all points
    j = np.where((g.YC >= BOX['lat'][0]) & (g.YC <= BOX['lat'][1]))[0]
    i = np.where((g.XC >= BOX['lon'][0]) & (g.XC <= BOX['lon'][1]))[0]
    return da.isel({y: j, x: i}).rename({y: 'lat', x: 'lon'}).reset_coords(drop=True)


def regress(da, index, band, lags):
    """Band-pass `da` (time first) and regress onto `index` (unit std in WINDOW) at each lag.
    Returns DataArray (lag, ...) in units of da per 1 std of index. Land / gappy points -> NaN."""
    x = da.values
    bad = np.isnan(x).any(0) | (x == 0).all(0)
    xb = bandpass(np.nan_to_num(x).reshape(len(x), -1), *band).reshape(x.shape)
    t = da.time.values
    w = np.where((t >= np.datetime64(WINDOW.start)) & (t <= np.datetime64(WINDOW.stop)))[0]
    out = [np.tensordot(index[w], xb[w + L], axes=(0, 0)) / len(w) for L in lags]
    out = np.where(bad, np.nan, np.array(out))
    return xr.DataArray(out, coords={'lag': list(lags), **{d: da[d] for d in da.dims[1:]}},
                        dims=('lag',) + da.dims[1:])


def make_index(case):
    lo, hi = case['band']
    name, lat = case['idx']
    if name == 'SSH':
        s = xr.open_dataset(f'{CACHE}/ETAN.nc')['ETAN'].sel(XC=LON, YC=lat, method='nearest')
    else:
        s = load('surf', 'VVEL').sel(XC=LON, YG=lat, method='nearest')
    s = bandpass(s.values[:, None], lo, hi)[:, 0]
    t = load('surf', 'VVEL').time.values
    s = s / s[(t >= np.datetime64(WINDOW.start)) & (t <= np.datetime64(WINDOW.stop))].std()
    return s


def lim(da, q=99):
    return float(np.nanpercentile(np.abs(da), q))


def row_label(ax, lag):
    ax.annotate(f'lag {lag:+d} d', (-0.2, 0.5), xycoords='axes fraction', rotation=90,
                ha='center', va='center', fontsize=14, weight='bold')


def fig_maps(key, case, index):
    band, lags = case['band'], case['lags']
    eta = region(xr.open_dataset(f'{CACHE}/ETAN.nc')['ETAN']) * 100
    R = {'ssh': regress(eta, index, band, lags),
         'u': regress(region(load('surf', 'UVEL')), index, band, lags),
         'v': regress(region(load('surf', 'VVEL')), index, band, lags),
         'sst': regress(region(load('surf', 'THETA')), index, band, lags),
         'z20': regress(region(load('sub', 'z20')), index, band, lags),
         'v95': regress(region(load('sub', 'v95')), index, band, lags)}
    lon, lat = R['ssh'].lon.values, R['ssh'].lat.values
    sp = lim(np.hypot(R['u'].values, R['v'].values))      # u on XG, v on XC: combine by index
    cols = [('ssh', "SSH' + currents", 'cm'), ('sst', "SST'", '°C'),
            ('z20', "20 °C depth' + v' at 95 m", 'm (+ deeper)')]
    fig, axs = plt.subplots(len(lags), 3, figsize=(20 * FIG_SCALE, 3.0 * len(lags) * FIG_SCALE + 1.5),
                            sharex=True, sharey=True, gridspec_kw=dict(hspace=0.12, wspace=0.06))
    vv = lim(R['v95'])
    for c, (k, title, unit) in enumerate(cols):
        vm = lim(R[k])
        for r, L in enumerate(lags):
            ax = axs[r, c]
            pm = ax.pcolormesh(lon, lat, R[k].sel(lag=L), cmap='RdBu_r', vmin=-vm, vmax=vm, shading='auto')
            if k == 'ssh':
                q = (slice(4, None, 9), slice(6, None, 18))          # 1.5 deg lat x 3 deg lon
                Q = ax.quiver(lon[q[1]], lat[q[0]], R['u'].sel(lag=L).values[q], R['v'].sel(lag=L).values[q],
                              scale=sp * 12, width=0.003, color='k')
                if r == 0:
                    Q0 = Q
            if k == 'z20':
                ax.contour(R['v95'].lon, R['v95'].lat, R['v95'].sel(lag=L), levels=np.array([-0.6, -0.3, 0.3, 0.6]) * vv,
                           colors='k', linewidths=0.9)
            ax.plot(LON, case['idx'][1], 's', mfc='gold', mec='k', ms=7)
            ax.axhline(0, color='k', lw=0.5, ls='--')
            ax.set_aspect(2)
            if r == 0:
                ax.set_title(title, loc='left')
            if c == 0:
                row_label(ax, L)
        cb = fig.colorbar(pm, ax=axs[:, c], orientation='horizontal', pad=0.06, fraction=0.035, aspect=30)
        cb.set_label(f'{unit} per 1σ of index')
    axs[0, 0].quiverkey(Q0, 0.80, 1.06, sp, f"{sp:.2f} m/s",
                        labelpos='E', coordinates='axes', fontproperties=dict(size=12))
    xt = np.arange(180, 241, 20)
    axs[-1, 0].set_xticks(xt, [f'{360 - x}°W' if x > 180 else '180°' for x in xt])
    axs[0, 0].set_yticks([-5, 0, 5, 10], ['5°S', '0°', '5°N', '10°N'])
    fig.text(0.9, 0.04, f"{case['name']}; index: {'SSH 5°N' if key == 'rossby' else 'v 0°'}, 140°W (gold); arrows: 16.5 m currents; "
             f"contours: v' at 95 m (±{0.3 * vv:.2f}, ±{0.6 * vv:.2f} m/s, dashed south)",
             ha='right', va='top', fontsize=11, color='0.3')
    fig.savefig(f'{OUT}/wave_cycle_maps_{key}.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def fig_sections(key, case, index, zmax=250):
    band, lags = case['band'], case['lags']
    sec = {k: load('sec140w', v).sel(Z=slice(0, -zmax)) for k, v in (('θ', 'THETA'), ('u', 'UVEL'), ('v', 'VVEL'))}
    sec = {k: da.rename({'YC' if 'YC' in da.dims else 'YG': 'lat'}).sel(lat=slice(*BOX['lat'])).reset_coords(drop=True)
           for k, da in sec.items()}
    R = {k: regress(da, index, band, lags) for k, da in sec.items()}
    Tm = sec['θ'].sel(time=WINDOW).mean('time')
    units = {'θ': '°C', 'u': 'm/s', 'v': 'm/s'}
    fig, axs = plt.subplots(len(lags), 3, figsize=(17 * FIG_SCALE, (3.2 if zmax <= 250 else 4.4) * len(lags) * FIG_SCALE + 1.5),
                            sharex=True, sharey=True, gridspec_kw=dict(hspace=0.12, wspace=0.06))
    for c, k in enumerate(R):
        vm = lim(R[k])
        for r, L in enumerate(lags):
            ax = axs[r, c]
            da = R[k].sel(lag=L)
            pm = ax.pcolormesh(da.lat, -da.Z, da.transpose('Z', 'lat'), cmap='RdBu_r', vmin=-vm, vmax=vm, shading='auto')
            ax.contour(Tm.lat, -Tm.Z, Tm.transpose('Z', 'lat'), levels=[20],
                       colors='k', linewidths=1.2)
            ax.axvline(case['idx'][1], color='goldenrod', lw=1.5, ls=':')
            if r == 0:
                ax.set_title(f"{k}' at 140°W", loc='left')
            if c == 0:
                ax.set_ylabel(f'lag {L:+d} d\nDepth (m)')
        cb = fig.colorbar(pm, ax=axs[:, c], orientation='horizontal', pad=0.06, fraction=0.035, aspect=30)
        cb.ax.xaxis.set_major_locator(MaxNLocator(4))
        cb.set_label(f'{units[k]} per 1σ of index')
    axs[0, 0].set_ylim(zmax, 0)
    axs[-1, 0].set_xticks([-5, 0, 5, 10], ['5°S', '0°', '5°N', '10°N'])
    fig.text(0.9, 0.04, f"{case['name']}; black: mean 20 °C; dotted: index latitude",
             ha='right', va='top', fontsize=11, color='0.3')
    fig.savefig(f'{OUT}/wave_cycle_sec140w{"" if zmax == 250 else f"_{zmax}m"}_{key}.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    for key, case in CASES.items():
        idx = make_index(case)
        fig_sections(key, case, idx)
        fig_sections(key, case, idx, zmax=500)
        fig_maps(key, case, idx)
