"""TIW overview in TPOSE-Vel (cf. Fig. 1 of Liu et al. 2019 JPO, 140W moorings):
 a-c. TIW-band SSH + its geostrophic velocity on the 3 highest SSH peaks at 140W, 5N
    (TIW band = minus 33-day running mean, same filter as u'); dotted lines in d-g
 d. SSH anomaly (minus Sep-Jun mean) at 140W, 5N and 0N
 e. theta at 140W, 5N   (thermocline heave as TIW cusps pass)
 f. v at 140W, 0N                                  (5-day running mean)
 g. u' (minus 33-day running mean) at 140W, 0N    (5-day running mean)
Black line in e-g: 20 C isotherm at that location.

Reads caches written by extract.py. Run: ~/miniforge3/envs/tpose/bin/python fig_overview.py
"""
import numpy as np
import xarray as xr
import cmocean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from scipy.signal import find_peaks

matplotlib.rcParams.update({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
                            'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14})
FIG_SCALE = 0.7
DPI = round(140 / FIG_SCALE)
CACHE = '/data/SO3/edavenport/tpose6/cache/TPOSE-Vel-tiw'
OUT = '/home/edavenport/analysis/TPOSE-Vel-tiw/figs'
LON = 220.0                      # 140W
MAP = dict(lon=(170, 265), lat=(-8, 12))      # 170E-95W


def load(name, var):
    return xr.open_dataset(f'{CACHE}/{name}_{var}.nc')[var]


def hp33(da):
    """Anomaly from a centered 33-day running mean (ends use >=17 days)."""
    return da - da.rolling(time=33, center=True, min_periods=17).mean()


def snapshot(eta, day):
    """SSH' (cm-ready, m) on `day` and its geostrophic velocity arrows (|lat| >= 2.5 only)."""
    win = eta.sel(time=slice(day - np.timedelta64(16, 'D'), day + np.timedelta64(16, 'D')))
    ssha = hp33(win).sel(time=day)
    ssha = ssha.where(ssha != 0)                               # land
    x, y = ssha.XC.values, ssha.YC.values
    f = 2 * 7.2921e-5 * np.sin(np.deg2rad(y))[:, None]
    dx = np.deg2rad(np.gradient(x))[None, :] * 6.371e6 * np.cos(np.deg2rad(y))[:, None]
    dy = np.deg2rad(np.gradient(y))[:, None] * 6.371e6
    e = ssha.rolling(XC=7, YC=7, center=True).mean().values   # ~1 deg smooth before gradient
    ug = -9.81 / f * np.gradient(e, axis=0) / dy
    vg = 9.81 / f * np.gradient(e, axis=1) / dx
    ug[np.abs(y) < 2.5], vg[np.abs(y) < 2.5] = np.nan, np.nan
    q = (slice(3, None, 12), slice(None, None, 12))            # 2 deg arrows
    return ssha, (x[q[1]], y[q[0]], ug[q], vg[q])


def iso20(theta):
    """Depth (m, positive) of the 20 C isotherm from a (time, Z) profile series."""
    z = -theta.Z.values
    th = theta.transpose('time', 'Z').values
    out = np.full(th.shape[0], np.nan)
    for i, p in enumerate(th):
        k = np.where((p[:-1] >= 20) & (p[1:] < 20))[0]
        if len(k):
            k = k[0]
            out[i] = np.interp(20, [p[k + 1], p[k]], [z[k + 1], z[k]])
    return out


def main():
    T = load('sec140w', 'THETA')
    U = load('sec140w', 'UVEL')
    V = load('sec140w', 'VVEL')
    T5 = T.sel(YC=5, method='nearest')
    T0 = T.sel(YC=0, method='nearest')
    U0 = U.sel(YC=0, method='nearest').rolling(time=5, center=True).mean()   # 5-day denoise
    V0 = V.sel(YG=0, method='nearest').rolling(time=5, center=True).mean()
    up = hp33(U0)
    z20_5, z20_0 = iso20(T5), iso20(T0)
    t = T.time.values

    # snapshot days: the 3 highest SSH peaks at 140W, 5N (>= 20 days apart)
    eta = xr.open_dataset(f'{CACHE}/ETAN.nc')['ETAN']
    ssh140 = {lat: 100 * (eta - eta.mean('time')).sel(XC=LON, YC=lat, method='nearest') for lat in (5, 0)}
    pk, _ = find_peaks(ssh140[5].values, distance=20)
    days = np.sort(t[pk[np.argsort(ssh140[5].values[pk])[-3:]]])
    eta = eta.sel(XC=slice(*MAP['lon']), YC=slice(*MAP['lat']))

    fig = plt.figure(figsize=(13 * FIG_SCALE, 25 * FIG_SCALE))
    gs = fig.add_gridspec(7, 2, height_ratios=[1, 1, 1, 0.7, 1, 1, 1], width_ratios=[1, 0.025],
                          hspace=0.45, wspace=0.03)

    # a-c. maps of SSH' + geostrophic velocity
    for m, (day, lab) in enumerate(zip(days, 'abc')):
        ssha, (qx, qy, qu, qv) = snapshot(eta, day)
        ax = fig.add_subplot(gs[m, 0])
        pm = ax.pcolormesh(ssha.XC, ssha.YC, ssha * 100, cmap='RdBu_r', vmin=-8, vmax=8, shading='auto')
        ax.contourf(ssha.XC, ssha.YC, np.isnan(ssha.values), levels=[0.5, 1.5], colors='0.6')
        Qv = ax.quiver(qx, qy, qu, qv, scale=5, width=0.0025, color='k')
        ax.plot([LON, LON], [5, 0], 's', mfc='gold', mec='k', ms=9)
        ax.axhline(0, color='k', lw=0.6, ls='--')
        xt = np.arange(180, MAP['lon'][1] + 1, 20)
        ax.set_xticks(xt, [f'{360 - x}°W' if x > 180 else '180°' for x in xt])
        ax.set_yticks([-5, 0, 5, 10], ['5°S', '0°', '5°N', '10°N'])
        ax.set_aspect('equal')
        ax.set_title(f"{lab}. SSH', {np.datetime_as_string(day, 'D')}", loc='left')
        if m == 0:
            ax.quiverkey(Qv, 0.9, 1.08, 0.3, '0.3 m/s', labelpos='W', coordinates='axes')
            halo = [pe.withStroke(linewidth=3, foreground='w')]
            ax.annotate('d, e', (LON, 5), xytext=(8, 2), textcoords='offset points', fontsize=13,
                        weight='bold', path_effects=halo)
            ax.annotate('d, f, g', (LON, 0), xytext=(8, -16), textcoords='offset points', fontsize=13,
                        weight='bold', path_effects=halo)
        if m < 2:
            ax.tick_params(labelbottom=False)
    cb = fig.colorbar(pm, cax=fig.add_subplot(gs[0:3, 1]), shrink=0.6)
    cb.set_label("SSH' (cm)")

    # d. SSH line plot
    axs = [fig.add_subplot(gs[3, 0])]
    for lat, c in ((5, 'tab:red'), (0, 'tab:blue')):
        axs[0].plot(t, ssh140[lat], color=c, lw=1.5, label=f'{lat}°N' if lat else '0°')
    axs[0].axhline(0, color='0.5', lw=0.6)
    axs[0].set_ylabel('cm')
    axs[0].set_title('d. SSH anomaly at 140°W', loc='left')
    axs[0].legend(loc='upper right', ncol=2, fontsize=12)
    axs[0].tick_params(labelbottom=False)

    # e-g. 140W time-depth
    panels = [
        ('e. θ at 140°W, 5°N', T5, z20_5, cmocean.cm.thermal, (10, 30), '°C'),
        ('f. v at 140°W, 0°', V0, z20_0, 'RdBu_r', (-0.5, 0.5), 'm/s'),
        ("g. u' at 140°W, 0°", up, z20_0, 'RdBu_r', (-0.4, 0.4), 'm/s'),
    ]
    for r, (title, da, z20, cmap, (lo, hi), unit) in enumerate(panels, start=4):
        ax = fig.add_subplot(gs[r, 0], sharex=axs[0])
        axs.append(ax)
        da = da.transpose('Z', 'time')
        pm = ax.pcolormesh(t, -da.Z, da, cmap=cmap, vmin=lo, vmax=hi, shading='auto')
        ax.plot(t, z20, 'k', lw=1.2)
        ax.set_ylim(300, 0)
        ax.set_ylabel('Depth (m)')
        ax.set_title(title, loc='left')
        cb = fig.colorbar(pm, cax=fig.add_subplot(gs[r, 1]), extend='both')
        cb.set_label(unit)
        if r < 6:
            ax.tick_params(labelbottom=False)
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    axs[-1].set_xlim(t[0], t[-1])
    axs[-1].set_xlabel('2012–2013')
    for day, lab in zip(days, 'abc'):
        for ax in axs:
            ax.axvline(day, color='k', lw=1, ls=':')
        axs[0].annotate(lab, (day, 1), xycoords=('data', 'axes fraction'), xytext=(3, -3),
                        textcoords='offset points', ha='left', va='top', fontsize=13, weight='bold')
    axs[1].plot([], [], 'k', lw=1.2, label='20 °C')
    axs[1].legend(loc='lower left', frameon=True, fontsize=12)

    fig.savefig(f'{OUT}/tiw_overview_140W.png', dpi=DPI, bbox_inches='tight')
    print('snapshot days', days)


if __name__ == '__main__':
    main()
