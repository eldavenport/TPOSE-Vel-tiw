"""Which TIW signals are Yanai-like vs Rossby-like, on vs off the equator (140W, TIW season).

Fig 1  wave_id_spectra.png   latitude x period, variance-preserving spectra (f*S) of
                             SSH, SST, 20C depth, u, v at 140W. Expect v energy at the
                             equator near 17 d (Yanai), SSH/theta energy near 5N at ~33 d (Rossby).
Fig 2  wave_id_symmetry_{yanai,rossby}.png  north-south test at 170W, 140W, 110W: correlation of band-passed series at +y vs -y.
                             +1 = symmetric, -1 = antisymmetric about the equator.
                             Yanai: v symmetric, SSH/u/theta antisymmetric.
                             Rossby (n=1): v antisymmetric, SSH/u/theta symmetric.
                             Bottom row: north/south band-std ratio (how one-sided the signal is).

u, v are 0-50 m means. Window = TIW season (Sep 2012 - early Feb 2013).
Run: ~/miniforge3/envs/tpose/bin/python fig_wave_id.py
"""
import numpy as np
import xarray as xr
from scipy.signal import butter, sosfiltfilt, detrend
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cmocean
from fig_overview import load, iso20, CACHE, OUT, FIG_SCALE, DPI   # also sets rcParams

WINDOW = slice('2012-09-01', '2013-02-10')        # TIWs shut off in early Feb
BANDS = {'Yanai band (12–22 d)': (12, 22), 'Rossby band (25–45 d)': (25, 45)}
LAT = (-8, 10)
SECS = {'170°W': ('170w', 190.0), '140°W': ('140w', 220.0), '110°W': ('110w', 250.0)}
# categorical slots 1-3 (dataviz default; the only set that passes all-pairs CVD), markers as backup
LONSTYLE = {'170°W': ('#257de0', 'o'), '140°W': ('#f47230', 's'), '110°W': ('#00b894', '^')}


def fields(tag, lon):
    """dict name -> DataArray (time, lat) at one longitude over the full record (lat symmetric about 0)."""
    T = load(f'sec{tag}', 'THETA')
    U = load(f'sec{tag}', 'UVEL')
    V = load(f'sec{tag}', 'VVEL')
    eta = xr.open_dataset(f'{CACHE}/ETAN.nc')['ETAN'].sel(XC=lon, method='nearest')
    top = lambda da: da.sel(Z=slice(0, -50)).mean('Z')
    z20 = xr.DataArray(np.stack([iso20(T.isel(YC=j)) for j in range(T.sizes['YC'])], axis=1),
                       coords={'time': T.time, 'YC': T.YC}, dims=('time', 'YC'))
    out = {'SSH': 100 * eta, 'SST': T.isel(Z=0), '20 °C depth': z20, 'u': top(U), 'v': top(V)}
    return {k: da.reset_coords(drop=True).rename({'YG' if 'YG' in da.dims else 'YC': 'lat'}).transpose('time', 'lat')
            for k, da in out.items()}


def spectrum(x):
    """Variance-preserving periodogram f*S(f) along axis 0 (detrended, Hann, 3-bin smoothed)."""
    n = x.shape[0]
    x = detrend(x, axis=0) * np.hanning(n)[:, None]
    S = np.abs(np.fft.rfft(x, axis=0)) ** 2
    S = np.apply_along_axis(lambda s: np.convolve(s, np.ones(3) / 3, 'same'), 0, S)
    f = np.fft.rfftfreq(n, d=1.0)
    return f[1:], (f[:, None] * S)[1:]


def bandpass(x, lo, hi):
    sos = butter(4, [1 / hi, 1 / lo], btype='band', fs=1.0, output='sos')
    return sosfiltfilt(sos, detrend(x, axis=0), axis=0)


def fig_spectra(F):
    fig, axs = plt.subplots(1, len(F), figsize=(17 * FIG_SCALE, 6 * FIG_SCALE), sharey=True,
                            gridspec_kw=dict(wspace=0.08))
    for ax, (name, da) in zip(axs, F.items()):
        da = da.sel(time=WINDOW, lat=slice(*LAT))
        f, P = spectrum(da.values)
        keep = (1 / f >= 5) & (1 / f <= 80)
        P = P[keep] / np.nanmax(P[keep])
        pm = ax.pcolormesh(1 / f[keep], da.lat, P.T, cmap=cmocean.cm.amp, vmin=0, vmax=1, shading='nearest')
        ax.set_xscale('log')
        ax.set_xticks([8, 17, 33, 60], ['8', '17', '33', '60'])
        ax.minorticks_off()
        for p in (17, 33):
            ax.axvline(p, color='k', lw=0.8, ls='--')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_title(name, loc='left')
        ax.set_xlabel('Period (days)')
    axs[0].set_yticks([-5, 0, 5, 10], ['5°S', '0°', '5°N', '10°N'])
    axs[0].set_ylabel('Latitude at 140°W')
    cb = fig.colorbar(pm, ax=axs, pad=0.015, fraction=0.02)
    cb.set_label('f·S, fraction of field max')
    fig.savefig(f'{OUT}/wave_id_spectra.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def symmetry(da, lo, hi):
    """|lat|, corr(+y, -y), std(+y)/std(-y) of the band-passed series in the TIW window."""
    bp = da.copy(data=bandpass(da.values, lo, hi)).sel(time=WINDOW)
    y = bp.lat.values
    n = len(y)
    j = np.where((y > 0) & (y <= 8))[0]
    north, south = bp.values[:, j], bp.values[:, n - 1 - j]   # grid is exactly symmetric
    assert np.allclose(y[j], -y[n - 1 - j])
    a, b = north - north.mean(0), south - south.mean(0)
    r = (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    return y[j], r, a.std(0) / b.std(0)


def fig_symmetry(FF, band):
    """One figure per band: columns = fields, rows = N-S correlation / N/S std ratio,
    one line per longitude."""
    lo, hi = BANDS[band]
    names = list(next(iter(FF.values())))
    fig, axs = plt.subplots(2, len(names), figsize=(19 * FIG_SCALE, 8 * FIG_SCALE), sharex=True,
                            sharey='row', gridspec_kw=dict(height_ratios=[1.4, 1], hspace=0.1, wspace=0.08))
    # 95% level for r, dof ~ 2 * record length * bandwidth (independent band-passed samples)
    n_days = len(FF['140°W']['v'].sel(time=WINDOW).time)
    dof = 2 * n_days * (1 / lo - 1 / hi)
    tc = student_t.ppf(0.975, dof - 2)
    rc = tc / np.sqrt(dof - 2 + tc ** 2)
    yanai = band.startswith('Yanai')
    for c, name in enumerate(names):
        for lonlab, F in FF.items():
            col, mk = LONSTYLE[lonlab]
            y, r, ratio = symmetry(F[name], lo, hi)
            kw = dict(color=col, marker=mk, markevery=8, ms=7, lw=2, label=lonlab)
            axs[0, c].plot(y, r, **kw)
            axs[1, c].plot(y, ratio, **kw)
        axs[0, c].axhspan(-rc, rc, color='0.92', zorder=0)
        axs[0, c].axhline(0, color='0.6', lw=0.8)
        expect = 'sym' if (name == 'v') == yanai else 'antisym'
        axs[0, c].text(0.97, 0.03 if expect == 'antisym' else 0.97, f'expect {expect}', transform=axs[0, c].transAxes,
                       ha='right', va='bottom' if expect == 'antisym' else 'top', fontsize=12, color='0.35')
        axs[0, c].set_title(name, loc='left')
        axs[1, c].set_yscale('log')
        axs[1, c].axhline(1, color='0.6', lw=0.8)
        axs[1, c].set_xlabel('|lat| (°)')
        axs[1, c].set_xlim(0, 8)
    axs[0, 0].set_ylim(-1.05, 1.05)
    axs[0, 0].set_ylabel('N–S correlation\n(+1 sym, −1 antisym)')
    axs[1, 0].set_ylabel('N/S std ratio')
    axs[0, -1].legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12, frameon=False,
                      title=f'{band}\ngrey: |r|<{rc:.2f} (n.s.)', title_fontsize=12)
    fig.savefig(f'{OUT}/wave_id_symmetry_{band.split()[0].lower()}.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    FF = {lab: fields(tag, lon) for lab, (tag, lon) in SECS.items()}
    fig_spectra(FF['140°W'])
    for band in BANDS:
        fig_symmetry(FF, band)
