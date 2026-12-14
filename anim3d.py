"""3D wave movies (TPOSE-Vel, Sep 2012 - Feb 2013, daily): theta', SSH', u', v' in one 4-panel frame.

Box 170W-110W, 5S-10N, 0-400 m, drawn as three faces: top (surface), south (5S, lon x depth),
east (110W, lat x depth). Thin grid lines every 10 deg lon, 5 deg lat and 100 m stay fixed so
phase propagation can be read against them. SSH has only the top face (faces left blank).

Each movie is one band (same Butterworth bands as fig_wave_id / fig_wave_cycle):
  rossby  25-45 d     yanai  12-22 d
All four fields are band-passed anomalies. Every panel also carries daily (unfiltered) isotherms in
black: every 4 C from 12-28 C on the side faces (20 C thick: thermocline heave) and SST 24 / 26 C on
the top (the cold-tongue front, where cusps form; 4 C steps would leave a single line there).
Top face: theta at 1 m, u/v at 16.5 m (caches from extract.py).

Run: ~/miniforge3/envs/tpose/bin/python anim3d.py [rossby yanai]    (-> figs/anim3d_<band>_110W.mp4)
     ~/miniforge3/envs/tpose/bin/python anim3d.py still              (one frame per band, for checking)
"""
import os
import sys
import shutil
import subprocess
from multiprocessing import Pool
import imageio_ffmpeg
import numpy as np
import xarray as xr
import contourpy
import cmocean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d import proj3d
from fig_overview import load, CACHE, OUT, FIG_SCALE   # also sets rcParams
from fig_wave_id import bandpass

WEST, EAST, LAT, ZBOT = 190.0, 250.0, (-5.0, 10.0), -400.0     # 170W-110W
ZGRID = np.linspace(-1.0, ZBOT, 80)                            # uniform depth rows -> even faces
PERIOD = slice('2012-09-01', '2013-02-28')
BANDS = {'rossby': ((25, 45), 'Rossby band (25–45 d)'), 'yanai': ((12, 22), 'Yanai band (12–22 d)')}
GRID = dict(lon=np.arange(WEST, EAST + 1, 10), lat=np.arange(LAT[0], LAT[1] + 1, 5), z=(-100, -200, -300))
PANELS = [('THETA', "θ'", '°C'), ('ETAN', "SSH'", 'cm'), ('UVEL', "u'", 'm/s'), ('VVEL', "v'", 'm/s')]
CMAP = cmocean.cm.balance
ISO = {'side': np.arange(12.0, 28.1, 4), 'top': (24.0, 26.0)}   # full-theta contours (black)
FPS, ANIM_DPI = 8, 110


def _ll(da):
    """Rename Y*/X* dims to lat/lon, crop to the box, depth onto ZGRID."""
    da = da.rename({d: ('lat' if d[0] == 'Y' else 'lon') for d in da.dims if d[0] in 'XY'}).reset_coords(drop=True)
    if 'lat' in da.dims:
        da = da.sel(lat=slice(LAT[0] - 0.1, LAT[1] + 0.1))
    if 'lon' in da.dims:
        da = da.sel(lon=slice(WEST - 0.1, EAST + 0.1))
    if 'Z' in da.dims:
        da = da.interp(Z=ZGRID)
    return da.load()


def faces(var):
    """Unfiltered daily faces {top, south, east} for var (ETAN: top only, in cm)."""
    if var == 'ETAN':
        return {'top': _ll(xr.open_dataset(f'{CACHE}/ETAN.nc')['ETAN'] * 100)}
    return {'top': _ll(load('surf', var)), 'south': _ll(load('zsec5s', var)), 'east': _ll(load('sec110w', var))}


def bp(da, band):
    x = da.values
    return da.copy(data=bandpass(x.reshape(len(x), -1), *band).reshape(x.shape))


def prepare(band):
    """{var: {face: band-passed DataArray}} over PERIOD, plus unfiltered theta faces and colour limits."""
    F, raw = {}, {}
    for var, _, _ in PANELS:
        f = faces(var)
        F[var] = {k: bp(da, band).sel(time=PERIOD) for k, da in f.items()}
        if var == 'THETA':
            raw = {k: da.sel(time=PERIOD) for k, da in f.items()}
    # symmetric limits: 99.5th pct of |anomaly| over all faces and days, 2 significant figures
    lims = {v: float(f'{np.nanpercentile(np.abs(np.concatenate([d.values.ravel() for d in F[v].values()])), 99.5):.2g}')
            for v in F}
    return F, raw, lims


# --- drawing -----------------------------------------------------------------------------------
def _contour(ax, a, b, field, face, to3d):
    gen = contourpy.contour_generator(a, b, np.ma.masked_invalid(field))
    for level in ISO[face]:
        lw = 1.8 if (face == 'side' and level == 20) else 1.0
        for xy in gen.lines(level):
            ax.plot(*to3d(xy[:, 0], xy[:, 1]), color='k', lw=lw, zorder=5)


def _snap(c, lo, hi):
    c = c.copy()
    c[[0, -1]] = lo, hi          # edge rows <= 1/12 deg off on staggered points: snap so faces meet
    return c


def draw(ax, p, cmap, norm, iso):
    """p: {face: 2D DataArray}; missing faces are left blank. iso: unfiltered theta faces for the isotherms."""
    kw = dict(rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False, zorder=1)
    z = ZGRID
    if 'south' in p:
        x = _snap(p['south'].lon.values, WEST, EAST)
        X, Z = np.meshgrid(x, z)
        ax.plot_surface(X, np.full_like(X, LAT[0]), Z, facecolors=cmap(norm(p['south'].values)), **kw)
    if 'east' in p:
        y = _snap(p['east'].lat.values, *LAT)
        Y, Z = np.meshgrid(y, z)
        ax.plot_surface(np.full_like(Y, EAST), Y, Z, facecolors=cmap(norm(p['east'].values)), **kw)
    x, y = _snap(p['top'].lon.values, WEST, EAST), _snap(p['top'].lat.values, *LAT)
    X, Y = np.meshgrid(x, y)
    ax.plot_surface(X, Y, np.zeros_like(X), facecolors=cmap(norm(p['top'].values)), **kw)
    _contour(ax, _snap(iso['south'].lon.values, WEST, EAST), z, iso['south'].values, 'side',
             lambda a, b: (a, np.full_like(a, LAT[0]), b))
    _contour(ax, _snap(iso['east'].lat.values, *LAT), z, iso['east'].values, 'side',
             lambda a, b: (np.full_like(a, EAST), a, b))
    _contour(ax, _snap(iso['top'].lon.values, WEST, EAST), _snap(iso['top'].lat.values, *LAT), iso['top'].values,
             'top', lambda a, b: (a, b, np.zeros_like(a)))
    _grid(ax)
    ax.set(xlim=(WEST, EAST), ylim=LAT, zlim=(ZBOT, 0))
    ax.set_box_aspect((3.0, 2.2, 1.2), zoom=0.95)
    ax.view_init(elev=32, azim=-62)
    xt = GRID['lon'][::2]
    ax.set_xticks(xt, [f'{360 - t:.0f}°W' for t in xt])
    ax.set_yticks(GRID['lat'][1:], ['0°', '5°N', '10°N'])     # 5S is the front edge
    ax.set_zticks([])
    ax.zaxis.line.set_color('none')
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.fill = False
        a.pane.set_edgecolor('none')
    ax.grid(False)
    _depth_axis(ax)


def _grid(ax):
    """Fixed reference lines on the three faces (the phase markers) + the box outline."""
    g = dict(color='0.15', lw=0.6, alpha=0.55, zorder=4)
    s, e, top = LAT[0], EAST, 0.0
    for lon in GRID['lon']:
        ax.plot([lon, lon], [LAT[0], LAT[1]], [top, top], **g)      # top: meridians
        ax.plot([lon, lon], [s, s], [top, ZBOT], **g)               # south face: verticals
    for lat in GRID['lat']:
        ax.plot([WEST, EAST], [lat, lat], [top, top], **(g | dict(ls='--') if lat == 0 else g))
        ax.plot([e, e], [lat, lat], [top, ZBOT], **g)               # east face: verticals
    for d in GRID['z']:
        ax.plot([WEST, EAST], [s, s], [d, d], **g)
        ax.plot([e, e], [LAT[0], LAT[1]], [d, d], **g)
    for a, b, c in (([WEST, EAST], [s, s], [ZBOT, ZBOT]), ([e, e], [LAT[0], LAT[1]], [ZBOT, ZBOT]),
                    ([WEST, WEST], [s, s], [top, ZBOT])):
        ax.plot(a, b, c, color='k', lw=0.8, zorder=4)


def _depth_axis(ax):
    """Depth labels on the box's SW edge (mplot3d's own z axis floats off the box)."""
    proj = ax.get_proj()
    for d in (0, -100, -200, -300, -400):
        xy = proj3d.proj_transform(WEST, LAT[0], d, proj)[:2]
        ax.annotate(f'{-d:.0f}', xy, xytext=(-5, 0), textcoords='offset points', ha='right', va='center', fontsize=11)
    xy = proj3d.proj_transform(WEST, LAT[0], ZBOT / 2, proj)[:2]
    ax.annotate('depth (m)', xy, xytext=(-36, 0), textcoords='offset points', ha='center', va='center',
                rotation=90, fontsize=12)


def frame(F, raw, lims, t, title):
    fig = plt.figure(figsize=(20 * FIG_SCALE, 13.5 * FIG_SCALE))
    for i, (var, label, unit) in enumerate(PANELS):
        ax = fig.add_subplot(2, 2, i + 1, projection='3d', computed_zorder=False)
        norm = Normalize(-lims[var], lims[var])
        p = {k: da.isel(time=t) for k, da in F[var].items()}
        draw(ax, p, CMAP, norm, {k: da.isel(time=t) for k, da in raw.items()})
        ax.set_title(label, loc='left', y=0.98)
        cax = ax.inset_axes([1.06, 0.25, 0.022, 0.5])
        fig.colorbar(ScalarMappable(norm, CMAP), cax=cax).set_label(unit)
    day = str(F['ETAN']['top'].time.values[t])[:10]
    fig.text(0.01, 0.99, f'{day}   {title}', fontsize=16, va='top', weight='bold')
    fig.text(0.99, 0.99, 'black: daily θ — sides 12–28 °C every 4 °C (20 °C thick), top SST 24, 26 °C',
             fontsize=12, va='top', ha='right', color='0.3')
    fig.subplots_adjust(left=0.04, right=0.9, bottom=0.02, top=0.93, wspace=0.3, hspace=0.05)
    return fig


# --- movies ------------------------------------------------------------------------------------
_STATE = {}                         # inherited by forked workers


def _job(args):
    t, path = args
    fig = frame(*_STATE['data'], t, _STATE['title'])
    fig.savefig(path, dpi=ANIM_DPI)
    plt.close(fig)


def movie(key):
    band, title = BANDS[key]
    _STATE.update(data=prepare(band), title=title)
    nt = _STATE['data'][0]['ETAN']['top'].sizes['time']
    frames = f'{CACHE}/anim3d_frames_{key}'
    os.makedirs(frames, exist_ok=True)
    with Pool(64) as pool:
        pool.map(_job, [(t, f'{frames}/{t:03d}.png') for t in range(nt)], chunksize=1)
    out = f'{OUT}/anim3d_{key}_110W.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', str(FPS),
                    '-i', f'{frames}/%03d.png', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', out], check=True)
    shutil.rmtree(frames)
    print(f'wrote {out} ({nt} frames)', flush=True)


if __name__ == '__main__':
    args = sys.argv[1:] or list(BANDS)
    if args == ['still']:
        for key, (band, title) in BANDS.items():
            F, raw, lims = prepare(band)
            print(key, lims, flush=True)
            t = int(np.argmax(F['ETAN']['top'].time.values == np.datetime64('2012-10-20')))
            fig = frame(F, raw, lims, t, title)
            fig.savefig(f'{OUT}/anim3d_{key}_110W_still.png', dpi=ANIM_DPI)
            plt.close(fig)
    else:
        for key in args:
            movie(key)
