"""One pass over the blended TPOSE-Vel product (Sep 2012 - Jun 2013, daily) -> small caches.

Product: /data/SO3/edavenport/tpose6/TPOSE-Vel/tpose_vel_<VAR>_<mon>_daily_20Sto20N.nc
(4 assimilation windows blended linearly over 2-month overlaps; see
vel-assim-manuscript/process_tpose_vel.py for the recipe).

Each daily record is stored as one compressed (Z, Y, X) chunk, so every slice costs a
full-chunk decompress; we pull everything we want from each chunk at once:
  sec<lon>w_<V>.nc : meridional sections at 170W/140W/110W, 0-525 m, all lats (time, Z, Y)
  surf_<V>.nc    : near-surface map at 16.5 m (U, V) / 1 m (THETA) (time, Y, X)
  sub_z20.nc     : 20 C isotherm depth map (m, positive) (time, Y, X)
  sub_v95.nc     : v at 95 m map (time, Y, X)
  zsec<lat>_<V>.nc : zonal sections at 5S / 0 / 5N, 0-525 m, all lons (time, Z, X)
ETAN is 2D and small; it is just concatenated.

Run: ~/miniforge3/envs/tpose/bin/python extract.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import xarray as xr

SRC = '/data/SO3/edavenport/tpose6/TPOSE-Vel'
CACHE = '/data/SO3/edavenport/tpose6/cache/TPOSE-Vel-tiw'
MONTHS = ['sep2012', 'oct2012', 'nov2012', 'dec2012', 'jan2013',
          'feb2013', 'mar2013', 'apr2013', 'may2013', 'jun2013']
NZ = 44                       # Z[:44] reaches 525 m
SECS = {'170w': 190.0, '140w': 220.0, '110w': 250.0}   # tag -> XC (deg E)
ZSECS = {'5s': -5.0, 'eq': 0.0, '5n': 5.0}             # tag -> lat
SURF_K = {'THETA': 0, 'UVEL': 7, 'VVEL': 7}   # 1 m for SST; 16.5 m for currents
SUB = {'THETA': 'z20', 'VVEL': 'v95'}            # extra subsurface maps
K95 = 21                                         # Z[21] = -95 m


def z20(a, z):
    """20 C isotherm depth from (Z, Y, X) theta, z positive down; NaN on land / no crossing."""
    below = a < 20
    np.seterr(divide="ignore", invalid="ignore")   # land columns are masked below
    k = below.argmax(0)
    kk = np.clip(k, 1, None)[None]
    t0, t1 = np.take_along_axis(a, kk - 1, 0)[0], np.take_along_axis(a, kk, 0)[0]
    d = z[kk[0] - 1] + (t0 - 20) / (t0 - t1) * (z[kk[0]] - z[kk[0] - 1])
    return np.where(below.any(0) & (k > 0), d, np.nan).astype('float32')


def src(var, mon):
    return f'{SRC}/tpose_vel_{var}_{mon}_daily_20Sto20N.nc'


def one(args):
    var, mon = args
    ds = xr.open_dataset(src(var, mon))
    da = ds[var]
    xdim = [d for d in da.dims if d.startswith('X')][0]
    ydim = [d for d in da.dims if d.startswith('Y')][0]
    ix = {tag: int(np.abs(ds[xdim].values - lon).argmin()) for tag, lon in SECS.items()}
    iy = {tag: int(np.abs(ds[ydim].values - lat).argmin()) for tag, lat in ZSECS.items()}
    sec, surf, sub, zsec = {tag: [] for tag in SECS}, [], [], {tag: [] for tag in ZSECS}
    zpos = -ds['Z'].values[:NZ]
    for i in range(ds.sizes['time']):
        a = da.isel(time=i).values           # one chunk decompress
        for tag, j in ix.items():
            sec[tag].append(a[:NZ, :, j])
        for tag, j in iy.items():
            zsec[tag].append(a[:NZ, j, :])
        surf.append(a[SURF_K[var]])
        if var == 'THETA':
            sub.append(z20(a[:NZ], zpos))
        elif var == 'VVEL':
            sub.append(a[K95])
    bare = lambda d: d.drop_vars([c for c in d.coords if c not in d.dims])
    sec = {tag: bare(da.isel(Z=slice(0, NZ), **{xdim: j}).copy(data=np.stack(sec[tag]))) for tag, j in ix.items()}
    surf = bare(da.isel(Z=SURF_K[var]).copy(data=np.stack(surf)))
    zsec = {tag: bare(da.isel(Z=slice(0, NZ), **{ydim: j}).copy(data=np.stack(zsec[tag]))) for tag, j in iy.items()}
    if sub:
        sub = bare(da.isel(Z=0).copy(data=np.stack(sub))).rename(SUB[var])
    return var, mon, sec, surf, sub, zsec


def main():
    os.makedirs(CACHE, exist_ok=True)
    need = lambda v: ([f'{CACHE}/sec{t}_{v}.nc' for t in SECS] + [f'{CACHE}/surf_{v}.nc']
                      + ([f'{CACHE}/sub_{SUB[v]}.nc'] if v in SUB else [])
                      + [f'{CACHE}/zsec{t}_{v}.nc' for t in ZSECS])
    jobs = [(v, m) for v in SURF_K for m in MONTHS if not all(map(os.path.exists, need(v)))]
    out = {}
    with ProcessPoolExecutor(30) as ex:
        for var, mon, sec, surf, sub, zsec in ex.map(one, jobs):
            out.setdefault(var, {})[mon] = (sec, surf, sub, zsec)
            print(var, mon, flush=True)
    for var, d in out.items():
        for tag in SECS:
            if not os.path.exists(f'{CACHE}/sec{tag}_{var}.nc'):
                xr.concat([d[m][0][tag] for m in MONTHS], 'time').to_netcdf(f'{CACHE}/sec{tag}_{var}.nc')
        if not os.path.exists(f'{CACHE}/surf_{var}.nc'):
            xr.concat([d[m][1] for m in MONTHS], 'time').to_netcdf(f'{CACHE}/surf_{var}.nc')
        for tag in ZSECS:
            if not os.path.exists(f'{CACHE}/zsec{tag}_{var}.nc'):
                xr.concat([d[m][3][tag] for m in MONTHS], 'time').to_netcdf(f'{CACHE}/zsec{tag}_{var}.nc')
        if var in SUB and not os.path.exists(f'{CACHE}/sub_{SUB[var]}.nc'):
            xr.concat([d[m][2] for m in MONTHS], 'time').to_netcdf(f'{CACHE}/sub_{SUB[var]}.nc')
    if not os.path.exists(f'{CACHE}/ETAN.nc'):
        xr.concat([xr.open_dataset(src('ETAN', m))['ETAN'].reset_coords(drop=True) for m in MONTHS],
                  'time').to_netcdf(f'{CACHE}/ETAN.nc')

    # check: continuous daily record, no gaps/dupes
    for f in ['sec140w_UVEL', 'sec170w_THETA', 'sec110w_VVEL', 'surf_VVEL', 'ETAN', 'sub_z20', 'sub_v95', 'zsec5s_UVEL', 'zseceq_VVEL']:
        t = xr.open_dataset(f'{CACHE}/{f}.nc').time.values
        assert len(t) == 303 and (np.diff(t) == np.timedelta64(1, 'D')).all(), (f, len(t))
    print('ok')


if __name__ == '__main__':
    main()
