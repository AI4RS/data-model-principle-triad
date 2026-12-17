"""Usage: calibration.py OUT   (OUT holds unet_s*_calib.csv written by train_seg.py)
90%-level calibration tests by region with bootstrap intervals over images (B=4000, one RNG stream per region).
Counts are summed over the U-Net runs for each image first. Three questions, pass mark 85% (Table 3):
  water_right   : of pixels the model calls water with >= 90% confidence, share that are water
  water_cover   : of flooded pixels, share NOT marked dry with >= 90% confidence (90% set contains 'water')
  all_cover     : of all labelled pixels, share whose true class is in the 90% set (the literal reading of Table 3)"""
import sys, os, glob, zlib, numpy as np, pandas as pd
OUTD = sys.argv[1]; B = 4000
fs = sorted(glob.glob(os.path.join(OUTD, 'unet_s[0-9]_calib.csv'))); c = pd.concat([pd.read_csv(f) for f in fs])
c['H'] = c.lo >= 0.9 - 1e-9; c['L'] = c.hi <= 0.1 + 1e-9; c['dry'] = c.n - c.water; c['psum'] = c.pmean.fillna(0) * c.n
g = c.groupby(['split', 'country', 'chip'])
im = pd.DataFrame(dict(N=g.n.sum(), W=g.water.sum(),
                       Hn=c[c.H].groupby(['split', 'country', 'chip']).n.sum(), Hw=c[c.H].groupby(['split', 'country', 'chip']).water.sum(),
                       Hp=c[c.H].groupby(['split', 'country', 'chip']).psum.sum(),
                       Lw=c[c.L].groupby(['split', 'country', 'chip']).water.sum(), Ln=c[c.L].groupby(['split', 'country', 'chip']).n.sum())).fillna(0).reset_index()
def metrics(X):   # X: 2-D arrays (draws x images) or 1-D
    s = lambda k: X[k].sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return dict(water_right=s('Hw') / s('Hn'), water_cover=1 - s('Lw') / s('W'),
                    all_cover=1 - (s('Hn') - s('Hw') + s('Lw')) / s('N'), stated=s('Hp') / s('Hn'), sure_share=(s('Hn') + s('Ln')) / s('N'))
def row(d, seed_key):
    A = {k: d[k].values.astype(float) for k in ['N', 'W', 'Hn', 'Hw', 'Hp', 'Lw', 'Ln']}
    pt = metrics(A); rng = np.random.default_rng([42, zlib.crc32(seed_key.encode())])
    idx = rng.integers(0, len(d), size=(B, len(d))); bs = metrics({k: v[idx] for k, v in A.items()})
    out = dict(images=len(d), runs=len(fs))
    for k in ['water_right', 'water_cover', 'all_cover']:
        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5]); out[k] = pt[k]; out[k + '_lo'] = lo; out[k + '_hi'] = hi
        out[k + '_verdict'] = 'pass' if lo >= 0.85 else ('FAIL' if hi < 0.85 else 'unclear')
    out['stated'] = pt['stated']; out['sure_share'] = pt['sure_share']; return out
rows = {}
for (split, country), d in im.groupby(['split', 'country']): rows[country] = row(d, country)
rows['POOLED test'] = row(im[im.split == 'test'], 'pooled')
R = pd.DataFrame(rows).T
pd.set_option('display.width', 250)
for k in ['water_right', 'water_cover', 'all_cover']:
    print(f'\n{k}:'); print(R[[k, k + '_lo', k + '_hi', k + '_verdict']].to_string(formatters={k: '{:.3f}'.format, k + '_lo': '{:.3f}'.format, k + '_hi': '{:.3f}'.format}))
print('\nstated probability of >=90%-sure water and share of pixels sure at 90%:'); print(R[['stated', 'sure_share', 'images', 'runs']].to_string())
R.to_csv(os.path.join(OUTD, 'calibration90_by_region.csv'))
