"""Summarise per-chip counts: pooled IoU per country, bootstrap CIs over chips, paired ML-minus-threshold differences,
80% pass-mark ratios, abstention, leave-one-country-out and Bolivia + 10 labelled chips."""
import os, sys, glob, json, zlib
import numpy as np, pandas as pd
OUT, MODEL = sys.argv[1], sys.argv[2]          # MODEL = pixel | unet | vit
rng = np.random.default_rng(42); B = 4000
if MODEL == 'pixel':
    df = pd.read_csv(os.path.join(OUT, 'seeds_chip_counts.csv'))
    R = df[df.run == 'random'].copy(); L = df[df.run == 'loco'].copy(); P10 = df[df.run == 'bolivia_plus10'].copy()
else:
    files = [f for f in glob.glob(os.path.join(OUT, f'{MODEL}_s*_chips.csv')) if 'loco' not in f and 'bfold' not in f]
    R = pd.concat([pd.read_csv(f) for f in files])
    bf = glob.glob(os.path.join(OUT, f'{MODEL}_s*_bfold*_chips.csv')); P10 = pd.concat([pd.read_csv(f) for f in bf]) if bf else pd.DataFrame()
    P10 = P10[P10.country == 'Bolivia'] if len(P10) else P10
    lf = glob.glob(os.path.join(OUT, f'{MODEL}_s*_loco_*_chips.csv')); L = pd.concat([pd.read_csv(f) for f in lf]) if lf else pd.DataFrame()
    L = L[L.split == 'test'] if len(L) else L   # left-out region's test images only
seeds = sorted(R.seed.unique())
iou = lambda a: a[0] / max(a.sum(), 1)
def agg(g, k=''):
    return g[[k + 'tp', k + 'fp', k + 'fn']].sum().to_numpy().astype(float)
def per_seed(g, k=''):
    return [iou(agg(g[g.seed == s], k)) for s in seeds if (g.seed == s).any()]
def chip_matrix(g, k=''):   # chips x 3, counts summed over seeds
    return g.groupby('chip')[[k + 'tp', k + 'fp', k + 'fn']].sum().to_numpy().astype(float)
def boot_ci(m):
    n = len(m); v = [iou(m[rng.integers(0, n, n)].sum(0)) for _ in range(B)]; return np.percentile(v, [2.5, 97.5])
def boot_diff(m1, m2):
    n = len(m1); v = []
    for _ in range(B):
        i = rng.integers(0, n, n); v.append(iou(m1[i].sum(0)) - iou(m2[i].sum(0)))
    return np.percentile(v, [2.5, 97.5])
isB = R.country == 'Bolivia'
G = R[~isB]
glob_seed = per_seed(G); glob_ml = float(np.mean(glob_seed))
glob_otsu = iou(G[G.seed == seeds[0]][['otp', 'ofp', 'ofn']].sum().to_numpy().astype(float))
gm = chip_matrix(G); go = G[G.seed == seeds[0]].groupby('chip')[['otp', 'ofp', 'ofn']].sum().to_numpy().astype(float)
gdiff = boot_diff(gm, go)
out = []
for c in sorted(R.country.unique()):
    rng = np.random.default_rng([42, zlib.crc32(c.encode())])   # own random stream per region: intervals do not depend on other regions
    g = R[R.country == c]; m = chip_matrix(g); o = g[g.seed == seeds[0]].groupby('chip')[['otp', 'ofp', 'ofn']].sum().to_numpy().astype(float)
    ml = float(np.mean(per_seed(g))); ot = iou(o.sum(0)); lo, hi = boot_ci(m); olo, ohi = boot_ci(o); dlo, dhi = boot_diff(m, o)
    km = chip_matrix(g, 'k'); cover = float((g.keep_frac * g.n).sum() / g.n.sum())
    row = dict(country=c, chips=int(len(m)), ml=ml, ml_seed_min=float(np.min(per_seed(g))), ml_seed_max=float(np.max(per_seed(g))),
               ml_lo=lo, ml_hi=hi, thr=ot, thr_lo=olo, thr_hi=ohi, diff=ml - ot, diff_lo=dlo, diff_hi=dhi,
               ratio_ml=ml / glob_ml, ratio_thr=ot / glob_otsu, coverage=cover, ml_confident=iou(km.sum(0)))
    if len(L) and (L.country == c).any():
        l = L[L.country == c]; lm = chip_matrix(l)
        # same chips: random-split counts restricted to those chips
        rm = g[g.chip.isin(l.chip.unique())].groupby('chip')[['tp', 'fp', 'fn']].sum().to_numpy().astype(float)
        ld = boot_diff(lm, rm)
        row.update(loco=float(np.mean(per_seed(l))), loco_minus_random=float(np.mean(per_seed(l))) - ml, lr_lo=ld[0], lr_hi=ld[1])
    if c == 'Bolivia' and len(P10):
        row.update(bol_plus10=float(np.mean(per_seed(P10))), bol_plus10_min=float(np.min(per_seed(P10))), bol_plus10_max=float(np.max(per_seed(P10))))
    out.append(row)
T = pd.DataFrame(out)
T.to_csv(os.path.join(OUT, f'summary_{MODEL}.csv'), index=False)
res = dict(model=MODEL, seeds=[int(s) for s in seeds], global_ml_mean=glob_ml, global_ml_min=float(min(glob_seed)), global_ml_max=float(max(glob_seed)),
           global_thr=glob_otsu, global_diff_ci=[float(x) for x in gdiff], pass_mark_ml=0.8 * glob_ml, pass_mark_thr=0.8 * glob_otsu,
           countries_ml_worse=int((T['diff'] < 0).sum()), countries_ml_worse_sig=int((T['diff_hi'] < 0).sum()), countries_ml_better_sig=int((T['diff_lo'] > 0).sum()))
json.dump(res, open(os.path.join(OUT, f'summary_{MODEL}.json'), 'w'), indent=1)
with pd.option_context('display.width', 300, 'display.max_columns', 40):
    print(T.round(3).to_string(index=False))
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, indent=1))
