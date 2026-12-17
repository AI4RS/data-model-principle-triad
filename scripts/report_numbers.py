"""Print every number the Section 7 text and caption use, for one model (unet | vit | pixel)."""
import os, sys, glob, json
import numpy as np, pandas as pd
OUT, MODEL = sys.argv[1], sys.argv[2]
J = json.load(open(os.path.join(OUT, f'summary_{MODEL}.json'))); T = pd.read_csv(os.path.join(OUT, f'decisions_{MODEL}.csv'))
print('seeds', J['seeds'], 'global ML %.3f (seed range %.3f-%.3f) thr %.3f diff CI [%.3f, %.3f] pass mark %.3f thr pass mark %.3f' % (
    J['global_ml_mean'], J['global_ml_min'], J['global_ml_max'], J['global_thr'], *J['global_diff_ci'], J['pass_mark_ml'], J['pass_mark_thr']))
print(T[['country', 'chips', 'ml', 'ml_lo', 'ml_hi', 'thr', 'diff_lo', 'diff_hi', 'ml_confident', 'coverage', 'decision']].round(3).to_string(index=False))
print('below pass mark:', T[T.ml < J['pass_mark_ml']].country.tolist(), '| CI entirely below:', T[T.ml_hi < J['pass_mark_ml']].country.tolist())
print('thr below its pass mark:', T[T.thr < J['pass_mark_thr']].country.tolist())
print('clearly better:', T[T.diff_lo > 0].country.tolist(), '| clearly worse:', T[T.diff_hi < 0].country.tolist())
print('confident pixels worse:', T[T.ml_confident < T.ml].country.tolist(), '| coverage range %.2f-%.2f' % (T.coverage.min(), T.coverage.max()))
if 'bol_plus10' in T and T.bol_plus10.notna().any(): print('Bolivia +10 labels: %.3f (%.3f-%.3f)' % tuple(T[T.country == 'Bolivia'][['bol_plus10', 'bol_plus10_min', 'bol_plus10_max']].iloc[0]))
# pooled outcome of the decisions, per seed
if MODEL != 'pixel':
    R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, f'{MODEL}_s*_chips.csv')) if 'loco' not in f and 'bfold' not in f])
else:
    df = pd.read_csv(os.path.join(OUT, 'seeds_chip_counts.csv')); R = df[df.run == 'random']
use = set(T[T.decision.str.startswith('Use')].country)
iou = lambda a, b, c: a / (a + b + c)
acc = {}
for s in sorted(R.seed.unique()):
    for lab, X in [('10 test regions', R[(R.seed == s) & (R.country != 'Bolivia')]), ('with Bolivia', R[R.seed == s])]:
        m = X.country.isin(use)
        pol = iou(X[m].tp.sum() + X[~m].otp.sum(), X[m].fp.sum() + X[~m].ofp.sum(), X[m].fn.sum() + X[~m].ofn.sum())
        v = (iou(X.tp.sum(), X.fp.sum(), X.fn.sum()), iou(X.otp.sum(), X.ofp.sum(), X.ofn.sum()), pol); acc.setdefault(lab, []).append(v)
        print('seed', s, lab, 'model everywhere %.3f thr everywhere %.3f decisions %.3f' % v)
for lab, v in acc.items(): print('MEAN over runs,', lab, 'model everywhere %.3f thr everywhere %.3f decisions %.3f' % tuple(np.mean(v, 0)))
P = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'policy_chips.csv')); P = P[P.split != 'valid'][['chip', 'flag']]
U = R.merge(P, on='chip'); g = lambda X: iou(X.tp.sum(), X.fp.sum(), X.fn.sum())
print('range flag: %d of %d images flagged, Bolivia flagged %d; IoU flagged %.3f vs rest %.3f (all seeds pooled)' % (
    U[U.seed == U.seed.min()].flag.sum(), (U.seed == U.seed.min()).sum(), U[(U.seed == U.seed.min()) & (U.country == 'Bolivia')].flag.sum(), g(U[U.flag]), g(U[~U.flag])))
