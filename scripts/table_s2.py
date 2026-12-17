"""Table S2: results by region for the U-Net (main text), thresholding, and the ViT (alternative model)."""
import os, sys, json
import pandas as pd
OUT = sys.argv[1]
U = pd.read_csv(os.path.join(OUT, 'decisions_unet.csv')).set_index('country')
V = pd.read_csv(os.path.join(OUT, 'decisions_vit.csv')).set_index('country')
JU = json.load(open(os.path.join(OUT, 'summary_unet.json'))); JV = json.load(open(os.path.join(OUT, 'summary_vit.json')))
f = lambda r, a, lo, hi: f"{r[a]:.2f} ({r[lo]:.2f}–{r[hi]:.2f})"
d = lambda r: f"{r['diff']:+.2f} ({r.diff_lo:+.2f} to {r.diff_hi:+.2f})".replace('-0.00', '0.00').replace('+0.00', '0.00').replace('-', '\u2212')
order = [c for c in U.sort_values('ml', ascending=False).index if c != 'Bolivia'] + ['Bolivia']
rows = []
for c in order:
    u, v = U.loc[c], V.loc[c]
    rows.append({'Region': c.replace('-', ' ') + (' (not in training)' if c == 'Bolivia' else ''), 'Test images': int(u.chips),
                 'U-Net IoU (95% CI)': f(u, 'ml', 'ml_lo', 'ml_hi'), 'Thresholding IoU (95% CI)': f(u, 'thr', 'thr_lo', 'thr_hi'),
                 'U-Net minus thresholding (95% CI)': d(u), 'Decision': u.decision,
                 'ViT IoU (95% CI)': f(v, 'ml', 'ml_lo', 'ml_hi'), 'ViT minus thresholding (95% CI)': d(v)})
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, 'table_s2.csv'), index=False)
md = '| ' + ' | '.join(T.columns) + ' |\n|' + '---|' * len(T.columns) + '\n' + ''.join('| ' + ' | '.join(str(v) for v in r) + ' |\n' for r in T.values)
md += (f"\nAll ten test regions: U-Net {JU['global_ml_mean']:.2f} ({len(JU['seeds'])} runs, {JU['global_ml_min']:.2f}–{JU['global_ml_max']:.2f}), "
       f"ViT {JV['global_ml_mean']:.2f} ({len(JV['seeds'])} runs, {JV['global_ml_min']:.2f}–{JV['global_ml_max']:.2f}), thresholding {JU['global_thr']:.2f}. "
       f"Pass marks (80% of overall IoU): U-Net {JU['pass_mark_ml']:.2f}, ViT {JV['pass_mark_ml']:.2f}, thresholding {JU['pass_mark_thr']:.2f}.\n")
open(os.path.join(OUT, 'table_s2.md'), 'w').write(md); print(md)
