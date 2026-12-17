import os
import numpy as np, pandas as pd, tifffile
from scipy.ndimage import uniform_filter

def load_splits(D):
    splits = {}
    for name in ['train', 'valid', 'test', 'bolivia']:
        df = pd.read_csv(os.path.join(D, 'flood_handlabeled', f'flood_{name}_data.csv'), header=None)
        splits[name] = [f.replace('_S1Hand.tif', '') for f in df[0]]
    return splits

def _fill(x):
    x = x.copy(); m = np.isfinite(x); x[~m] = np.nanmedian(x) if m.any() else -20.0; return x

def read_chip(D, cid):
    s1 = tifffile.imread(os.path.join(D, 'S1Hand', cid + '_S1Hand.tif')).astype(np.float32)
    lab = tifffile.imread(os.path.join(D, 'LabelHand', cid + '_LabelHand.tif'))
    ots = tifffile.imread(os.path.join(D, 'S1OtsuLabelHand', cid + '_S1OtsuLabelHand.tif'))
    return s1, lab, ots

def pixel_features(s1):
    vvf, vhf = _fill(s1[0]), _fill(s1[1])
    mvv, mvh = uniform_filter(vvf, 5), uniform_filter(vhf, 5)
    svv = np.sqrt(np.maximum(uniform_filter(vvf ** 2, 5) - mvv ** 2, 0))
    return np.stack([vvf, vhf, vvf - vhf, mvv, mvh, svv], -1)

def counts(y, pred, keep=None):
    if keep is not None: y, pred = y[keep], pred[keep]
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, fn
