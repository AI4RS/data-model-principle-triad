"""Train a segmentation model (U-Net or ViT) on Sen1Floods11 VV/VH and score test and Bolivian images.
Train on the train split, keep the weights with the best validation IoU (every 2 epochs from epoch 10), score test + Bolivia.
Usage: train_seg.py MODEL DATA OUT SEED [EPOCHS] [EXCLUDE_COUNTRY|-] [BOLIVIA_FOLD]   MODEL = unet | vit
Optional env VIT_WEIGHTS: path of the ImageNet-21k AugReg ViT-S/16 checkpoint (.npz)."""
import os, sys, time, json
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load_splits, read_chip, counts
from models import UNet, ViTSeg
MODEL, D, OUT, SEED = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
EPOCHS = int(sys.argv[5]) if len(sys.argv) > 5 else 40
EXCL = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != '-' else None
BFOLD = int(sys.argv[7]) if len(sys.argv) > 7 else -1
VEVERY, VFROM, BS, CROP = 2, 10, 8, 256   # validate every 2 epochs from epoch 10
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(int(os.environ.get('NTHREADS', '4')))
splits = load_splits(D)
def load(cid):
    s1, lab, ots = read_chip(D, cid)
    bad = ~np.isfinite(s1).all(0); y = lab.astype(np.int64); y[bad] = -1
    return np.nan_to_num(s1, nan=0.0), y, ots
chips = {cid: load(cid) for ids in splits.values() for cid in ids}
country = lambda c: c.split('_')[0]
train_ids = [c for c in splits['train'] if EXCL is None or country(c) != EXCL]
valid_ids = [c for c in splits['valid'] if EXCL is None or country(c) != EXCL]
bol = splits['bolivia']; bol_test = bol
if BFOLD >= 0:
    perm = np.random.default_rng(100 + SEED).permutation(len(bol))
    bol_test = [bol[i] for i in perm[BFOLD * 5:(BFOLD + 1) * 5]]
    train_ids = train_ids + [b for b in bol if b not in bol_test]
vals = np.concatenate([chips[c][0][:, chips[c][1] >= 0] for c in train_ids], 1)
mu, sd = vals.mean(1).astype(np.float32), vals.std(1).astype(np.float32)
norm = lambda x: ((x - mu[:, None, None]) / sd[:, None, None]).astype(np.float32)
if MODEL == 'unet':
    net = UNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
else:
    net = ViTSeg('S', os.environ.get('VIT_WEIGHTS'))
    enc = list(net.vit.parameters()); dec = [p for n, p in net.named_parameters() if not n.startswith('vit.')]
    opt = torch.optim.AdamW([{'params': enc, 'lr': 1e-4}, {'params': dec, 'lr': 1e-3}], weight_decay=0.05)
steps = max(1, len(train_ids) // BS); total = steps * EPOCHS; warm = 2 * steps
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(t, total) / total)))
rng = np.random.default_rng(SEED)
def batch(ids):
    xs, ys = [], []
    for cid in rng.choice(ids, BS):
        x, y, _ = chips[cid]; i, j = rng.integers(0, 512 - CROP + 1, 2)
        x, y = norm(x[:, i:i + CROP, j:j + CROP]), y[i:i + CROP, j:j + CROP]
        k = rng.integers(4); x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
        if rng.random() < 0.5: x, y = x[:, :, ::-1], y[:, ::-1]
        xs.append(x.copy()); ys.append(y.copy())
    return torch.from_numpy(np.stack(xs)).contiguous(memory_format=torch.channels_last), torch.from_numpy(np.stack(ys))
def loss_fn(logit, y):
    m = y >= 0; lg, t = logit[m], y[m].float()
    p = torch.sigmoid(lg); dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return F.binary_cross_entropy_with_logits(lg, t) + dice
def predict(cid, bf16=True):
    x, y, ots = chips[cid]
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        p = torch.sigmoid(net(torch.from_numpy(norm(x))[None].contiguous(memory_format=torch.channels_last)).float())[0].numpy()
    m = y >= 0
    return p[m], (y[m] == 1).astype(np.int8), (ots[m] == 1).astype(np.int8)
def pooled_iou(ids):
    tp = fp = fn = 0
    for cid in ids:
        p, y, _ = predict(cid); a, b, c = counts(y, (p >= 0.5).astype(np.int8)); tp += a; fp += b; fn += c
    return tp / max(tp + fp + fn, 1)
best, best_state, c0, log, t = -1, None, time.process_time(), [], 0
for ep in range(EPOCHS):
    net.train()
    for _ in range(steps):
        xb, yb = batch(train_ids)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logit = net(xb)
        loss = loss_fn(logit.float(), yb); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); t += 1
    if ((ep + 1) % VEVERY == 0 and ep + 1 >= VFROM) or ep == EPOCHS - 1:
        net.eval(); v = pooled_iou(valid_ids); log.append(dict(epoch=ep, loss=float(loss.detach()), valid_iou=v))
        if v > best: best, best_state = v, {k: w.clone() for k, w in net.state_dict().items()}
        print(f'{MODEL} seed {SEED} epoch {ep} loss {float(loss.detach()):.3f} valid IoU {v:.3f}', flush=True)
train_cpu = time.process_time() - c0
net.load_state_dict(best_state); net.eval()
test_ids = [c for c in splits['test'] if country(c) == EXCL] if EXCL else splits['test']
rows = []; cal = []; c1 = time.process_time()
EDGES = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0000001])   # water-probability bins for calibration
for split, ids in [('test', test_ids), ('bolivia', bol_test)]:
    for cid in ids:
        p, y, o = predict(cid, bf16=False)
        if len(y) == 0: continue
        b_ = np.digitize(p, EDGES[1:-1])
        for k in range(len(EDGES) - 1):
            m = b_ == k
            cal.append(dict(seed=SEED, split=split, chip=cid, country=country(cid), lo=EDGES[k], hi=min(EDGES[k + 1], 1.0),
                            n=int(m.sum()), water=int(y[m].sum()), pmean=float(p[m].mean()) if m.any() else np.nan))
        pred = (p >= 0.5).astype(np.int8); keep = np.abs(p - 0.5) >= 0.2
        tp, fp, fn = counts(y, pred); ktp, kfp, kfn = counts(y, pred, keep); otp, ofp, ofn = counts(y, o)
        rows.append(dict(seed=SEED, split=split, chip=cid, country=country(cid), n=len(y), tp=tp, fp=fp, fn=fn,
                         keep_frac=float(keep.mean()), ktp=ktp, kfp=kfp, kfn=kfn, otp=otp, ofp=ofp, ofn=ofn))
tag = f"{MODEL}_s{SEED}" + (f"_loco_{EXCL}" if EXCL else '') + (f"_bfold{BFOLD}" if BFOLD >= 0 else '')
pd.DataFrame(rows).to_csv(os.path.join(OUT, tag + '_chips.csv'), index=False)
pd.DataFrame(cal).to_csv(os.path.join(OUT, tag + '_calib.csv'), index=False)   # labelled pixels and water pixels per probability bin
torch.save(net.state_dict(), os.path.join(OUT, tag + '_weights.pt'))
json.dump(dict(model=MODEL, train_cpu_s=train_cpu, predict_cpu_s=time.process_time() - c1, best_valid_iou=best, epochs=EPOCHS,
               n_params=sum(p.numel() for p in net.parameters()), log=log), open(os.path.join(OUT, tag + '_meta.json'), 'w'), indent=1)
print('done', tag, 'best valid', round(best, 3), 'train cpu s', round(train_cpu), flush=True)
