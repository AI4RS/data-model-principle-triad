"""Single-thread CPU time per image (512 x 512 pixels) for Otsu thresholding, the U-Net and the ViT, on the same
preloaded test images (no disk reads, no scoring), in 32-bit floats as used for the test maps. Weights are random:
inference cost does not depend on their values. Usage: OMP_NUM_THREADS=1 python3 -I timing.py DATA OUT"""
import os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load_splits, read_chip
from models import UNet, ViTSeg
torch.set_num_threads(1)
D, OUT = sys.argv[1], sys.argv[2]
sp = load_splits(D); test = [read_chip(D, c)[0] for c in sp['test'][:40]]
def otsu(x):
    x = x[np.isfinite(x)]; h, e = np.histogram(x, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); w2 = w[-1] - w
    m = np.cumsum(h * c); mu1 = m / np.maximum(w, 1); mu2 = (m[-1] - m) / np.maximum(w2, 1)
    return c[np.argmax(w * w2 * (mu1 - mu2) ** 2)]
def t_otsu(s1): return s1[1] < otsu(s1[1])
unet = UNet().to(memory_format=torch.channels_last).eval(); vit = ViTSeg('S').eval()
def runner(net, cl):
    def f(s1):
        x = torch.from_numpy(np.nan_to_num(s1, nan=0.0)[None])
        if cl: x = x.contiguous(memory_format=torch.channels_last)
        with torch.no_grad(): return torch.sigmoid(net(x))[0].numpy() >= 0.5
    return f
res = dict(n_images=len(test), unet_params=sum(p.numel() for p in unet.parameters()), vit_params=sum(p.numel() for p in vit.parameters()))
for name, f in [('otsu', t_otsu), ('unet', runner(unet, True)), ('vit', runner(vit, False))]:
    f(test[0])  # warm-up
    c0 = time.process_time()
    for s1 in test: f(s1)
    res[name + '_cpu_s_per_image'] = (time.process_time() - c0) / len(test)
for m in ['unet', 'vit']: res[f'ratio_{m}_to_otsu'] = res[f'{m}_cpu_s_per_image'] / res['otsu_cpu_s_per_image']
json.dump(res, open(os.path.join(OUT, 'timing_single_thread_seg.json'), 'w'), indent=1); print(json.dumps(res, indent=1))
