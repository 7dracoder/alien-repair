"""Fit a fresh coordinate network to each sprite, never sharing weights across images."""
import csv
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

N = 48
SEEDS = (11, 22, 33, 44, 55)
STEPS = 500
# Half-sprites on an 8 x 16 grid. Expand each logical pixel to 3 x 3.
ART = {
    'Bug': """
........
..a.....
...a....
..bbbbbb
.bcccccc
.bccbbcc
abcbwwbc
abcbwwbc
.bccbbcc
..bccccc
...bbbbb
..aa..a.
.aaa..aa
........
........
........""",
    'Bot': """
........
.......a
.......b
..bbbbbb
.bcccccc
abcbwwbc
abcbwwbc
.bcccccc
..bbbbbb
...acccc
..bacbaa
..bacccc
...bbbbb
....cc..
...bbb..
........""",
    'Ray': """
........
........
.......b
......bc
..a..bcc
..a.bccw
.abbbccc
abcccccc
.bcbwwbc
..bccccb
...abbbb
...a..c.
..a..c..
....c...
........
........"""
}
COLORS = dict(zip('.abcw', [[14,19,46],[255,106,86],[82,88,202],[56,221,193],[255,245,190]]))


def sprite(name, wink):
    half = np.array([[COLORS[c] for c in line] for line in ART[name].strip().splitlines()])
    full = np.concatenate([half, half[:, ::-1]], axis=1)
    if wink:
        # Close the right eye and add a one-sided vertical signal stripe.
        row = dict(Bug=6, Bot=5, Ray=8)[name]
        full[row-1:row+2, 9:13] = COLORS['c']
        full[row+1, 9:13] = COLORS['a']
        full[row-4:row-1, 10:12] = COLORS['a']
    return torch.tensor(full.repeat(3, 0).repeat(3, 1), dtype=torch.float32).reshape(-1,3)/255


grid = torch.arange(N*N).reshape(N,N)
mirror = grid.flip(1).flatten()
xy = torch.stack([grid % N, grid // N], -1).reshape(-1,2).float()/(N-1) - .5


def split(seed, paired):
    """Matched counts. Paired masks remove both members of a reflection pair together."""
    units = grid[:, :N//2].flatten() if paired else grid.flatten()
    perm = units[torch.randperm(len(units), generator=torch.Generator().manual_seed(seed))]
    parts = torch.split(perm, [len(units)*k//8 for k in (2,1,5)])
    if paired:
        parts = tuple(torch.cat([p, mirror[p]]) for p in parts)
    assert torch.cat(parts).unique().numel() == N*N
    return parts


def encode(seed, sigma, fold):
    coords = xy.clone()
    if fold:
        coords[:,0] = (grid.flatten() % N - (N-1)/2).abs()/(N-1)
    if not sigma:
        # Replication preserves linear expressivity and matches parameter count.
        return coords.repeat(1,32)
    basis = torch.randn(2,32,generator=torch.Generator().manual_seed(seed+100))
    phase = coords @ basis * (2*torch.pi*sigma)
    return torch.cat([phase.sin(), phase.cos()],1)


def psnr(err):
    return -10*np.log10(max(float(err),1e-12))


def fit(x, y, parts, seed):
    train, val, _ = parts
    torch.manual_seed(seed+200)
    net = nn.Sequential(nn.Linear(64,64), nn.ReLU(), nn.Linear(64,64), nn.ReLU(),
                        nn.Linear(64,3), nn.Sigmoid())
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    a,b = x[train],y[train]
    best = float('inf')
    for step in range(1, STEPS+1):
        loss = (net(a)-b).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0:
            with torch.no_grad():
                error = float((net(x[val])-y[val]).square().mean())
                if error < best:
                    best, saved, pred = error, step, net(x)
    return pred, saved


def nearest(y, train, fold):
    # Prefer an observed pixel itself, then the closest observed folded coordinate.
    x = xy.clone()
    if fold:
        x[:,0] = encode(0,0,True)[:,0]
    dist = torch.cdist(x, x[train], compute_mode='donot_use_mm_for_euclid_dist')
    out = y[train[dist.argmin(1)]]
    out[train] = y[train]
    return out


def run(directory):
    start = time.monotonic()
    directory.mkdir(exist_ok=True)
    examples = {}
    with (directory/'scores.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('scene wink paired seed method step train_db val_db test_db mse asymmetric_mse seen_mse unseen_mse'.split())
        for seed in SEEDS:
            for name in ART:
                for wink, paired in [(0,0),(1,0),(0,1),(1,1)]:
                    y = sprite(name,wink)
                    parts = split(seed,paired)
                    tr,va,te = parts
                    assert [len(p) for p in parts] == [576,288,1440]
                    changed = (y != y[mirror]).any(1)
                    seen = torch.isin(mirror[te],tr)
                    assert bool(seen.any()) != bool(paired)
                    assert bool(changed.any()) == bool(wink)
                    key = f'{name}{wink}{paired}'
                    if seed == SEEDS[0]:
                        masked = torch.full_like(y,.38)
                        masked[tr] = y[tr]
                        examples[key+'Input'] = masked.numpy().reshape(N,N,3)
                        examples[key+'Target'] = y.numpy().reshape(N,N,3)
                    methods = [('Raw',0,False),('Fourier',4,False),('Fold',4,True),
                               ('FoldRaw',0,True),('Fourier1',1,False),('Fold1',1,True),
                               ('NN',None,False),('FoldNN',None,True)]
                    if not wink and not paired:
                        methods += [(m+str(s),s,m=='Fold') for m in ['Fourier','Fold'] for s in [12]]
                    for m,s,h in methods:
                        if s is None:
                            pred,step = nearest(y,tr,h),0
                        else:
                            x = encode(seed,s,h)
                            if h:
                                assert torch.equal(x,x[mirror])
                            pred,step = fit(x,y,parts,seed)
                        err = (pred-y).square().mean(1)
                        def avg(indices):
                            return float(err[indices].mean()) if len(indices) else ''
                        writer.writerow([name,wink,paired,seed,m,step,*[psnr(avg(i)) for i in parts],
                                         avg(te),avg(te[changed[te]]),avg(te[seen]),avg(te[~seen])])
                        if seed == SEEDS[0]:
                            restored = pred.clone()
                            restored[tr] = y[tr]
                            examples[f'{name}{wink}{paired}{m}'] = restored.numpy().reshape(N,N,3)
                    f.flush()
            print(seed, round(time.monotonic()-start,2),flush=True)
    np.savez_compressed(directory/'examples.npz', **examples)


if __name__ == '__main__':
    import sys
    torch.set_num_threads(1)
    run(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
