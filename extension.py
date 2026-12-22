"""Run a controlled asymmetry sweep on 15 new sprites. No original test images reused."""
import csv
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from experiment import COLORS, SEEDS, STEPS, N, mirror, split, encode, psnr

FAMILIES = ('Moth','Rocket','Crab','Jelly','Owl')
LEVELS = (0,4,8,16,32)
METHODS = ('Plain','Soft','Hard')
PENALTY = 0.25


def design(family, variant):
    """Draw a symmetric 16 x 16 target, varying silhouette, eyes and ornamentation."""
    y,x = np.indices((16,16))
    d = np.minimum(x,15-x)
    r = 7-d
    a = np.zeros_like(x)
    v = variant
    if family == 'Moth':
        a[(r<=6)&(y>=2+r%3)&(y<=13-r%4)] = 2
        a[((r-4)**2+(y-6)**2<=4+v)|((r-3)**2+(y-10)**2<=2+v)] = 3
        a[(r==0)&(y>=3)&(y<=13)] = 4
        a[(r+y==4)&(y<=3)] = 1
        a[(r==4)&(y==6+v)] = 1
    elif family == 'Rocket':
        a[(y>=1)&(y<=11)&(r<=np.minimum(y//2,2+v))] = 4
        a[(y<5)&(a>0)] = 1
        a[(r<=1)&(abs(y-6)<=1)] = 2
        a[(r>=3+v)&(r<=y-5)&(y<=12)] = 3
        a[(r<=1)&(y>=12)&(y<=14-r)] = 1
    elif family == 'Crab':
        a[(r<=4)&(y>=6)&(y<=10)] = 1
        a[(r>=4)&(r<=6)&(y>=3)&(y<=7)&((y>=5)|(r!=5))] = 3
        a[(r==1+v)&(y>=4)&(y<=6)] = 4
        a[(r==1+v)&(y==5)] = 2
        a[(r>=2)&(y>9)&(y<=12+v)&((r+y)%3==0)] = 2
        a[(r<2)&(y==9)] = 4
    elif family == 'Jelly':
        a[(r*r+(y-7)**2<=23+6*v)&(y<=8)] = 3
        a[(r<=5)&(y>8)&(y<15-r%3)&((r+y//2+v)%2==0)] = 2
        a[(r==1+v)&(abs(y-6)<=1)] = 4
        a[(r<2)&(y==8)] = 1
    elif family == 'Owl':
        a[(r*r+(y-8)**2<=34+v*3)|((r>=3)&(r<=5)&(y>=2)&(y<=7))] = 2
        a[((r-2)**2+(y-6)**2<=4+v)] = 4
        a[(r==2)&(y==6)] = 0
        a[(r==0)&(y==8)] = 1
        a[(r<=3)&(y>=10)&(y<13)&((r+y+v)%3==0)] = 3
        a[(r==2)&(y==14)] = 1
    else:
        raise ValueError(family)
    assert np.array_equal(a,a[:,::-1])
    return a


def targets(family, v):
    """Nested edits. Recolor only foreground cells and keep the silhouette fixed."""
    a = design(family,v)
    rng = np.random.default_rng(700+3*FAMILIES.index(family)+v)
    cells = rng.permutation(np.flatnonzero((a>0)&(np.indices(a.shape)[1]>=8)))
    assert len(cells)>=max(LEVELS)
    palette = np.array(list(COLORS.values()),dtype=np.float32)/255
    for k in LEVELS:
        b = a.copy()
        b.flat[cells[:k]] = 1+a.flat[cells[:k]]%4
        assert (b != b[:,::-1]).sum() == 2*k
        yield k, torch.from_numpy(palette[b].repeat(3,0).repeat(3,1).reshape(-1,3))


def train(y, method, seed, parts):
    tr,va,te = parts
    x = encode(seed,1,method=='Hard')
    torch.manual_seed(seed+200)
    net = nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),
                        nn.Linear(64,3),nn.Sigmoid())
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    a,b = x[tr],y[tr]
    if method=='Soft':
        a = torch.cat((a,x[mirror[tr]]))
    best = float('inf')
    curve = []
    for step in range(1,STEPS+1):
        p = net(a)
        loss = (p[:len(tr)]-b).square().mean()
        if method=='Soft':
            left,right = p.chunk(2)
            loss = loss + PENALTY*(left-right).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%25==0:
            with torch.no_grad():
                err = (net(x)-y).square().mean(1)
                val = float(err[va].mean())
                curve.append((step,float(err[tr].mean()),val))
                if val < best:
                    best,saved,chosen = val,step,err
    mask = y.ne(y[mirror]).any(1)[te]
    test = chosen[te]
    local = float(test[mask].mean()) if mask.any() else ''
    return (saved,psnr(best),psnr(test.mean()),float(test.mean()),local), curve, chosen


def run(folder, shard):
    folder.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    with (folder/f'scores{shard}.csv').open('w',newline='') as f, (folder/f'curves{shard}.csv').open('w',newline='') as g:
        scores,curves = csv.writer(f),csv.writer(g)
        scores.writerow('design edits seed method step val_db test_db mse local_mse'.split())
        curves.writerow('design edits seed method step train_mse val_mse'.split())
        for family in FAMILIES:
            maps = {}
            for k,y in targets(family,shard):
                for seed in SEEDS:
                    parts = split(seed,False)
                    for m in METHODS:
                        metrics,curve,err = train(y,m,seed,parts)
                        key = [family+str(shard),k,seed,m]
                        scores.writerow(key+list(metrics))
                        curves.writerows(key+list(row) for row in curve)
                        if seed==11 and k in (0,16):
                            maps[f'{k}{m}'] = err.reshape(N,N).numpy()
                            maps[f'{k}target'] = y.reshape(N,N,3).numpy()
                            maps['test'] = parts[2].numpy()
            np.savez_compressed(folder/f'{family}{shard}.npz',**maps)
            f.flush()
            g.flush()
            print(family,shard,round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for v in ([int(sys.argv[2])] if len(sys.argv)>2 else range(3)):
        run(Path(sys.argv[1] if len(sys.argv)>1 else 'results/extension'),v)
