"""Validate the extension outputs and summarize paired effects without PyTorch."""
import csv
import sys
from pathlib import Path
import numpy as np

FAMILIES = ('Moth','Rocket','Crab','Jelly','Owl')
DESIGNS = [f+str(i) for f in FAMILIES for i in range(3)]
LEVELS = (0,4,8,16,32)
METHODS = ('Plain','Soft','Hard')
SEEDS = (11,22,33,44,55)
ROOT = Path('results/extension')


def load(folder=ROOT):
    # Axes: design, edit count, seed, model. Last axes of histories: step and metric.
    shape = (15,5,5,3)
    metrics = {field:np.full(shape,np.nan) for field in ('test_db','mse','local_mse','val_db','step')}
    histories = np.full(shape+(20,2),np.nan)
    for v in range(3):
        for prefix in ('scores','curves'):
            with (folder/f'{prefix}{v}.csv').open() as f:
                for row in csv.DictReader(f):
                    key = (DESIGNS.index(row['design']), LEVELS.index(int(row['edits'])),
                           SEEDS.index(int(row['seed'])),METHODS.index(row['method']))
                    assert key[0]%3 == v
                    if prefix=='scores':
                        assert np.isnan(metrics['test_db'][key])
                        for field,arr in metrics.items():
                            arr[key] = float(row[field] or 'nan')
                    else:
                        t = int(row['step'])//25-1
                        assert np.isnan(histories[key+(t,0)])
                        histories[key+(t,)] = (float(row['train_mse']),float(row['val_mse']))
    assert np.isfinite(histories).all() and (histories>0).all()
    for name,a in metrics.items():
        assert np.isfinite(a[:,1:] if name=='local_mse' else a).all()
    val = histories[...,1]
    np.testing.assert_array_equal(metrics['step'],25*(val.argmin(-1)+1))
    np.testing.assert_allclose(metrics['val_db'],-10*np.log10(val.min(-1)))
    np.testing.assert_allclose(metrics['test_db'],-10*np.log10(metrics['mse']))
    designs = set()
    for i,name in enumerate(DESIGNS):
        with np.load(folder/(name+'.npz')) as z:
            designs.add(z['0target'].tobytes())
            test = z['test']
            assert len(np.unique(test))==len(test)==1440
            for k in (0,16):
                target = z[f'{k}target']
                assert np.any(target!=target[:,::-1],axis=2).sum()==18*k
                for j,m in enumerate(METHODS):
                    err = z[f'{k}{m}'].ravel()[test]
                    np.testing.assert_allclose(err.mean(),metrics['mse'][i,LEVELS.index(k),0,j],rtol=1e-6)
    assert len(designs)==15
    return metrics,histories


if __name__=='__main__':
    metrics,h = load(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
    db = metrics['test_db']
    print('PSNR by method (plain, soft, hard). Differences vs plain, seed SD and design wins.')
    for j,k in enumerate(LEVELS):
        d = db[:,j]
        gain = d[:,:,1:]-d[:,:,:1]
        print(k,'means',d.mean((0,1)).round(4),'gain',gain.mean((0,1)).round(4),
              'sd',gain.mean(0).std(0,ddof=1).round(4),'wins',(gain.mean(1)>0).sum(0))
        if k:
            print('local MSE',metrics['local_mse'][:,j].mean((0,1)).round(5))
        print('mean selected step',metrics['step'][:,j].mean((0,1)).round(1))
        print('train/val MSE at step 500',h[:,j,:,:,-1].mean((0,1)).round(5).tolist())
    print('Mean gain across seeds by design (rows), edit count (columns)')
    for i in (1,2):
        print(METHODS[i],(db[...,i]-db[...,0]).mean(2).round(2))
    if len(sys.argv)>2:
        other = Path(sys.argv[2])
        repeated,traces = load(other)
        for key,values in metrics.items():
            np.testing.assert_allclose(values,repeated[key],atol=1e-6,equal_nan=True)
        np.testing.assert_allclose(h,traces,atol=1e-6)
        for design in DESIGNS:
            filename = design+'.npz'
            with np.load(Path(sys.argv[1])/filename) as a, np.load(other/filename) as b:
                assert set(a.files)==set(b.files)
                for key in a:
                    np.testing.assert_allclose(a[key],b[key],atol=1e-6)
        print('Matched 1,125 fits, 22,500 checkpoints and all archived map arrays.')
