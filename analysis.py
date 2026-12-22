"""Paired summaries use the seed as a block, averaging the three fixed sprites first."""
import csv
from pathlib import Path
import numpy as np

root = Path('results')
data = {}
for file in ('scores',):
    with (root/(file+'.csv')).open() as f:
        for r in csv.DictReader(f):
            key = r['wink']+r['paired'],r['method'],int(r['seed']),r['scene']
            assert key not in data
            assert abs(-10*np.log10(float(r['mse']))-float(r['test_db']))<1e-6
            data[key] = r


def values(cond, method, field='test_db'):
    return np.array([[float(data[cond,method,s,n][field]) for n in ('Bug','Bot','Ray')]
                     for s in (11,22,33,44,55)])


def stats(v):
    return f'{v.mean():.2f} ± {v.mean(1).std(ddof=1):.2f}'


if __name__ == '__main__':
    assert len(data)==510
    for c in ('00','01','10','11'):
        print('Condition',c)
        print('method | test dB ± SD | train dB | val dB | MSE | unseen MSE',
              '| seen MSE' if c[1]=='0' else '', '| asymmetric MSE' if c[0]=='1' else '')
        for m in ('Raw','FoldRaw','NN','FoldNN','Fourier1','Fold1','Fourier','Fold','Fourier12','Fold12'):
            if (c,m,11,'Bug') not in data:
                continue
            print(m, stats(values(c,m)),*[round(values(c,m,k).mean(),5) for k in
                  ['train_db','val_db','mse','unseen_mse']+(['seen_mse'] if c[1]=='0' else [])+(['asymmetric_mse'] if c[0]=='1' else [])])
        print('paired methods | gain ± SD | wins | gains by Bug, Bot, Ray')
        for a,b in [('Fourier1','Raw'),('Fold','Fourier'),('Fold1','Fourier1'),('Fold1','FoldNN')]:
            d=values(c,a)-values(c,b)
            print(a,b,stats(d),int((d>0).sum()),d.mean(0).round(2))


def adaptive(c):
    choose = values(c,'Fold1','val_db') > values(c,'Fourier1','val_db')
    return choose, np.where(choose,values(c,'Fold1'),values(c,'Fourier1'))


if __name__ == '__main__':
    print('selector condition | fold count | test dB ± SD | gain ± SD')
    for c in ['00','01','10','11']:
        choose,score = adaptive(c)
        print(c, choose.sum(),stats(score),stats(score-values(c,'Fourier1')))
