"""Compare all metrics and illustrations in two runs, ignoring row order."""
import csv
from pathlib import Path
import sys
import numpy as np


def read(folder):
    table = {}
    with (folder/'scores.csv').open() as f:
        for row in list(csv.reader(f))[1:]:
            key = tuple(row[:5])
            assert key not in table
            table[key] = [float(v) if v else np.nan for v in row[5:]]
    assert len(table)==510
    return table


if __name__ == '__main__':
    a,b = map(Path,sys.argv[1:])
    x,y = read(a),read(b)
    assert x.keys()==y.keys()
    for k in x:
        np.testing.assert_allclose(x[k],y[k],atol=1e-6,equal_nan=True)
    one,two = [np.load(d/'examples.npz') for d in (a,b)]
    assert set(one.files)==set(two.files)
    for k in one.files:
        np.testing.assert_allclose(one[k],two[k],atol=1e-6)
    print('Matched 510 evaluations and',len(one.files),'images.')
