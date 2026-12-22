# Alien Repair
Can a coordinate network restore missing pixels without erasing a wink?

See [the research paper](AlienRepair.pdf) for images, the bandwidth sweep and failure analysis. The code recreates a small image regression experiment inspired by [Tancik et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html). The extension maps horizontal positions to their absolute distance from the center. This makes both sides share a prediction.

![Bug reconstruction from left to right, observed pixels, Fourier, folded Fourier and target](results/preview.png)

From left to right, the observed pixels, ordinary Fourier repair, folded Fourier repair and original sprite. Folding improves PSNR by 2.48 dB on symmetric sprites with random masks. On winking sprites under the same masks, local error at asymmetric pixels nearly triples.

## Reproduce

Run from the repository root with Python 3.13. Training runs offline after package installation. The archived run used Python 3.13.5 on an Apple M4 with PyTorch set to one CPU thread. Full training took about 41 seconds after import. No GPU or credentials are required.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python experiment.py rerun
python verify.py results rerun
```

The last command compares all 510 evaluations and 126 example arrays with an absolute tolerance of 1e-6 and relative tolerance of 1e-7. Two local runs matched. Other hardware or library versions can shift checkpoint selection. Compare the summaries if exact reproduction fails. Running experiment.py without an argument replaces the saved results. For a fresh summary use python analysis.py after regenerating results.

## Build the paper

Install [Tectonic](https://tectonic-typesetting.github.io/) separately and run `python report.py` from this directory. Tectonic may download TeX packages and fonts on first use. The script populates AlienRepair.tex with tables and figures in a temporary directory, then writes AlienRepair.pdf and results/preview.png. The PDF uses saved results for figures and tables. Its prose describes the archived run and needs review if the experiment changes.

## Study design

- experiment.py defines three original 16-by-16 sprites, upscaled by nearest replication to 48-by-48. Each has a symmetric and a winking version. No external assets, data or pretrained models are used.
- Each fit sees a single sprite. Seeds 11, 22, 33, 44 and 55 shuffle individual pixels or reflection pairs into 576 training, 288 validation and 1,440 test locations. Seeds plus 100 draw Fourier directions. Seeds plus 200 initialize networks. Conditions reuse splits and initializations.
- Raw repeats the two coordinates 32 times. Fourier uses 32 Gaussian projections with both sine and cosine. Fold imposes reflection symmetry before the Fourier transform. Unsuffixed Fourier and Fold use scale 4. Suffixes 1 and 12 denote alternative scales. Scale 12 runs only on symmetric random masks. FoldRaw isolates folding. NN and FoldNN use Euclidean nearest-neighbor color with training-order tie breaking.
- Each MLP has widths 64, 64, 64, 3 including the input. It uses two ReLUs, a sigmoid, Adam with default betas and learning rate 0.003, and 500 full-batch RGB MSE steps. The lowest validation MSE every 25 steps picks the checkpoint.
- analysis.py checks PSNR against MSE and computes paired differences. The two-digit condition is wink followed by paired mask, with 1 meaning present. Each score averages images within each seed before computing mean and sample standard deviation. The follow-up selector chooses Fold1 only when its validation PSNR exceeds Fourier1.

## Inspect the outputs

[Scores](results/scores.csv) include the selected step (zero for lookup), train, validation and test PSNR, test MSE, MSE where reflected target colors differ, and MSE with or without a visible twin. Empty fields denote empty subsets. Exact zero MSE is capped at 120 dB for display. [Summary](results/summary.txt) contains the grouped statistics. Hidden pixels include both validation and test locations in illustrations. Only test locations enter test scores.

To view the first seed's Bug reconstruction, run this in Python from the repository root.

```python
import numpy as np
from PIL import Image

images = np.load("results/examples.npz")
row = np.concatenate([images["Bug10" + key] for key in
                      ("Input", "Fourier1", "Fold1", "Target")], axis=1)
Image.fromarray((255 * row).round().astype("uint8")).resize(
    (960, 240), Image.Resampling.NEAREST
).save("wink.png")
```

## Related research

See also [Rahaman et al., ICML 2019](https://proceedings.mlr.press/v97/rahaman19a.html) for spectral bias.
