# The Missing Diagonal in Local Stein Risk Calibration

This repository reproduces a controlled image denoising experiment. Reflecting a noise field flips a diagonal covariance contrast while preserving all separable DCT coefficient powers. The code measures how much that missing scalar changes a local SURE-LET fit.

**Start with [the measurements](results/README.md)** to inspect the numbers without downloading any images. The [condition means](results/conditions.csv), [paired intervals](results/paired.csv) and [exploratory tests](results/extensions.csv) are plain CSV files.

## What the experiment found

| SD | Even | Even + robust fourth difference | Joint | Known local covariance |
|---:|---:|---:|---:|---:|
| 15 | 27.973 | 29.268 | 28.403 | 29.296 |
| 25 | 23.989 | 25.900 | 25.493 | 25.915 |
| 50 | 18.432 | 21.213 | 21.119 | 21.216 |

Mean PSNR in dB on 104 center crops with synthetic Gaussian noise correlated by 0.4 along one diagonal, averaged over both orientations and three seeds. All methods know the marginal noise scale. Even and the fourth-difference repair also know the true symmetric part of the local correlations. Joint estimates both diagonal moments assuming zero horizontal and vertical correlations. The improvement concerns calibration of the same local feature family. It does not establish performance on camera noise.

The full-covariance SURE objective penalty has a closed form. Its numerical check and the observed clean-reference MSE difference are separate measurements. At SD 25 the two have an image-level Pearson correlation of 0.996. A displacement of two pixels along a diagonal breaks the fourth-difference estimate. Axial filtering removes this particular interference but has a different failure at displacement (2,1).

## Reproduce

The reference run used Python 3.13.5 on an Apple silicon CPU. Use Python 3.11 to 3.13 with Git, curl and the pinned dependencies. Run from this directory. A GPU, credentials and model training are unnecessary.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python summarize.py
~~~

The last command checks both archived files and rebuilds summary tables in regenerated/. To regenerate all per-image measurements, use these commands.

~~~bash
python fetch_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmark.py --quick --out regenerated/smoke.csv
python benchmark.py --workers 2
python followup.py --workers 2
python summarize.py --input regenerated --out regenerated
python figures.py --data data --input regenerated
~~~

The figures are regenerated locally. The figure script also accepts the archived results by default. To supply an existing dataset tree, pass the same --data PATH to the fetch, benchmark, followup and figure commands. The fetch command checks existing files before downloading missing ones. If raw GitHub access is unavailable, use a sparse checkout and the testsets directory as PATH.

~~~bash
git clone --filter=blob:none --sparse https://github.com/cszn/FFDNet.git source-data
git -C source-data checkout e787f46df2f374ff3591186706229cb9a0591fea
git -C source-data sparse-checkout set testsets/BSD68 testsets/Set12 testsets/Kodak24 testsets/McMaster
python fetch_data.py --data source-data/testsets
~~~

### Protocol

- The [FFDNet testsets](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets) supply BSD68, Set12, the 500 by 500 Kodak24 copies and McMaster. The manifests list upstream Git blob IDs in the exact seed order. No benchmark image is redistributed here.
- Images are converted to 8-bit grayscale using Pillow and center cropped to 256 by 256. Synthetic noise and outputs remain floating point and unclipped. Metrics use the valid 254 by 254 interior and a peak of 255.
- The three seeds are 17, 37 and 73. Both noise orientations share a field. The three main scales share standardized noise. All methods in each row see the same observation. The independent calibration tile uses separate innovations. Only the evaluation and within-family least-squares oracle access clean pixels after corruption.
- The analysis uses paired image means, 10,000 bootstrap draws and seed 2026. The first three datasets make up the original analysis. The axial test adds McMaster and an oblique lag after inspecting the original second-lag failure. Fusion and the combined-lag stress test are exploratory.
- Reproduction across libraries can vary slightly with floating point operations. Review the checks in test_directional.py and summarize.py before comparing rounded values.

### Code map

- directional.py implements covariance summaries, contrast estimates, features and normal equations.
- benchmark.py generates noise, runs the main experiment and measures actual errors.
- followup.py uses a separate direct pixel reconstruction and tests longer lags.
- summarize.py checks agreement on the overlapping observations, then rebuilds tables.
- figures.py renders the plots and example crops locally.

The project used the [ARIS Codex workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/f1ade124c5f2b6a30263701a1a3181f17b132f01/skills/skills-codex) for study design, evidence checks and writing. Background includes [SURE-LET](https://bigwww.epfl.ch/publications/blu0702.html), [The Noise Clinic](https://doi.org/10.5201/ipol.2015.125) and [directional transform ambiguity](https://www.lfb.rwth-aachen.de/bibtexupload/pdf/AAC00a.pdf).
