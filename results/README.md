# Measurement files

Each CSV uses a header. The two largest files are gzip compressed and open directly with pandas.

- **runs.csv.gz** contains 5,616 rows for 104 images, nine model/scale pairs, three random seeds and two orientations.
- **followup.csv.gz** contains 6,588 rows for 122 images, nine models at SD 25, three seeds and two orientations. It repeats 4,368 base observations to compare methods on the same input. The two files cover 7,836 distinct noisy inputs in all.
- **conditions.csv** and **datasets.csv** contain means by condition and by dataset. **extensions.csv** separates the original images from the additional McMaster images. Do not interpret the mean of a signed contrast across a mirror pair as its magnitude. Use the MAE columns.
- **paired.csv** gives image-level bootstrap intervals. Gain is the mean of test minus baseline PSNR. Wins count strictly positive differences after averaging within image. The seed SD is the sample SD of three paired dataset means.
- **concordance.csv** compares the predicted change of the objective with the actual MSE change in squared gray levels. The Pearson correlation uses paired image means. Conditions with a constant zero predicted gap are omitted.

## Column guide

Dataset and image identify the source. Model and sd identify the corruption and its marginal standard deviation. Flip reflects the noise horizontally at fixed clean image. The random generator uses the seed, image manifest index and model index. For a two-tap field the model values refer to correlations, not filter amplitudes.

Method columns contain PSNR in dB. White uses zero off-center covariance. Even retains the exact reflection-symmetric lags. Full uses the true local correlations. Swap reverses the true contrast. First, mean4, med4 and sign use known even terms and change only the contrast. Joint estimates both diagonal moments and assumes zero axial correlations. Oracle fits the identical features using clean truth. Each powerN, crossN and directN column uses an independent N by N calibration tile, shared across the three methods. Linear and axes mark restricted feature sets. SSIM is recorded for five main-arm methods only. Empty cells in SSIM columns correspond to the controls where SSIM was outside the protocol.

In runs, d is half the difference of the true diagonal correlations. d1, d4, dr are estimates using first differences, fourth differences and robust fourth differences. mr estimates the diagonal mean. Sensitivity multiplies squared contrast error in the normalized objective. Error is the maximum absolute numerical discrepancy for the identity check. Gap and delta_mse compare Even to Full. Condition is the Gram matrix condition number. In followup, d_ prefixes identify estimated or reference contrasts and ax2 and ax4 denote axial prefilters. Average and median combine first, med4 and ax4.
