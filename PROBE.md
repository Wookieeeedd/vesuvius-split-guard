# Does better label coverage improve ink prediction?

**This test did not show an accuracy gain.** The exchange makes more training annotations available. A deliberately small linear detector did a little worse on average. Its AUROC is close to chance on these public masks. Do not extrapolate its direction or effect size to the pretrained hybrid detector.

After the [four-surface demo](README.md), run

```sh
python probe.py --fetch
```

This optional check needs about 2 GB for intermediate results plus up to 920 MB of public CT before cache reuse. Use 64-bit Python, allow 8 GB of free RAM and limit the BLAS library to one or two threads. The [supplementary manifest](probe.json) specifies 515 measured CT chunks and ten absent chunks. The original source returned HTTP 404 twice for each of the ten. Only source-defined zero fill is used there. The code checks the label lists and measurements, saves per-case statistics for resumption, and writes the results to `probe_runs`. Select a new `--out` after modifying code or settings.

## What was measured?

Hold out one entire scroll and fit on the other two. Keep both surfaces of 1667 together. Repeat for each of the three scrolls. A fit never sees validation labels or any training examples from its test scroll. These are familiar public datasets. The choice of charts was informed by earlier overlap measurements. One primary fold has only two training surfaces. No results of this probe determine the crop exchange.

Each crop supplies up to 128 × 128 observations. Within the nominal 17-channel training view, a feature vector contains all 17 measured intensities and their contrasts to the nonzero local means in squares of width 3, 9 and 25. Means use only the crop. Zero channels have zero contrast. Require a nonzero central measurement. Fit binary ink labels with weighted least squares on 68 training-standardised features, standard deviation floored at 0.0001, ridge penalty 0.01 relative to the mean squared error and an unpenalised intercept. The 69 raw-scale coefficients for each fit are saved in `ridge.json`. This model is for comparing lists and is too weak to use as an ink reader.

Count each labelled appearance in a training crop. As a sensitivity check, divide each contribution by that location's number of appearances. In testing, first average scores over the fixed windows at each position. On the online validation masks only validation windows contribute. For the other strata the common evaluation windows are the union of original and matched boxes. Compute step average precision (AP) at distinct scores, ROC area giving half credit for ties and interpolated false positive rate (FPR) at 80% recall. A fixed score threshold of 0.5 is a diagnostic only. Scores are uncalibrated. A one-class region has no reported AP.

## Results

The CT presence check across the four primary lists found 2,798,361 of the 2,798,373 matched labels with a nonzero centre and 2,798,216 with all 17 planes nonzero. All 12 missing central measurements are in the common region. Of 721,550 validation labels, 721,396 have a nonzero centre, including 189,344 positives. Of the 154 omitted, 152 are on 814 and two on 1667. There are 721,363 with all 17 planes nonzero. This is a signal-presence screen. It does not measure physical cracks or label reliability.

|Held-out validation|Positions used|Drop AP|Exchange AP|Drop FPR|Exchange FPR|
|---|---:|---:|---:|---:|---:|
|139|178,146|0.26181|0.26028|0.76243|0.78787|
|814|160,899|0.35525|0.36228|0.78173|0.77368|
|1667|382,351|0.26022|0.24341|0.73002|0.74739|
|Equal-scroll mean|721,396 total|0.29243|0.28866|0.75806|0.76965|

The mean AUROC changed from 0.52351 to 0.51425. With equal weight per position the mean AP changed from 0.28205 to 0.28095 and FPR from 0.76606 to 0.76706. The planned accuracy criterion required all three scrolls to improve, no higher mean FPR, and an AP gain under both weightings. It failed.

The following separate check uses training-label positions of the held-out scroll. All predictions still come from the other two scrolls. Read each pair as drop → exchange. Counts in the last column are false positives in the newly available regions at 0.5. The common and gained regions have different prevalences.

|Surface|Common AP|Gain AP|Excluded AP|Gained background count|False positives|
|---|---:|---:|---:|---:|---:|
|139 w016|.2437 → .2599|.2194 → .2226|.1128 → .1102|13,964|0 → 20|
|814 46527|.3256 → .3225|background only|background only|10,691|0 → 0|
|1667 w029|.3383 → .3551|.4515 → .3708|.4963 → .4328|7,677|2 → 205|
|1667 w028|.2917 → .3003|background only|.2830 → .2472|8,283|71 → 94|

The excluded stratum contains only positions originally reachable and absent after the exchange. No test position is independent merely because it has a distinct pixel index. Fold count, clustering, duplicated locations across training charts, training label quality and a weak model constrain these comparisons. See `coverage.csv` and `scores.csv` for denominators and all 60 comparisons. The intervention concerns coverage under a specified exclusion policy. Use a stronger detector under the applicable evaluation protocol before drawing conclusions about recognition.
