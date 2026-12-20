# Can an ink validation score benefit from repeated CT?

**Yes, for this particular nearest-neighbour test.** On PHerc. 1667, two differently flattened inputs expose some of the same physical material. A classifier that simply looks for similar CT values can sometimes recover a nearby training patch and copy its label. This is a reason to check a split before training. The test cannot estimate any effect on a published network.

![Matched-size training banks in original and reversed depth order, and with each protection policy](lookup.png)

## Reproduce

After [the main demo](README.md) with `--case main --check --ct`, use the same environment. Allow 8 GB of available RAM. Limit your BLAS library to four threads where possible. New inputs come from the [CT manifest](probe.json).

```sh
python ct_lookup.py --fetch
python lookup_figure.py
```

Read `lookup_runs/inputs.json` for counts and `lookup_runs/audit.csv` for all 24 comparisons. The script checkpoints the best scores and bank indices in `lookup_runs/scores.npz`. Resume in a trusted, unchanged directory. Choose a new `--out` for modified code or data. The exhaustive test took 180 s on a six-core Ryzen with four BLAS threads, sampled peak process RSS 2,686 MiB, from a local cache. Near ties may depend on the platform.

## Test design

These surfaces were chosen after the [geometric comparison](METHOD.md#why-use-physical-coordinates) showed overlap. The thresholds and test below were set before any appearance-only matches were computed. The results describe one known overlap. They are not a prevalence survey.

1. Use w028 training support and the same w029 validation labels for all four lists. Use only a 9 × 9 × 17 patch wholly inside an actual crop, with every CT value present. Exclude unknown mesh centres. Take every eighth validation row and column, starting at index 4 in each axis. This gives 5,973 of 382,353 positions before checking CT. Nineteen have incomplete measurements. All 5,954 remaining queries have valid coordinates, with 1,374 positive labels.
2. Keep every eligible training position only once per list. There are 843,502 original, 690,645 drop-only and 697,831 exchanged positions. Use common random ranks, seed 20261220, to thin all three lists to 690,645. Retain the full original as a separate check. This equalises the number of examples available for lookup, in addition to the equal crop budget for the two protected alternatives.
3. For each of 17 planes subtract its mean over the 81 positions. Divide the resulting 1,377-value vector by its Euclidean length. Choose the largest dot product over the entire bank, resolving ties by training row and column. The algorithm never consults coordinates in the similarity calculation. All choices are fixed before ink signs enter scoring. Repeat after reversing the depth axis of the query only.
4. Check 3D centre distances with the registered meshes. Four original voxels are 9.596 µm. Keep the 1,204 queries with an eligible original partner within four voxels as one fixed subset, defined **before** thinning. Compare the other 4,750 separately. Predict the label of the most similar patch. Dice is twice true positives divided by the sum of true and predicted positives. Shuffle the predictions within 64 × 64 query blocks 99 times in each comparison. This preserves broad local prevalence.
5. The predeclared check required over 1% of all unprotected queries within four voxels and more than ten times the reversed count. For evidence of label transfer, Dice had to exceed all 99 shuffles both overall and in the nearby subset. Protected matches at 80 voxels or closer would indicate a failed geometry check. Both protected lists derive from the same original discovery. They have equal counts and different crops.

## What happened?

|Training bank and query|Within 4|Within 80|Dice, all|Dice, nearby|Dice, other|
|---|---:|---:|---:|---:|---:|
|Original|1,043|1,306|.4125|.8804|.2420|
|Original with reversed query|0|3|.2158|.2725|.1968|
|Drop only|0|0|.2508|.2956|.2359|
|Exchange|0|0|.2497|.2964|.2342|
|Full original, no thinning|1,085|1,312|.4157|.8824|.2450|

The unprotected matched-size lookup found a training patch within four source voxels in 17.52% of all queries. On the fixed nearby subset the procedure had 346 true positives, 46 false positives and 48 missed positives. The largest shuffled Dice there was .7201. Overall, 607 true positives, 962 false positives and 767 missed positives gave .4125 Dice against a shuffle maximum of .3568. For the other 4,750 points the .2420 Dice was below the shuffle maximum .2522. Reversing the queries reduced the four-voxel count to zero. There is no finite ratio to report against zero.

The drop and exchange policies each prevented these matches. Their low scores are consistent with loss of a shortcut. They do not prove that the remaining data are independent. Shared annotations, the 3D registration, axial orientation and training distribution also affect the scores. Spatial clustering prevents interpreting 5,954 locations as independent trials. Compare the [cross-scroll model test](PROBE.md) before considering any claim about ink recognition.

An independent implementation reassembled the CT chunks, crop interiors and mesh projections. It verified the counts on all 24 rows and repeated the full search in double precision for 64 evenly spaced queries in both orders against four banks. All 512 selected neighbours agreed, with a maximum absolute score difference below 0.00000045. The included tests check array indexing, ties, equal-size thinning, depth reversal and checkpoint resumption.
