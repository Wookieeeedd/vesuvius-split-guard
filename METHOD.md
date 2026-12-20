# Measurements and limits

## What counts as a conflict?

This is a pre-training intervention. We protect a set of held-out labelled locations from all in-frame pixels of the raw training patches. A training input includes unsupervised context. Deleting a target from the loss alone cannot enforce this separation.

The test uses the Vesuvius Challenge aligned 21-plane annotations in the public [ink_9um bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um), the accompanying registered tifxyz mesh and level-2 public surface render for each case. Each scan below has one held-out surface. The command `python demo.py --case all --fetch --check` uses all 16 compatible surfaces from these scans.

|Scroll|Scan ID|Held-out surface|Validation labels|Training lists|
|---|---|---|---:|---:|
|PHerc. 139|20260102150214|pherc0139-w016|178,146|9|
|PHerc. 814|20260309142202|pherc0814-46527|161,051|1|
|PHerc. 1667|20251217075048|pherc1667-w029|382,353|6|

Use the exact mapping in [cases.json](cases.json). A label case name need not match a segment suffix. For example, 139 w016 uses segment 20250108000004-w029_2025010827. The public 29-representation training recipe also has five native representations from another scan and eight Paris 4 charts. They are outside this comparison. We made no cross-scan registration assumptions or guarantees for a full training run.

### How to verify the two lists

The [training table](main.training.csv) contains every matched window. Each surface contributes its rows in the adapter's output order. For each row, `retained` means the same surface and coordinates occur in the filtered list. `replacement` means that window is new relative to filtering. The four lists together retain 2,478 and replace 365. The [validation table](main.validation.csv) contains only original validation windows. Its order follows discovery within each validation surface. Both files follow the demo's main case order. Each row represents one window before sampling. The files omit all 12 auxiliary cases.

Run `python main_lists.py` to check the packaged files. Separate tests recalculate each ordered digest from the six little-endian 32-bit coordinates per row, compared with [expected.json](expected.json). Run `python demo.py --case main --fetch --check --ct` to regenerate the two tables from public inputs. The exporter checks both against the pinned SHA-256 digests before writing either one. Alternative grids and context settings do not use this export.

The [Villa loader](main_lists.py) also checks the decoded binary centre planes of the training, validation and ink masks. [The manifest](main_masks.json) gives the shape, SHA-256 of C-order Boolean bytes and the source scroll, surface and scan. These checks happen when binding the precomputed split to Villa. Ink labels never guide selection. Verification does not establish that the caller supplied the right CT volumes.

In the local Windows integration check the pinned Villa InkDataset read all 2,843 training and 1,050 validation windows through its flat loader. The check used public CT blocks for the exact windows, pooled planes 13 through 96 in groups of four and used the centred 17-plane crop. Augmentation and normalisation were disabled for value comparison. Every CT tensor, ink mask and supervision mask matched the corresponding reference slice including out-of-frame padding. The loaded patches also matched fresh discovery for validation and fresh repair for training. This checks data delivery. It is separate from the accuracy experiment.

### Why use physical coordinates?

Run `python correspondence.py --fetch` for the w028/w029 case. A separate [manifest](near.json) covers the 30 CT chunks for this control. Of the 382,353 w029 validation points, 77,997 have a w028 training annotation within four source voxels in 3D. The full w028 mask has 844,786 supervised positions. The cutoff is sensitive to rounding. Single-precision interpolation counts 78,001. Use double precision for the published result.

The CT check uses 17 pooled planes in their original order. Subtract the 9 × 9 spatial mean on each plane to reduce the effect of a common tissue edge. Omit a pair if any of the two neighbourhoods contains a zero anywhere. This leaves 77,594 pairs in 44 spatial blocks, with 76,892 distinct partners. None of their complete 17-value profiles are byte-identical.

|Partners|Raw CT correlation|Local residual correlation|Residual with reversed depth|Positive label Dice|
|---|---:|---:|---:|---:|
|Nearest on projected surface|0.9241|0.8075|0.0556|0.8914|
|Rotate partner list halfway in each block|0.2828|0.0016|0.0043|0.6761|
|Median of 99 local shuffles|0.3415|0.0011|0.0001|0.6998|

The 64 × 64 blocks are defined on w029. Shuffling within them preserves broad local prevalence. Maximum shuffled residual correlation was 0.0041. See `correspondence.csv` for every draw, seed 20261220. Shared annotation sources, clustered samples, mesh errors and the prior choice of surfaces limit interpretation. These comparisons show why the overlap deserves attention. They cannot establish which minibatches a published model saw or how much a validation score changed.

## Algorithm

1. Read the actual binary supervision and validation masks from channel 10. Only these support masks and the meshes influence selection. The demo reads the positive ink labels after choosing the lists. The standalone discovery routine reproduces the occupied 32-pixel cells, forward-extending 128-pixel boxes and zero minimum ink-coverage threshold for these disjoint masks. Some original boxes extend beyond the image. Only the in-frame region can contain real observations. Every proposed new window must fit in the frame.
2. Use 20 source pixels per mesh step. Each level-2 pixel spans the source sample centres from 4u to 4u+3 on each axis. Bilinearly interpolate its centre at 4u+1.5. Bound the 3D displacement from this centre by the maximum over its four corners. This works here because 4 divides 20. The rectangle stays within one interpolation cell, and every bilinear value is in the convex hull of those corners.
3. Reject an input position when its centre distance from any protected point is at most 80 source voxels plus both displacement bounds, with 10⁻⁷ numerical slack. A tree accelerates the search. Check additional neighbours when a farther centre with a larger bound could still intersect. Unknown training positions exclude any containing crop. An unknown protected position stops the calculation.
4. Keep accepted original crops. On the remaining uncovered supervision, find valid starts using integral images. Select the square that covers the most previously unreached positions. Resolve ties by row, then column. Update only intersecting candidates. Stop when no gain remains or the number of additions reaches the number rejected. The reported ceiling ignores the window budget. This is a greedy construction without a global optimality claim.
5. For each proposal retire one redundant original, starting with the smallest supervised count then box coordinates. Retire a window only if every one of its supervised positions still occurs at least once. Stop if no such exchange exists. Validation objects remain unchanged. Preserve all originals of the protected list with the separate add policy if the extra cost is acceptable.

**Scope of the 80-voxel buffer.** This is a specified distance between mapped surface cells, about 192 µm at the original 2.399 µm pitch. It is of the order of the combined two half-depths for the flat windows. It does not certify complete 3D separation of all source rays, CT interpolation kernels, mesh registration errors or augmented examples. It does not identify a winding. Nearby different sheets can be excluded. The default does not exclude every unlabelled position seen by a validation crop. Use the stronger context option if that is the intended split. A trusted map between the charts is essential.

## What changes?

The [current Villa discovery code at the reference revision](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection/data/patch_finding_default.py) gave 3,452 original training windows on the four selected lists. Of these, 539 came within the nominal centre cutoff. Seven more failed the cell bound and 63 additional windows had unresolved training geometry. The latter two categories are conservative exclusions. The test does not declare 609 proven duplicates.

|Four selected lists|Training crops|Distinct annotations|Distinct positives|Label occurrences|
|---|---:|---:|---:|---:|
|Original|3,452|2,987,996|830,522|40,841,176|
|Discard flagged|2,843|2,749,991|774,091|35,502,295|
|Exchange, same count|2,843|2,798,373|781,858|38,014,759|
|Keep all accepted and add|3,208|2,798,373|781,858|39,821,662|

The equal-count gain is 48,382 of 48,562 additional positions reachable with unlimited legal starts. Filtering removed 238,005 of the original 2,987,996 labelled positions. Equal-count exchange recovered 20.33% of that loss (48,382 / 238,005) and increased coverage by 1.76% relative to filtering alone (48,382 / 2,749,991). It left 189,623 positions uncovered. Counting from the exported window coordinates confirmed that every regained position had been reachable originally and no position from the filtered list was lost. Across the four within-surface unions of both protected lists, a separate check of 4,578,046 in-frame positions found no conflicts under the stated bilinear rule. There are 40,615 newly reached background positions. More label occurrences also change loss weighting. The geometry comparison does not train a network. In a separate [direct prediction check](PROBE.md), a small ridge probe did slightly worse on average. No improvement in ink detection or generalisation is established.

The [reference counts and digests](expected.json) use Villa's actual patch discovery. The digest covers the ordered array of half-open ZYX bounds as little-endian 32-bit integers. Role lists are checked separately. Comparing both output order and coverage is stronger than checking list sizes. The interface was also tested with real Villa patch objects. We first exercised individual loader definitions on 365 replacements and seven controls. We then used the pinned, unmodified Python InkDataset and compiled CPU reader for all original, discard, exchange and validation lists. Across 10,188 reads (4,546 distinct surface and box combinations), all 17-plane arrays, label and supervision values matched the independent check. This took 108.20 s including discovery, repair and comparisons, sampled peak RSS 1,591 MiB. The reader used a local sparse replica of the pinned public chunks. Augmentation and normalisation were off. No optimizer or full training loop was run.

For this Windows integration we built vc_reader locally with compatibility changes for the compiler. These involved GNU inline hints, three bit-count intrinsics and an explicit nanobind handle conversion. The optional modern Delta3D presets and CUDA reader were off. The examples use uncompressed pooled CT and the original binary annotation stores. This is not a test of all codecs or a stock Windows installation. The standalone demo needs none of these native dependencies.

An independent check used SciPy interpolation for every occupied point of each window list and separate corner calculations. Both protected lists had zero unresolved conflicts under the stated cell bound. Counts are exact for the supplied finite masks and chosen rule. They are spatially dependent, selected examples. A binomial confidence interval across pixels would be misleading.

### Which alternatives matter?

* [Whole-scroll holdout](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection/data/heldout.py) is preferable for testing generalisation. In an isolated test of Villa's partition and isolation checks, assigning 139 w016 to training and holding out the entire 814 case gave 616 training and 733 validation crops with no shared assets. Declaring w028 and w029 of 1667 as separate sides of that split was correctly refused. The published hybrid settings use within-scan validation masks. Split Guard is for that narrower setting. It refuses configurations with a whole dataset on the validation side.
* [Villa PR 3026](https://github.com/ScrollPrize/villa/pull/3026) already checks physical overlap. Its [tested revision](https://github.com/ScrollPrize/villa/tree/5c4b3950736b26760428a54d8a2437852b5e2af9) identified 182 nearby training crops on w028, matching the nominal cross-surface count, using steps of 20 and 5 source pixels. The comparison used actual 512-source-pixel training boxes, the 80-voxel cutoff and a bounding rectangle for each nonempty w029 validation chunk. Removing those flags left 63 crops with unresolved projection. We add an exclusion policy, acceptance tests and a training-list repair. The overlap observation itself has prior art.
* Removing nearby **supervised pixels only** and repeating discovery left 343 training crops within the nominal limit and 63 with unknown geometry in the four cases. Forcing all possible 128-pixel placements away via mask erosion could also change validation discovery. In these examples, 194 validation crops disappeared. Preserve the lists directly.
* Restricting new starts to a 32-pixel grid regains just 6,536 labels and zero positives. Run `python demo.py --case main --grid 32 --out grid32`. The unguarded original and the drop-only and exchange policies use the same public support, validation and physical units.
* A centre-only guard plus exchange left 371 crops that could not be certified by the cell bound. Adding four voxels of global slack still left 84 uncertified. Five extra voxels sufficed on the four selected cases. Using that simpler rule with the **same exchange** gained 47,886 labels including 7,662 positives. The variable cell bound added only another 496 and 105, respectively. Most of the gain comes from allowing relocation. Five extra voxels need not work on a different mesh.
* For stricter separation run `python demo.py --case 139 --context --out full139`, and repeat for 1667 and pherc1667-w028. Gains relative to the stricter discard list were 12,799, 44,493 and 4,727 respectively. On 814 this mode deliberately stops because 58,845 of 371,904 in-frame context locations lack valid geometry. Do not silently relax the requirement.

### Sensitivity to the reader

The default mathematical model is bilinear. Current [vc_reader tifxyz](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vc_reader/src/vc_reader/tifxyz.py) also supports bicubic Hermite interpolation and uses that by default. We do not know which interpolator made every archived render. With the optional CPU reader installed, run `python native_bound.py` after the main demo. Its [finite-sample version](native_bound.py) enlarges each original sphere where needed to enclose all 16 source pixel centres and the centre of their rectangle as returned by the reader in both modes. Keep the 80-voxel separation. There is no assurance between those bicubic samples.

|Case|Original exchanges flagged by larger spheres|Gain with larger bound|Including ink|
|---|---:|---:|---:|
|139|2|19,504|5,541|
|814|0|10,691|0|
|1667 w029|8|9,894|2,222|
|1667 w028|1|8,282|0|
|Sum|11|48,371|7,763|

The larger rule preserved the discard lists. On the original exchange lists 12 pairs of projected cells in 11 windows failed the larger sphere test. Direct enumeration of both sets of measured sites, including the full-precision bilinear corners, found no contact at 80 voxels or closer for those pairs. The smallest measured distance among them was 80.101 voxels. This is a narrow margin. The optional calculation cost 106.59 s total for four cases including checks, peak process RSS 1,470 MiB. It covers the four examples with known mesh mappings. The two versions are sensitivity checks, not independent samples.

### Additional cases and CT failures

Across the remaining 12 aligned surfaces the original 35,670 training crops had no projected centre conflicts. Ten lists stayed identical. On 139 w040 nine and on 1667 w018 ninety-six crops had unknown coordinates. Eight exchanges on w018 regained 5,797 reachable labels, including 906 positives. **Only 5,089 had a nonzero central CT value, including 679 positives.** The 708 missing positions were zero throughout all 109 original planes within otherwise nonempty source chunks. All four primary lists passed the central check. Of their 48,382 gains, 48,380 had all 17 pooled layers present. Two positives on 139 were partially sampled.

`--ct` checks new positions only, using the public level-2 render. It reads source layers [21,89), averages consecutive groups of four and rounds to even. [Villa’s 2.5D example](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vc_reader/examples/01_ink_training_25d.ipynb) also tests data presence. For an optional data-presence check before loss calculation see [valid_supervision](ct_check.py). Pass the raw, unnormalised image before augmentation and the index of the actual annotation within a jittered window. Evaluate masking separately. No CT or ink sign was used to decide the main crop placement.

### Paired sampler check

Use [place_at_retired](paired.py) to preserve all common indices when comparing the two lists with a shared seed. This can reduce random differences in short runs. It cannot change the expected coverage under uniform shuffling or guarantee more ink.

For an optional verification, install PyTorch and use a local checkout of [Villa 728f25be9a](https://github.com/ScrollPrize/villa/commit/728f25be9a086c530cfaed82836b3da0036dc1db). Run the all-case demo before this step. The script checks three modules and a configuration against their Git blob IDs and loads just those modules from your trusted checkout. It reconstructs the fixed-scroll-prior sampling of the 16 lists. No model or CT is needed.

```sh
python replay.py --src /path/to/villa/vesuvius/src --seeds 62 161
```

With 29, 2 and 22 slots for 139, 814 and 1667, respectively, and exactly 38,408 training entries, both methods had identical index sequences. The smaller 53-item batch omits Paris 4 and the five native representations. The four main lists regained 48,382 positions by 500 batches for seeds 42 and 43. At 100 batches one of the first 20 seeds lost 10,414 positives. This prompted the paired-index check. In 100 subsequent sequences the median number of drop-only labels temporarily missed fell from 38,235 to 6,565 when keeping shared indices. The standard deviation of the net change fell from 14,766 to 8,356. Median net gains were slightly smaller with aligned indices. These are sampling comparisons before training.

## Resources and provenance

The four-case selection took 22.27 seconds total on a Ryzen 5 7500X3D, three search workers, sampled peak process RSS 669 MiB. The twelve additional selections took 132.90 seconds, peak 1,895 MiB. These timings include mask and mesh reads inside selection. Download, patch discovery, separate scoring and CT checks take additional time. No GPU is required for the guard. Use 64-bit Python.

The downloader recreates sparse binary Zarr v2 arrays from pinned metadata and nonempty chunks. The source index identified all-zero chunks by a shared content hash checked against a decoded zero chunk. The stores use zero fill. The example verifies SHA-256 on all downloaded files and rejects extra chunks. It does not verify subsequent upstream edits to excluded zero chunks. Only the two main split CSVs are bundled. The source arrays, audit tables, model weights and original CT remain separate. The two lists and figures are covered separately in [NOTICE.md](NOTICE.md).
