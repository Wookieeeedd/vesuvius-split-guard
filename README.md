# Vesuvius Split Guard

**Get a replacement training list for Villa while keeping the validation windows fixed.** Split Guard removes training windows that come too close to labelled validation points on registered surfaces from the same CT scan. It then exchanges redundant windows for ones that reach more labels at the same training-window count.

On four selected lists from three Herculaneum scrolls, exchanging **365 windows recovered 48,382 of the 238,005 positions lost to filtering (20.3%)**. These included **7,767 positions labelled as ink**. Both protected policies used 2,843 training windows and the original 1,050 validation windows. No position covered by filtering alone was lost.

**The benefit is training coverage.** The exchange added 1.76% relative to the filtered baseline. In a separate [small detector test on held-out scrolls](PROBE.md), mean average precision fell from **0.2924 to 0.2887**. The test did not demonstrate better ink recognition.

## Get the complete training list

[**main.training.csv**](main.training.csv) contains **all 2,843 training windows** in order. **2,478 retained + 365 replacements = 2,843.** Use every row once when constructing the list. The last column, `origin`, identifies replacements for analysis. They are already included. There is no separate replacement-only file.

[**main.validation.csv**](main.validation.csv) contains **1,050 unchanged validation windows**. Keep it separate. The two PHerc. 1667 surfaces share a validation list on w029, included once. The two files cover the four primary training surfaces only.

|Training surface|Retained|Replacements included|Training rows|Validation rows supplied|
|---|---:|---:|---:|---:|
|PHerc. 814 46527|279|100|379|254|
|PHerc. 139 w016|298|159|457|282|
|PHerc. 1667 w029|1,248|41|1,289|514|
|PHerc. 1667 w028|653|65|718|Uses w029|
|**Sum**|**2,478**|**365**|**2,843**|**1,050**|

Run `python main_lists.py` offline to verify both files with standard Python. Use `from main_lists import read_main` and `training, validation = read_main()` for two separate lists of (surface name, bounds, origin). The CSV columns are `case,role,z0,y0,x0,z1,y1,x1,origin`. Coordinates are half-open in the original aligned 21-plane arrays at 9.596 µm. A window is identified by its surface **and** all six coordinates. The CSVs contain window locations. Supply the corresponding CT volumes and labels for training. [Load directly into Villa](README.md#use-it-with-villa).

## Try a real surface

Use a fresh 64-bit Python environment. The examples run on CPU without Villa or a GPU. Allow 4 GB of free RAM for the first example, 8 GB for the larger checks and about 1 GB of storage for the 16-list demo. Review the [public data terms](NOTICE.md). The first run downloads pinned public inputs.

```sh
python -m pip install -r requirements.txt
python -m unittest -q
python demo.py --fetch --check
```

**Fast check on PHerc. 814** · 106 files, 3.55 MB. Open `runs/814.training.csv` for the **379** repaired windows. The 254 validation windows stay fixed. All 10,691 recovered positions in this example are background.

```sh
python demo.py --case 139 --fetch --check --ct
```

**Ink-positive example on PHerc. 139** · 160 files, 74.36 MB. Open `runs/139.training.csv` for the **457** repaired windows. The 282 validation windows stay fixed. Coverage rises from 462,707 to 482,212 positions. Of the 19,505 recovered, 5,541 carry ink labels. Every recovered position has a nonzero central measurement. Two ink positions have incomplete depth support.

Each per-surface `*.training.csv` contains only the repaired list in order. The columns give the surface, role (`matched`) and half-open bounds `z0,y0,x0,z1,y1,x1`. For example, the last window on 139 is `pherc0139-w016,matched,2,5070,2118,19,5198,2246`. Use the separate [Villa adapter](README.md#use-it-with-villa) for live Patch objects. **Never train on the combined audit CSV** such as `runs/139.csv`. It includes the original list, alternative policies and validation. The JSON file records counts and ordered list digests. The main and all default runs also rebuild the two complete files under `runs/` and verify their bytes. The single-surface files repeat parts of that split. Never append them to it.

Rerun without `--fetch` to verify the local cache offline. The downloader checks the [pinned SHA-256 digests](cases.json) and stops on changed content. Use a fresh cache if validation fails. Keep this sparse example cache separate from the complete volumes used for training.

### Networks with a proxy

The default uses a direct connection. If your network requires a proxy, set `VSG_NETWORK_ENV=1` for the download process using your trusted network configuration. In PowerShell, set `$env:VSG_NETWORK_ENV = "1"` before the command and use `Remove-Item Env:VSG_NETWORK_ENV` afterwards. On Linux or macOS run `VSG_NETWORK_ENV=1 python demo.py --fetch --check`.

The option uses Requests’ proxy settings, including `HTTPS_PROXY` and `NO_PROXY`, and accepts `REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE`. Each redirect rechecks the proxy choice for the destination host. Certificate checks and file verification remain enabled. The downloader ignores automatic `.netrc` login in either mode. Keep proxy credentials out of scripts, issue reports and version control.

## What changes on real data?

|Training surface|Original windows|Windows per protected policy|Exchanges|Labels after filtering|Labels after exchange|Recovered|Of which ink|
|---|---:|---:|---:|---:|---:|---:|---:|
|PHerc. 139 w016|616|457|159|462,707|482,212|19,505|5,541|
|PHerc. 814 46527|479|379|100|406,940|417,631|10,691|0|
|PHerc. 1667 w029|1,394|1,289|41|1,188,553|1,198,456|9,903|2,226|
|PHerc. 1667 w028 against w029|963|718|65|691,791|700,074|8,283|0|
|**Sum**|**3,452**|**2,843**|**365**|**2,749,991**|**2,798,373**|**48,382**|**7,767**|

![Four public training surfaces before protection, after filtering alone, and after exchanging redundant windows](coverage.png)

Each row shows the same 256 × 256 region across policies. Tan marks unreachable labels and green marks those regained. The display selects the grid cell gaining the most training labels on each surface. The right column and table cover each full surface. Window selection uses the supervision mask and geometry before inspecting ink labels.

* The four cases were selected because earlier checks suggested overlap. The original lists covered 2,987,996 positions. **189,623 remain out of reach** after exchange. Each training pixel counts once per surface. Different surfaces can show the same material. Equal window counts still allow different exposure frequencies.
* Restricting replacements to the original 32-pixel grid regained only **6,536**, all background. The default tests every integer start. Changing the geometric bound to include measured interpolation differences yielded **48,371**, including 7,763 ink.
* Of 12 additional lists, ten were unchanged. PHerc. 139 w040 lost nine windows. On 1667 w018, 708 of 5,797 gains were empty in all 109 CT layers. These cases are separate from the headline comparison. Check CT availability before training. [Selection, controls and failures](METHOD.md).

## Use it with Villa

When testing generalisation to an unseen scroll, prefer [Villa’s whole-scroll holdout](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection/data/heldout.py). Split Guard handles a different task where training and validation masks share a registered scan. It rejects whole-dataset holdout configurations.

### Load the supplied split

Pass the four original Villa Segment objects as an iterable. The loader checks the surface IDs, scale, shape, split configuration and [exact decoded masks and labels](main_masks.json). It returns two lists of Villa Patch objects with the correct supervision masks, without repeating patch discovery. The caller must provide the matching complete image volumes. The loader cannot verify their CT content. Use a fresh split if the source version, masks, registration or validation design changes.

```python
from main_lists import load_main
from vesuvius.ink_detection.data.dataset import InkDataset

# segments contains only 814 46527, 139 w016, 1667 w029 and 1667 w028.
training, validation = load_main(segments)
assert len(training) == 2843 and len(validation) == 1050
train_ds = InkDataset(config, patches=training, do_augmentations=True)
valid_ds = InkDataset(config, patches=validation, do_augmentations=False)
```

### Repair another supported list

After [default patch discovery](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection/data/patch_finding_default.py), pass one training segment and one validation segment at a time. Supply the actual lists of Villa Patch objects and their original registered tifxyz mesh directories. Both paths can refer to the same mesh. Run this step before constructing the sampler.

```python
from villa_bridge import repair_training
from vesuvius.ink_detection.data.dataset import InkDataset

# config is Villa's InkDataConfig. The validation objects stay unchanged.
repaired, report = repair_training(training, validation, train_mesh, val_mesh)
train_ds = InkDataset(config, patches=repaired, do_augmentations=True)
valid_ds = InkDataset(config, patches=validation, do_augmentations=False)
```

When several training surfaces use one validation segment, check each training list against it and include the validation list only once. Point Villa to complete original volumes. The [adapter](villa_bridge.py) supports the aligned 9.596 µm, 21-plane layout with binary central annotations, 17 × 128 × 128 windows and label scale zero.

* `policy="drop"` keeps accepted windows. The default `policy="matched"` exchanges redundant windows at fixed count. `policy="add"` retains all accepted windows and adds views up to the number removed.
* The default checks all in-frame pixels of each training window against **labelled validation positions**, with an 80-source-voxel separation rule on mapped cells. Unmapped training locations are excluded. This does not certify every depth ray, interpolation or augmentation. A nearby different sheet can be excluded.
* `context=True` extends the check to the in-frame input context of validation crops. On 814 it stops because 58,845 such positions lack geometry. Never silently weaken the intended split. Other scans, multiple validation segments per scan, arbitrary samplers and native 3D training need separate handling.

## Why protect a split?

While comparing ink detectors, we encountered different flattened surfaces showing the same papyrus. [Villa PR 3026](https://github.com/ScrollPrize/villa/pull/3026) already checks physical overlap. Split Guard uses the mapped extent of each pooled cell to decide which windows to exclude and returns replacements to the training pipeline.

On a known overlap in PHerc. 1667, a search using only CT texture found a training neighbour within four source voxels for 1,043 of 5,954 validation queries. Filtering alone and filtering with exchange both reduced that count to zero. Reversing query depth also gave zero. **Filtering explains the separation. Exchange explains the coverage gain.** This [lookup experiment](LOOKUP.md) cannot establish how a pretrained detector used these data.

![CT lookup on one pair of surfaces with original, reversed and protected inputs](lookup.png)

## Reproduce the comparisons

```sh
python demo.py --case main --fetch --check --ct
python figure.py
python demo.py --case main --grid 32 --out grid32
python correspondence.py --fetch
python demo.py --case all --fetch --check --ct
python ct_lookup.py --fetch
python lookup_figure.py
```

The default main run also writes `runs/main.training.csv` and `runs/main.validation.csv`. To verify an existing run without repeating any CT work, use `python main_lists.py --runs runs`. The main run verifies four lists and their CT checks. The full demo verifies all 16 lists against [reference digests](expected.json), using 5,823 files (873.67 MB). The correspondence and CT lookup checks use additional CT. See [CPU detector](PROBE.md), [native reader](METHOD.md#sensitivity-to-the-reader) and [paired sampling](METHOD.md#paired-sampler-check) for optional comparisons and dependencies. This version was tested with Python 3.14.7 on Windows. The earlier 33-file version also had an AI-assisted rerun on Linux with Python 3.12.16.

## Credits and AI disclosure

The submitter initiated the project and directed its goals. OpenAI Codex performed most of the technical and scientific work. Codex selected the approach, designed the method and controls, implemented the software, ran the experiments, analysed the results and drafted the documentation. The scans, surfaces, annotations and upstream methods come from the Vesuvius Challenge community. See [credits and data rights](NOTICE.md), [methods](METHOD.md) and [the licence for original code](LICENSE).
