# Credits and scope

## Data

Cite Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales, *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. [Dataset and terms](https://scrollprize.org/data) · [Open data browser](https://vesuvius-challenge-open-data.s3.amazonaws.com/index.html) · [ScrollPrize ink_9um labels](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) · [Model and data recipe](https://huggingface.co/scrollprize/ink_9um).

The public scans, renderings, mesh construction, annotation transfer and ink judgements belong to the credited investigators and Vesuvius Challenge community. Use each source under its own terms. The Vesuvius Challenge data default is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless the asset states otherwise. Check the source before commercial use. No permission beyond the applicable terms is granted.

The data-derived figures `coverage.png` and `lookup.png` and the public-data window lists `main.training.csv` and `main.validation.csv` are supplied under CC BY-NC 4.0. The lists contain computed training bounds and reproductions of validation bounds derived from public annotations by the credited discovery rules. The first figure displays cropped binary support and computed reachability, with new categorical colours and text. The second plots measured counts and label agreement. Neither shows inferred text. The JSON manifests identify the source files and computed counts. No annotation arrays, mesh, CT chunks, pretrained weights or third-party applications are bundled. The MIT grant covers the original software and its original documentation, excluding the figures, exported data lists, third-party data and marks.

## Methods and software

* [Villa](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db) supplies the patch and segment interface, comparison workflow, [default discovery rule](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection/data/patch_finding_default.py) and [sampling policy](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection/training/samplers.py). The small stand-alone demonstration implements compatible discovery for this one configuration. The optional sampling comparison uses a trusted local Villa checkout.
* [Physical overlap checker, PR 3026](https://github.com/ScrollPrize/villa/pull/3026), [within-surface hold-out analysis](https://github.com/khj1222/vesuvius-challenge/blob/main/docs/17_holdout_audit.md) and [ink9um-dense](https://github.com/DomRusso2/ink9um-dense) are important precedents. Proximity checks, spatial exclusion, greedy coverage algorithms and paired randomisation are established techniques. The contribution combines a pooled-cell bound on registered meshes with the repair of real Villa crop lists and a paired sampling option.
* NumPy, SciPy, tifffile, Zarr, Numcodecs, Requests and Pillow are installed separately. NumPy and SciPy distributions include third-party notices. The optional sampler check needs PyTorch and Villa. No dependency licenses are replaced or superseded.
* The submitter initiated the project and directed its goals. OpenAI Codex performed most of the technical and scientific work. Codex selected the approach, designed the method and controls, implemented the software, ran the experiments, analysed the results and drafted the documentation. A separate AI-assisted Linux check of the earlier release identified the need for optional proxy settings. It supplied the VSG_NETWORK_ENV convention. This implementation also checks routing on redirects. The Linux check was a technical rerun. No external human peer review or endorsement is claimed.

## Villa license

The following notice is retained for compatibility work based on [Villa's source](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/LICENSE).

```text
MIT License

Copyright (c) 2024 Vesuvius Challenge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
