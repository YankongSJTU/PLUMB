# Demo data

`liver_demo/` holds twelve consecutive sections (20–31) of the public mouse-liver stack of
Kartasalo et al., *Comparative analysis of tissue reconstruction algorithms for 3D histology*,
Bioinformatics 34(17):3013–3021, 2018 (H&E, 5 µm apart, four laser holes burned through the block).
The sections were released as supplementary data of the paper and are redistributed here downsampled
to 1536 px (longest side) with the tissue and hole masks; see the original publication for the terms of use.

| File | Content |
|---|---|
| `sec_XXXX_gray.png` | gray section image (1536 px canvas, about 6.4 µm/px) |
| `sec_XXXX_tissue.png` | tissue mask |
| `sec_XXXX_hole.png` | holes / tears inside the tissue |
| `lm_1/sec_XXXX_gray.png` | landmark image: the four laser holes of annotator 1 as gray-coded discs (levels 35 / 60 / 85 / 110) |
| `lm_1/sec_XXXX_tissue.png` | the same tissue mask (so that the landmark image is placed exactly like the section) |

The landmark images are processed by the pipeline together with the sections (same sampling grid) and the
discs are recovered by gray level in the output; `scripts/kartasalo_eval.py atre_gray` then reports the
in-plane distance of each hole to its own straight line through the stack. On the 2048-px export canvas one
pixel is 4.7734 µm.

Run from the repository root: `bash run.sh` (or `bash demo/run_demo.sh 8`).
