# PLUMB

**P**ose-graph registration with **L**ong-range edges, **U**nlimited-angle search and **M**ulti-section groupwise **B**-spline refinement.

PLUMB registers large serial histology stacks — hundreds of H&E sections placed on slides at arbitrary rotations, with tears, fragments and the occasional blank section — by a jointly solved pose graph instead of a sequential chain, whose drift accumulates over hundreds of sections. Every pairwise transform is estimated over the full 360° rotation range with no chain initialization, edges between distant sections close loops, inconsistent edges are down-weighted by an annealed robust loss during the solve, a span-wise translation bias of the long-range edges is estimated against the adjacent chain and removed where the edges of a span agree in direction, and all poses are solved jointly in a rotation-first pose graph. Each section is then refined groupwise against the average of its neighbours by a diffeomorphic deformation estimated at native resolution on the GPU, applied to the original image exactly once.

<p align="center"><img src="docs/architecture.png" alt="PLUMB architecture: serial sections -> 360° global edges -> rotation-first pose graph -> groupwise diffeomorphic refinement -> aligned 3D volume" width="100%"></p>

## Quick start

```bash
pip install -r requirements.txt
bash run.sh                      # demo: 12 public mouse-liver sections, whole CPU pipeline in ~5 min on 8 cores
bash run.sh <section_dir> <N>    # your own sections
bash run.sh <section_dir> <N> --gpu   # with the native-resolution GPU stage (PyTorch + CUDA)
```

`run.sh` is the one-click pipeline: pairwise registration → long-range edges → held-out edges + pose graph → groupwise refinement → (optional GPU stage) → export → landmark error (if landmark images are present). Every stage is skipped when its output already exists, so the script can simply be re-run after an interruption; `bash run.sh --help` lists the options (`--workers`, `--size`, `--ks`, `--clean`, …). Python 3.10+; the GPU stage needs PyTorch built with CUDA, everything else runs on the CPU. `openslide` is only needed for `.svs` input, and `VALIS`, `DeeperHistReg`, `itk-elastix` and `ANTsPy` only for the baselines.

The demo data (`demo/liver_demo/`, 5 MB) are sections 20–31 of the public mouse-liver stack of Kartasalo et al., 2018, with the images of the four laser holes burned through the block (the benchmark's landmark ground truth). The run ends with the landmark error; see `demo/README.md`.

## Input format

A directory with one section per index, numbered consecutively from 1:

```
sec_0001_gray.png     8-bit gray image (any size; the pipeline works on a 1536-px canvas, the GPU stage at native resolution)
sec_0001_tissue.png   tissue mask, 255 = tissue
sec_0001_hole.png     optional, holes / tears inside the tissue (255)
sec_0001_frag.png     optional, secondary fragments to be masked out (see scripts/prep_fragments.py)
meta.json             optional, {"mpp": <pixel size of the input in µm>} (used only for the landmark evaluation)
```

Section preparation helpers for common sources: `scripts/server_prep_pancreas.py` (`.svs` directories), `scripts/extract_brainA_v2.py` / `scripts/extract_brainB_v3.py` (Olympus `.vsi`/`.ets` slide scanners), `scripts/prep_fragments.py` (fragment masking, blank-section detection), `scripts/kartasalo_prep.py` (the public benchmark's TIFFs).

## Pipeline

| Stage | What it does | Script |
|---|---|---|
| 1. Pairwise registration | rotation candidates from tissue overlap and blurred NCC over 360°, multi-candidate refinement by NCC sweep + mutual information | `scripts/run_pairs.py` |
| 2. Long-range edges | the same search for sections 2–32 apart, independent of any chain; no pre-solve screening (a triangle-consistency screen was evaluated and rejected, `scripts/analysis/diag_screen_check.py`) | `scripts/run_pose.py edges` |
| 3. Rotation-first pose graph | span-wise translation-bias check of the long-range edges (the median offset between each span's edges and the adjacent chain is subtracted when the offsets of that span agree in direction; held-out edges are left untouched); rotations from cycle residuals under an annealed Cauchy loss, then scale and translation; held-out edges for validation | `scripts/calibrate_edges.py`, `scripts/run_pose.py solve`, `scripts/diag_pose_val.py` |
| 4. Groupwise refinement | Mattes-MI B-spline at 1536 px (CPU) | `scripts/run_refine.py` |
| 5. Native-resolution refinement | B-spline stationary-velocity-field increments with scaling-and-squaring, fold-free acceptance, on the GPU | `scripts/run_refine_gpu.py` |
| 6. Export | all increments composed in the coordinate domain, one resampling of the original image | `scripts/export_stack.py`, `scripts/export_hr_local.py`, `scripts/export_3d_deliverables.py` |

For large stacks on a cluster, `scripts/run_fresh.sh <dir> <N>` runs stages 1–4 and the export with per-stage logs, `scripts/run_hires_gpu.sh` the 64/48/24-px GPU block, `scripts/run_hires_fine.sh` the fine-grid 48/24/16-px block that is PLUMB's final stage, and `scripts/run_hires_vsal.sh` the optional vessel-weighted variant of that block with the 3D vessel-continuity evaluation, and `slurm/vreg_job.sh` wraps any command as a Slurm job (`sbatch --cpus-per-task=32 slurm/vreg_job.sh bash scripts/run_fresh.sh data/stack 392`; add `--partition=gpu --gres=gpu:2` for the GPU stage). Per-pair work runs in one-shot subprocesses: on a many-core machine use `--workers <cores> --threads 1`.

## Evaluation and baselines

```bash
python scripts/run_vessel_eval.py --help               # lumen Dice, 3D vessel tracks, jitter / residual of track centrelines
python scripts/eval_sota_unified.py --name <method> --stack-dir <dir> --ref-export <ref export> --out eval.json
python scripts/run_sota_bench.py --help                # VALIS / DeeperHistReg / itk-elastix / ANTs SyN / CODA (re-implemented, scripts/vreg/coda_reg.py)
bash scripts/run_coda_bench.sh <bench dir> 16          # CODA re-implementation: self-test + registration + unified metrics
```

## Analysis

`scripts/analysis/` holds the analyses of the paper (see its README): the known-answer benchmark (`synth_make.py`, `synth_eval.py`, `summarize_synth.py`), the method-independent global-consistency audit (`audit_consistency.py`, `summarize_consistency.py`), folding and sharpness audits (`audit_fold_dhr.py`, `eval_elastix_jacobian.py`, `build_assets.py`), pose-graph diagnostics (edge families, residuals, held-out validation), ablation comparisons and section/vessel QC. `scripts/experiments/` keeps the Slurm driver scripts of every experiment as run on our cluster.

## Public landmark benchmark

`scripts/kartasalo_*.py` are the tools for the 3D histology reconstruction benchmark of Kartasalo et al. (Bioinformatics 2018): mouse liver with four laser holes through the block (47 sections) and mouse prostate with annotated point pairs (260 sections).

```bash
# sections + landmark images (two annotators) from the released TIFFs and fiducial files
python scripts/kartasalo_prep.py --src <Data_to_IDA dir> --set liver --out data/kartasalo_liver --observer 1
python scripts/kartasalo_prep.py --src <Data_to_IDA dir> --set liver --out data/kartasalo_liver --observer 2
# full pipeline + CODA baseline + landmark export + landmark errors
SRC=<Data_to_IDA dir> bash scripts/run_kartasalo.sh liver 47
SRC=<Data_to_IDA dir> bash scripts/run_kartasalo_valis.sh liver 47     # VALIS and the itk-elastix chain
SRC=<Data_to_IDA dir> bash scripts/run_kartasalo_hires.sh liver 47     # native-resolution GPU stage
```

`scripts/kartasalo_eval.py` computes the accumulated target registration error of the liver holes and the pairwise target registration error of the prostate points; `scripts/zip_partial_extract.py` streams the entries out of the (nested zip64) archive, and `slurm/fairdata_dl_n.sh` / `slurm/fairdata_launch.sh` help downloading it from Fairdata (one 59 GB file, no resume support). The data is distributed by its authors; see the original publication for the terms of use.

## Tests

Synthetic ground-truth tests (no data needed):

```bash
python scripts/test_posegraph_synth.py      # pose graph with wrong adjacent edges and random rotations
python scripts/test_solver_edgecases.py     # degenerate graphs (edges removed, isolated nodes)
python scripts/test_gpu_elastic_synth.py    # GPU diffeomorphic refinement on a synthetic deformation (needs torch)
python scripts/test_coda_reg.py --fast      # CODA re-implementation
```

## Repository layout

```
run.sh                one-click pipeline (demo by default)
scripts/              all Python code: vreg/ (core library), command-line entry points, benchmark tools, tests,
                      and the bash pipeline scripts (scripts/run_fresh.sh, run_hires_*.sh, run_kartasalo*.sh, …)
  scripts/analysis/    analyses of the paper (known-answer benchmark, consistency / folding / sharpness audits, QC)
  scripts/experiments/ Slurm drivers of the paper's experiments, kept as the record of how each table was computed
slurm/                Slurm wrappers
demo/                 demo data (12 public liver sections + landmark images) and meta.json
docs/                 architecture figure
```

## Data

The demo sections come from the supplementary data of Kartasalo et al., *Comparative analysis of tissue reconstruction algorithms for 3D histology*, Bioinformatics 34(17):3013–3021, 2018 (mouse liver, H&E, 5 µm; sections 20–31, downsampled to 1536 px, with the laser-hole landmark images of annotator 1). The human pancreas and mouse brain stacks used in the paper are not public.

## License and citation

Released under the MIT license (see `LICENSE`).

If you use PLUMB, please cite: *PLUMB: Drift-Resistant Registration of Large Serial Histology Stacks by 360° Global Pose Graphs and Groupwise Diffeomorphic Refinement* (manuscript under review), and Kartasalo et al. 2018 for the benchmark data.
