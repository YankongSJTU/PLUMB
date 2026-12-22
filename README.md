# PLUMB

**P**ose-graph registration with **L**ong-range edges, **U**nlimited-angle search and **M**ulti-section groupwise **B**-spline refinement.

PLUMB registers large serial histology stacks — hundreds of H&E sections placed on slides at arbitrary rotations, with tears, fragments and the occasional blank section — without the drift of sequential pipelines. Every pairwise transform is estimated over the full 360° rotation range with no chain initialization, edges between distant sections close loops, inconsistent edges are screened by triangle consistency, and all poses are solved jointly in a rotation-first pose graph. Each section is then refined groupwise against the average of its neighbours by a diffeomorphic deformation estimated at native resolution on the GPU, applied to the original image exactly once.

<!-- docs/architecture.png is inserted here once the figure is finalized -->

## Pipeline

| Stage | What it does | Script |
|---|---|---|
| 1. Section preparation | one gray image + tissue mask per section on a common canvas; fragment masking, blank-section detection | `server_prep_pancreas.py`, `extract_brainA_v2.py`, `extract_brainB_v3.py`, `prep_fragments.py`, `benchmark/kartasalo_prep.py` |
| 2. Full-rotation pairwise registration | rotation candidates from tissue overlap and blurred NCC, multi-candidate refinement by NCC sweep + mutual information | `run_pairs.py` |
| 3. Long-range edges | the same search for sections 2–32 apart, independent of any chain; triangle-consistency screening | `run_pose.py edges` |
| 4. Rotation-first pose graph | rotations solved from cycle residuals under an annealed Cauchy loss, then scale and translation; held-out edges for validation | `run_pose.py solve`, `scripts/diag_pose_val.py` |
| 5. Groupwise refinement | Mattes-MI B-spline at 1536 px (CPU), then B-spline stationary-velocity-field increments at native resolution (GPU), fold-free acceptance | `run_refine.py`, `run_refine_gpu.py` |
| 6. Export | all increments composed in the coordinate domain, one resampling of the original image | `export_stack.py`, `export_hr_local.py`, `export_3d_deliverables.py` |

Evaluation: 3D vessel continuity (`run_vessel_eval.py`), unified image/overlap metrics (`eval_sota_unified.py`), published baselines and a Python re-implementation of CODA (`run_sota_bench.py`, `vreg/coda_reg.py`), landmark errors on a public benchmark (`benchmark/`).

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+. The GPU stage needs PyTorch built with CUDA; everything else runs on the CPU. `openslide` is only needed for reading `.svs` files in `server_prep_pancreas.py`; `VALIS`, `DeeperHistReg`, `itk-elastix` and `ANTsPy` are only needed for the baselines in `run_sota_bench.py`.

## Quick start: demo

Twelve consecutive public mouse-liver sections (sections 20–31 of the benchmark of Kartasalo et al., 2018; 1536 px, about 5 MB) are included in `demo/liver_demo/`. The demo runs the whole CPU pipeline end to end in about 10 minutes on 8 cores:

```bash
bash demo/run_demo.sh 8
```

It registers the adjacent pairs, builds long-range edges (2, 4 and 8 apart) and held-out edges (6 apart), solves the pose graph, validates it on the held-out edges, runs two groupwise passes, exports the aligned stack at 2048 px, and reports the error of the four laser holes that were burned through the block (the landmark ground truth of the benchmark). Outputs go to `demo/liver_demo/export_2048/`, `demo/liver_demo/pairs_g_lr/poses.npz` and `demo/liver_demo/stack_gw/grids/`.

## Input format

A directory with one section per index, numbered consecutively from 1:

```
sec_0001_gray.png     8-bit gray image (any size; the pipeline works on a 1536-px canvas, the GPU stage at native resolution)
sec_0001_tissue.png   tissue mask, 255 = tissue
sec_0001_hole.png     optional, holes/tears inside the tissue (255)
sec_0001_frag.png     optional, secondary fragments to be masked out (see prep_fragments.py)
```

## Full pipeline

```bash
# stages 2–5 (CPU) + 2048-px export; W = number of worker processes
W=32 bash scripts/run_fresh.sh <section_dir> <N>

# native-resolution GPU refinement (two rounds) and its export
W=16 bash scripts/run_hires_gpu.sh <section_dir> 1 <N>

# optional: vessel-weighted final block (two more rounds at 16-px control spacing) + 3D vessel-continuity evaluation
W=16 bash scripts/run_hires_vsal.sh <section_dir> 1 <N> vessel_eval/<name>

# native-resolution full-colour export from the original whole-slide files (dataset-specific example)
python export_hr_local.py --dataset <name> --packed <packed_grids.npz> --gray-dir <section_dir> --svs-dir <svs dir> --out <export dir> --size 4096

# 3D deliverables: RGB volume (BigTIFF), gray NIfTI, vessel labels, centrelines (VTK), tube mesh (OBJ)
python export_3d_deliverables.py --help
```

`scripts/run_fresh.sh` skips every step whose output already exists, so it can be resumed. On a Slurm cluster, `slurm/vreg_job.sh` wraps any of these commands (`sbatch --cpus-per-task=32 slurm/vreg_job.sh bash scripts/run_fresh.sh data/stack 392`; add `--partition=gpu --gres=gpu:2` for the GPU stage).

Per-pair work is dispatched to one-shot subprocesses (`--workers` processes, `--threads 1` each); on a many-core machine use `--workers <cores> --threads 1`.

## Public landmark benchmark

`benchmark/` contains the tooling for the 3D histology reconstruction benchmark of Kartasalo et al. (Bioinformatics 2018): mouse liver with four laser holes through the block (47 sections) and mouse prostate with annotated point pairs (260 sections).

```bash
# prepare sections and landmark images (two annotators) from the released TIFFs and fiducial files
python benchmark/kartasalo_prep.py --src <Data_to_IDA dir> --set liver --out data/kartasalo_liver --observer 1
python benchmark/kartasalo_prep.py --src <Data_to_IDA dir> --set liver --out data/kartasalo_liver --observer 2
# full pipeline + CODA baseline + landmark export + evaluation
SRC=<Data_to_IDA dir> bash scripts/run_kartasalo.sh liver 47
# landmark errors of other methods
SRC=<Data_to_IDA dir> bash scripts/run_kartasalo_valis.sh liver 47      # VALIS and itk-elastix chain
SRC=<Data_to_IDA dir> bash scripts/run_kartasalo_hires.sh liver 47      # native-resolution GPU stage
```

`benchmark/kartasalo_eval.py` computes the accumulated target registration error of the liver holes and the pairwise target registration error of the prostate points. `benchmark/zip_partial_extract.py` streams the entries out of the (nested zip64) archive, and `slurm/fairdata_dl_n.sh` / `slurm/fairdata_launch.sh` are helpers for downloading it from Fairdata (the archive is a single 59 GB file without resume support). The benchmark data is distributed by its authors; see the original publication for the terms of use.

## Baselines and evaluation

```bash
python run_sota_bench.py --help            # VALIS / DeeperHistReg / itk-elastix / ANTs SyN / CODA (re-implemented)
bash scripts/run_coda_bench.sh <bench dir> 16   # CODA re-implementation + self-test + unified metrics
python eval_sota_unified.py --name <method> --stack-dir <dir> --ref-export <ref export> --out eval.json
python run_vessel_eval.py --help           # lumen Dice, 3D vessel tracks, jitter/residual of track centrelines
```

## Tests

Synthetic ground-truth tests for the main components (no data needed):

```bash
python -I tests/test_posegraph_synth.py          # pose graph with wrong adjacent edges (random rotations)
python -I tests/test_solver_edgecases.py         # degenerate graphs (all edges removed, isolated nodes)
python -I tests/test_gpu_elastic_synth.py        # GPU diffeomorphic refinement on a synthetic deformation (needs torch)
python -I tests/test_coda_reg.py                 # CODA re-implementation (requires vreg.coda_reg)
```

## Repository layout

```
vreg/                 core library: coarse alignment, pose graph, elastic models, GPU SVF refinement,
                      stack composition, vessel tracking, CODA re-implementation, I/O helpers
run_*.py, export_*.py command-line entry points
benchmark/            public landmark benchmark tooling
scripts/              pipeline scripts (run_fresh.sh, GPU stages, baselines) and evaluation helpers
slurm/                Slurm wrappers
tests/                synthetic tests
demo/                 demo data and demo script
docs/                 architecture figure
```

## Data

The demo sections come from the supplementary data of Kartasalo et al., *Comparative analysis of tissue reconstruction algorithms for 3D histology*, Bioinformatics 34(17):3013–3021, 2018 (mouse liver, H&E, 5 µm; sections 20–31, downsampled to 1536 px, with the laser-hole landmark images of annotator 1). The human pancreas and mouse brain stacks used in the paper are not public.

## License and citation

Released under the MIT license (see `LICENSE`).

If you use PLUMB, please cite: *PLUMB: Drift-Free Registration of Large Serial Histology Stacks by 360° Global Pose Graphs and Groupwise Diffeomorphic Refinement* (manuscript under review), and Kartasalo et al. 2018 for the benchmark data.
