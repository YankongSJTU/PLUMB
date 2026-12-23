# Experiment drivers

Bash scripts that produced the experiments of the paper on our cluster (Slurm); they are kept as the exact record of how
each table was computed. Directory names (`pancreas`, `brainA`, `brainB/sections_v5`, `sota_bench/<name>`, `vessel_eval/<name>`,
`synth/<name>`) refer to the pipeline layout under the working directory, and the `sbatch` lines in the headers assume the Slurm
partition names of our cluster; adapt them to your environment. The generic pipeline lives in `scripts/run_fresh.sh`,
`scripts/run_hires_*.sh`, `scripts/run_sota_*.sh` and `scripts/run_kartasalo*.sh`.

| Script | Purpose |
|---|---|
| `run_brainA_g_refine.sh` | Brain A: groupwise refinement and export from the global-pose solution |
| `run_brainA_g_solve.sh` | Brain A: 360° global long-range edges + rotation-first solve with held-out validation |
| `run_brainA_val_chain.sh` | Brain A: held-out validation of chain-initialized vs global long-range edges |
| `run_brainB_cluster.sh` | Brain B: full chain on a fresh machine (v3 sections -> v4 -> v5 -> run_fresh) |
| `run_brainB_pilot_global.sh` | Brain B pilot: 360° global edges on the v3 pairs with the rotation-first solver |
| `run_brainB_v3.sh` | Brain B v3 main sequence: pairs -> long-range edges -> pose graph -> groupwise |
| `run_brainB_v4_prep.sh` | Brain B (torn stack, not in the paper): main-block extraction, fragment masking, adjacent pairs |
| `run_brainB_v4_solve_eval.sh` | Brain B v4: solve + held-out validation + pose-only QC |
| `run_brainB_v5.sh` | Brain B v5: v4 + blank-section bridging |
| `run_coda_synth.sh` | CODA baseline (two scales) on the known-answer perturbed stacks + synth_eval |
| `run_exp_b1_final.sh` | Experiment B1a on all stacks: bending 0.30 -> 0.04, 32 -> 16 -> 12 px SVF from stack_hr_vsal |
| `run_exp_b1b_resume.sh` | Experiment B1b (8-px SVF, pancreas): resume the second pass, export and evaluate |
| `run_exp_b_pancreas.sh` | Experiment B: looser bending weight and finer control spacing on the pancreas |
| `run_kartasalo_lm_redo.sh` | Public benchmark: redo only the landmark chain (prep -> landmark export -> evaluation) |
| `run_kartasalo_prostate52.sh` | Public benchmark: prostate subset (52 sections recovered from a partial download) |
| `run_kartasalo_prostate_full.sh` | Public benchmark: full prostate stack after the complete download (extract -> pipeline -> hires/VALIS jobs) |
| `run_kartasalo_test3.sh` | Public benchmark: 3-section smoke test (prep -> run_fresh -> landmark export) |
| `run_mesh_test.sh` | MI B-spline mesh-spacing comparison |
| `run_pancreas_g.sh` | Pancreas: global long-range edges + rotation-first solve, compared with the chain-initialized solution |
| `run_pancreas_g_refine.sh` | Pancreas: groupwise refinement and export from the global-pose solution |
| `run_paper_t2.sh` | Table 2: pose-graph 2x2 ablation (chain-initialized vs 360° long-range edges x linear vs rotation-first solver) on all stacks |
| `run_paper_t3_elastic.sh` | Table 3: native-resolution elastic ablations (control spacing, vessel weighting, with/without SVF integration) |
| `run_pose_brainA_local.sh` | Brain A: long-range edges -> pose graph -> held-out validation (local machine) |
| `run_pose_brainA_ncc.sh` | Brain A: same with the NCC-peak coarse alignment (pairs_ncc) |
| `run_pose_brainB.sh` | Brain B: long-range edges -> pose graph -> stack QC -> groupwise (resume) |
| `run_server_pancreas.sh` | Pancreas: full run on the GPU server with the final pipeline |
| `run_vessel_ablation.sh` | 80/20 held-out vessel ablation: explicit centreline anchoring vs pure LNCC from the same start (pancreas) |
| `run_vsal_ablation.sh` | Vessel-saliency-weighted LNCC and control-spacing ablation of the final GPU block (pancreas + brainA 170-222) |
