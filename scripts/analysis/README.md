# Analysis scripts

Scripts used for the quantitative analyses of the paper. They read the outputs of the pipeline (`pairs_*`, `stack_*`,
`export_*` under a section directory) and of the baselines (`sota_bench/<name>/...`) and write JSON/JSONL summaries to
`analysis/assets/` (relative to the working directory). They assume the directory layout produced by `scripts/run_fresh.sh`
and `scripts/run_kartasalo*.sh`; paths are given on the command line where possible.

| Script | Purpose |
|---|---|
| `audit_consistency.py` | 全局一致性审计 (方法无关): 对每种方法的输出栈, 取跨度 d=12 / 24 的切片对 (k, k+d), 用与管线同一套 |
| `audit_fold_dhr.py` | 折叠审计 (DeeperHistReg Non-Rigid, 与 Table 1B 的 dhr_gw 完全相同的输入): 对每个数据集均匀抽样切片, |
| `build_assets.py` | 论文素材构建 (在 A800 集群 ~/vesselreg 下用 venv python 运行, 纯 CPU): |
| `check_poses_diff.py` | 比较两个 poses.npz (同一数据集先后两次位姿图求解): 每片绝对旋转差 / 画布中心位置差. |
| `diag_adj_rot.py` | 相邻对旋转角分布 (切片是否随机摆放): 直方图 + 每 20 片一段的 /rot/ 中位. 用法: python -I scripts/analysis/diag_adj_rot.py <pairs_dir> |
| `diag_blank.py` | 空白/近空白切片普查: tissue 像素数, 大核开运算后的面积 (细线如笔画的圈会被开掉), 灰度均值. |
| `diag_duplicates.py` | 重复扫描检测: 对齐栈里相邻对的精细尺度 NCC (blur 1), 按片号奇偶分组. |
| `diag_edge_bias.py` | 诊断: 在已知真值实验里, 管线的长程边测量 rot(M_ij) 相对真值相对旋转的偏差是否随跨度 (j - i) 系统变化. |
| `diag_edge_families.py` | 两族长程边 (链初值 ±45° 局部扫描 vs 360° 全局搜索) 在同一批片对上的对比: 旋转差 / 各自记录的 NCC / |
| `diag_edges_log.py` | 长程边日志统计: 每个跨度 k 的最终 NCC 分布 / 候选名次 / 局部扫描触边比例. |
| `diag_hires_compare.py` | 高分辨率 (3072) 弹性精化多方案同口径对比: |
| `diag_mesh.py` | MI BSpline 网格粗细 vs 单对增益 / 形变幅度 / 相邻对弹性场一致性. |
| `diag_pair_rot_check.py` | 相邻片 "大角度相对旋转是真的吗" 检查: 对若干片对, 比较组织内 NCC (blur 8) 在 |
| `diag_pairs_montage.py` | 相邻片叠图蒙太奇 (raw vs 对齐后): 每行一对 (i, i+1) = [raw i / raw i+1 / raw 叠图 / 对齐叠图]. |
| `diag_pairs_segments.py` | 片对质量按段 (每 seg 片) 汇总: ncc 中位 / <0.4 的对数 / lowconf 数 / 大旋转对数. 用法: python -I scripts/analysis/diag_pairs_segments.py <pairs_dir> [seg=20] |
| `diag_pairs_summary.py` | 片对质量摘要 / 两套片对对比: ncc 分布, lowconf 数, fallback 分布; 给两个目录时逐对比较 (Δncc, Δrot). |
| `diag_pose_adj_rot.py` | 位姿图解里相邻片的相对旋转分布 (/Δrot/): 切片若本来同向, 这里应几乎全是小角度; 大角度成段出现 = 那一段的解可疑. |
| `diag_pose_check.py` | 位姿图的留出验证: 用求解时没用过的跨度 (ks, 链初值 + 局部扫描 + MI 精化) 作为 "真值边", |
| `diag_pose_montage.py` | 位姿图目检: 若干片的 raw vs 位姿图仿射对齐 (缩略图), 上排 raw 下排 aligned. |
| `diag_pose_resid.py` | 逐类残差: 对一个位姿图解, 把每条边的残差拆成 角度残差 (θ_i−θ_j−rot(M_ij)) 和 中心点位移残差 |
| `diag_pose_vs_global.py` | 位姿图解 vs 直接全局配准: 对若干远距片对 (i,j) 做 360° 全局搜索对齐 (不依赖位姿), 比较其旋转/平移与 |
| `diag_sagittal_zoom.py` | 矢状面局部放大 (原始 vs 对齐, 上下排): 取工作画布的第 x 列, 沿 z 取 [z0,z1) 的片, y 取 [y0,y1), 放大 scale 倍. |
| `diag_secs_montage.py` | 原始切片蒙太奇: 每片缩到 px 宽, 一行 cols 片, 标签 = 片号 (+plan.csv 里的 slide). |
| `diag_sota_montage.py` | SOTA 结果目检蒙太奇: 每行一个方法目录, 列 = [切片 s / 切片 s+1 / 两者灰度差 ×3 (错位处出现双轮廓)]. |
| `diag_vessel_detect.py` | 在三个数据集的 export_hr_2048 代表性切片上抽检血管截面检测器 (vreg/vessel_track.py), |
| `eval_elastix_jacobian.py` | 测量 itk-elastix BSpline (grid_sp=48, 2-pass groupwise, 与 Table 1B 完全一致) 的真实 Jacobian 行列式与折叠率. |
| `run_paper_pose_ablation.py` | 论文 Table 2: 全局位姿图 2×2 因子分解 + 纯链基线统一评测脚本. |
| `summarize_consistency.py` | 汇总全局一致性审计 (analysis/assets/consistency/<ds>_<method>.jsonl → consistency_summary.json). |
| `summarize_sota_tables.py` | 汇总三数据集全部 SOTA 对比 (Table 1A 端到端全栈 + Table 1B 同位姿单挑弹性引擎) 为 Markdown 与 JSON. |
| `summarize_synth.py` | 已知真值实验的误差汇总 (本地): 读 analysis/assets/synth_eval/<ds>_<method>.jsonl 里每片的配准矩阵 Q_i |
| `synth_eval.py` | 已知真值实验的评测 v2 (集群 CPU). |
| `synth_make.py` | 已知真值实验 (known-answer benchmark) 的输入生成 (集群 CPU): |

Main groups:

- **Known-answer benchmark**: `synth_make.py` perturbs a registered stack with random rotations, scales, shifts and a smooth
  elastic field; `synth_eval.py` re-registers every method's output to its ideal output and reports rotation / position
  errors; `summarize_synth.py` aggregates the JSONL files; `diag_edge_bias.py` tests the long-range edge estimator for a
  span-dependent rotation bias.
- **Global consistency audit** (method-independent): `audit_consistency.py` re-registers sections 12 and 24 apart inside
  every method's output; `summarize_consistency.py` aggregates the results.
- **Folding / sharpness audits**: `audit_fold_dhr.py` (DeeperHistReg), `eval_elastix_jacobian.py` (itk-elastix),
  `build_assets.py` (sharpness, long-range NCC, reslices per stage).
- **Pose-graph diagnostics**: `diag_pose_val.py` (in `scripts/`, used by `run.sh`), `diag_edge_families.py`, `diag_pose_vs_global.py`,
  `diag_pose_resid.py`, `diag_pair_rot_check.py`, `diag_pose_adj_rot.py`, `diag_adj_rot.py`, `diag_edges_log.py`, `check_poses_diff.py`.
- **Ablation comparisons**: `run_paper_pose_ablation.py` (pose-graph 2x2 ablation), `diag_hires_compare.py` (native-resolution
  refinement variants), `summarize_sota_tables.py` (all baselines, all stacks).
- **Section / vessel QC**: `diag_blank.py`, `diag_duplicates.py`, `diag_vessel_detect.py`, `diag_pairs_summary.py`, `diag_pairs_segments.py`
  and the montage renderers `diag_pairs_montage.py`, `diag_pose_montage.py`, `diag_secs_montage.py`, `diag_sota_montage.py`, `diag_sagittal_zoom.py`.
