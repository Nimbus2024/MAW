# 分支与代码组织

> 更新：2026-12-17

## 分支角色

| 分支 | 角色 | 起点 / 说明 |
|---|---|---|
| `main` | 稳定发布分支 | 只合并“主实验确认要用”的代码；里程碑时从 `dev` 快进/合并 |
| `dev` | 集成分支 | 所有新功能先落这里；当前 = Qwen hard-neg 4 commits + eval full-data QA + Qwen MCQ pipeline |
| `feat/baselines` | 新 baseline | NPO / SimNPO / RMU / AltPO + LLaVA/Qwen 双 backbone + 1 卡适配 |
| `feat/eval` | 测量与选点 | 逐样本似然导出、保留下限 checkpoint 选择、D_f/D_r/D_i 统计 |
| `cleanup/remove-retain-loss` | forget-only 清理 | 删除 retain KL / retain loader / RMU / AltPO / KVW 原版；`IdkDPO` 别名；未合并回 `dev` |
| `feat/method` | 我们的方法 | 样本对内约束（从 `feat/baselines` 起） |
| `explore/ai-research` | 探索线（不进主线） | `fc_probe` / `mediator_*` / `failure_analysis` / per-sample logging |
| `wip/server-mcq` | 服务器 WIP | 从服务器导入的 Qwen MCQ / hard-neg 代码；已合入 `dev` |
| `research/cross-modal-mechanism` | 历史分支 | Qwen hard-neg / DPO / listwise 的原始分支；`dev` 已包含 |
| `autoresearch` | 历史别名 | 指向 `891cf4d`；仅作历史参考，不要 push |

## 规则

1. 新功能一律从 `dev` 切 `feat/*`，完成后合回 `dev`；`main` 只在里程碑合并。
2. `dev` 是唯一集成分支；不要直接往 `main` 提交功能代码。
3. `explore/*` 只放探索性脚本和结果，不参与主实验；需要复用时 cherry-pick 到 `feat/*`。
4. 服务器上的实验代码必须先落 git，再跑正式实验；禁止只留在服务器工作区。
5. 代码同步：本地 push → 服务器 pull；禁止用 `rsync` 同步代码。

## 快照 tag

| tag | commit | 含义 |
|---|---|---|
| `snapshot/20261207-main-e5d4a2e` | `e5d4a2e` | 旧 main |
| `snapshot/20261207-rcm-b48f7fd` | `b48f7fd` | Qwen hard-neg 分支 tip |
| `snapshot/20261207-auto-891cf4d` | `891cf4d` | eval full-data QA |
| `legacy-pre-framework-refactor` | — | 统一框架重构前 |
| `snapshot/20261216-forget-only-cleanup` | 见 tag | `cleanup/remove-retain-loss` 合并前的 HEAD（含 retain loss 清理 + 文档） |

## 待办

- 服务器 WIP 已导入 `wip/server-mcq` 并合入 `dev`；服务器工作区仍有探索线未提交文件（与 `explore/ai-research` 一致），不再重复提交。
- `feat/baselines`：`methods/` 拆分、SimNPO、RMU、AltPO（同 key 异实体 alternates）、backbones（LLaVA/Qwen）、Qwen collator、`--grad_accum` 已完成；LLaVA/Qwen smoke 已覆盖。
- 训练显存/速度实测（Qwen3-VL-8B，b4+alternate+accum1，A100 80G）：
  - 全层 ckpt：**40.1 GiB / 4.10 s/it**（推荐）
  - `--ckpt_every 2`：67.1 GiB / 3.66 s/it（+27 GiB 换 11%）
  - `--ckpt_every 3`：76.1 GiB / 3.45 s/it（贴天花板，不可用）
  - LLaVA-7B b4 无 ckpt：55.4 GiB / 1.82 s/it
- baseline 新协议（2026-12-10 起）：**交替更新**（mm/um 各一次 step，步长=lr，无 γ）、`grad_accum=1`；`weighted_sum` 只服务 MAPO 组。旧 γ=0.5 求和结果作废。
- `feat/baselines` 新增（待服务器 smoke）：`UNDIAL` objective（NAACL 2025，ref-based、无 D_r）、`KVW-f`（ACL 2026，training-free 参数级：`exp/unlearn/kvw.py` + `scripts/kvw_{stats,apply}.py` + `run_kvw.sh`）。
- **forget-only 清理（2026-12-16，`cleanup/remove-retain-loss`）**：框架只读 `forget_{ratio}`，删除 retain KL（`retain.py`、`--lmbda`、`--no_retain`）和 `build_retain_loader`；删除 `RMU`/`AltPO`；KVW 原版 retain 统计入口移除，只留 `KVW-f`；新增 `IdkDPO` 别名（复用 `dpo`）。主表 baseline 定为 **GA / NPO / SimNPO / IdkDPO / UNDIAL / FLAT / PAVA**；benchmark 定为 **CLEAR + UMU-bench**。SRU 因纯输出词表抑制、不改变知识表征而放弃；MANU 因打分依赖 retain set 而放弃；PAVA（EMNLP 2026 Findings）为 retain-free 定位-编辑范式：因果追踪选 early-mid decoder MLP 层、仅训这些层 LoRA、NPO + 用同一 forget 图像生成的 visual-attribute anchor。
- **方法改名 MAW→MAPO（2026-12-19）**：偏好学习范式内命名，代码/脚本/结果路径改为 `MAPO/<algo>`，配置字段 group=`mapo`，控制器超参环境变量为 `MAPO_ALPHA/MAPO_RHO/MAPO_NPROC/MAPO_SINGLE`；历史 MAW 结果保留在旧目录。
- **FLAT / PAVA 实现（2026-12-17）**：`methods/flat.py`（KL/TV/JS/Pearson，默认 KL）与 `methods/pava.py`（NPO + λ·VAA，λ=3；选层 LoRA 默认 LLaVA `[7,8,9,10,13,14,15,18]`、Qwen3-VL `[8,12,13,15,16,18,20,21,22]`）；`scripts/pava_make_anchors.py` 生成锚。服务器 smoke 通过（LLaVA FLAT 4 updates / PAVA 4 updates；Qwen FLAT 2 updates / PAVA 2 updates；结果在 `/unlearn/Unlearn/test/smoke_flat_pava/`）。
- `feat/eval`：`likelihood.py` + `pair_gap.py` + `select_checkpoint.py` 已完成；LLaVA/Qwen 的 forget_5、LLaVA real_person 已跑通。
