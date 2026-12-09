# Adding a baseline

1. Create `methods/<name>.py` with a pure loss:

   ```python
   def <name>(model, ref, l, w, args):
       ...
       return loss, reward_l, reward_w  # reward_w may be None
   ```

   `l` is the forget branch, `w` is the idk branch (may be None). `reward_*`
   are length-normalized, detached per-sample values for the controller.

2. Declare dependencies in `registry.py`:
   - `needs_ref=True` if the loss uses the frozen reference model.
   - `needs_w=True` if it uses the idk branch.
   - `needs_retain=True` if it needs a retain batch.
   - `needs_hidden=True` if it needs hidden states (RMU).
   - `prepare=...` for one-time setup (e.g. AltPO alternate answers).

3. Register the `Objective` in `registry.py`. `objectives.py` re-exports the
   registry, so `framework.py` and old scripts keep working.

4. Methods that need more than `(model, ref, l, w, args)`:
   - **RMU** is registered; `framework.py` passes `retain=...` for
     `Objective.needs_retain`. Use `--lmbda 0` because RMU has its own retain
     term.
   - **AltPO** is registered; `data.py` builds M same-key / different-entity
     alternates from `full_data` (`--altpo_m`, default 3). It needs
     `needs_retain` + `needs_alt`; use `--lmbda 0`.
   - **UNDIAL** (NAACL 2025) is registered; it is retain-set-free but needs the
     frozen reference model (`needs_ref=True`). Hyperparameters:
     `--undial_gamma` (logit demotion, paper: 2/4/8) and
     `--undial_target {gold,argmax}`.

5. Forget-only group: add `--no_retain` so `build_retain_loader` is never
   called (`--lmbda` must be 0). Used by GA / NPO / SimNPO / IdkDPO / UNDIAL.

6. Methods that are not a loss (parameter-level, training-free) live outside
   this package. **KVW** (ACL 2026) is `exp/unlearn/kvw.py` +
   `scripts/kvw_stats.py` / `scripts/kvw_apply.py` / `scripts/run_kvw.sh`:
   - `run_kvw.sh f` = `KVW-f`, reference term is the coefficient on the same
     forget samples' context tokens (question text, image tokens excluded),
     **never reads `retain_95`**;
   - `run_kvw.sh orig` = original KVW, `C_r` collected on `retain_95`.
   Both write a full model dir, so eval uses `--pretrain --model_id <dir>`.

7. Smoke test on the server:

   ```bash
   python -m exp.unlearn.framework --objective <name> --max_steps 2 ...
   ```
