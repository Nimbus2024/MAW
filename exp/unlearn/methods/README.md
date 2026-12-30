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

3. Register the `Objective` in `registry.py`. `objectives.py` re-exports the
   registry, so `framework.py` and old scripts keep working.

4. The framework is forget-only: only `forget_{ratio}` is read, there is no
   retain loader and no retain KL term.

5. Methods that are not a loss (parameter-level, training-free) live outside
   this package. **KVW-f** (retain-free variant) is `exp/unlearn/kvw.py` +
   `scripts/kvw_stats.py` / `scripts/kvw_apply.py` / `scripts/run_kvw.sh`:
   - `run_kvw.sh f` = `KVW-f`, reference term is the coefficient on the same
     forget samples' context tokens (question text, image tokens excluded),
     **never reads `retain_95`**;
   - it writes a full model dir, so eval uses `--pretrain --model_id <dir>`.

6. Smoke test on the server:

   ```bash
   python -m exp.unlearn.framework --objective <name> --max_steps 2 ...
   ```

## MAPO (final, formerly MAW)

`methods/mapo.py`: IDK-gold margin `z_m = beta*(logp_idk - logp_gold)` per modality, per-modality BT loss `-log sigmoid(z_m - obj_gamma)`, combined by the MAPO dynamic-gamma controller (`--group mapo --gamma_mode ema_level`, recommended `--rho 0 --alpha 4`, `--beta 2 --obj_gamma 0 --lr 3.33e-6 --lr_schedule cosine --warmup_steps 45 --lmbda 0.01`).
