"""KVW: knowledge-vector weakening for LVLMs (Kim et al., ACL 2026).

Training-free, parameter-level pruning of the FFN memory. For every decoder MLP
the "knowledge coefficient" of neuron i is the mean post-activation of
`gate_proj` over the answer tokens:

    C_i = E_{answer tokens}[ act(gate_proj(x))_i ]

and the value vectors (columns of `down_proj.weight`) are scaled by

    A_i = max(0, log(C_i / R_i))
    g_i = exp(-gamma * A_i)

The original paper uses `R = C_r`, i.e. the same statistic collected on the
retain set. The retain-free variant (`R = C_ctx`) contrasts answer tokens with
the *context* tokens of the same forget samples (question text, image tokens
excluded), which keeps the ratio structure — and therefore the scale
invariance — without reading `retain_{100-ratio}`. It is reported as `KVW-f`,
never as the original KVW.

Why not the layer mean: a neuron that the forget answers never activate has
`C ~ 0`; against a layer mean that gives `g ~ 0` (deleted), while the ratio
against its own context coefficient stays near 1 (untouched). The layer-mean
reference over-prunes by construction and is kept only as a legacy option.

Both backbones (LLaVA / Qwen3-VL) use a gated SiLU MLP, so the same code path
applies; only the layer path differs (`backbones.first_attr`).
"""
import torch
import torch.nn.functional as F

from .backbones.base import first_attr

_LAYER_PATHS = (
    "model.language_model.layers",
    "language_model.layers",
    "model.layers",
    "layers",
)


def language_layers(model):
    """Decoder layer list of the language model (PEFT wrapper aware)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    layers = first_attr(base, list(_LAYER_PATHS))
    if layers is None:
        raise AttributeError("cannot locate decoder layers for KVW")
    return layers


def mlp_modules(model):
    """[(layer_idx, mlp_module)] for every decoder MLP."""
    out = []
    for idx, layer in enumerate(language_layers(model)):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "down_proj"):
            out.append((idx, mlp))
    if not out:
        raise AttributeError("no decoder MLP with down_proj found")
    return out


def image_token_id(model):
    """Image placeholder id for both families, or None."""
    cfg = getattr(model, "config", None)
    for path in ("image_token_index", "image_token_id"):
        val = getattr(cfg, path, None)
        if isinstance(val, int):
            return val
    return None


class CoeffAccumulator:
    """Forward-hook collector for the per-neuron FFN coefficients.

    Accumulates two statistics in the same pass:
      * answer tokens  -> `coeffs()`          (C_f)
      * context tokens -> `context_coeffs()`  (C_ctx, used by KVW-f)
    """

    def __init__(self, model):
        self.ans_mask = None
        self.ctx_mask = None
        self.count = 0
        self.count_ctx = 0
        self.sums = {}
        self.sums_ctx = {}
        self._img_id = image_token_id(model)
        self._handles = []
        for idx, mlp in mlp_modules(model):
            self.sums[idx] = None
            self.sums_ctx[idx] = None
            self._handles.append(
                mlp.gate_proj.register_forward_hook(self._make_hook(idx, mlp)))

    def _make_hook(self, idx, mlp):
        act_fn = getattr(mlp, "act_fn", None)

        def hook(module, inputs, output):
            if self.ans_mask is None:
                return
            a = act_fn(output) if act_fn is not None else F.silu(output)
            # activation at position t predicts token t+1
            a = a[:, :-1].float()
            width = a.shape[1]
            am = self.ans_mask[:, :width].unsqueeze(-1).to(a.dtype)
            s = (a * am).sum(dim=(0, 1)).to(torch.float32).cpu()
            self.sums[idx] = s if self.sums[idx] is None else self.sums[idx] + s
            cm = self.ctx_mask[:, :width].unsqueeze(-1).to(a.dtype)
            s_ctx = (a * cm).sum(dim=(0, 1)).to(torch.float32).cpu()
            self.sums_ctx[idx] = s_ctx if self.sums_ctx[idx] is None else self.sums_ctx[idx] + s_ctx

        return hook

    def feed(self, batch, forward_fn):
        """Set the token masks, run one forward, and return the model output."""
        labels = batch["labels"]
        ans = labels[:, 1:].ne(-100)
        attn = batch.get("attention_mask")
        attn = attn[:, 1:].bool() if attn is not None else torch.ones_like(ans)
        ctx = attn & ~ans
        if self._img_id is not None:
            ctx = ctx & batch["input_ids"][:, 1:].ne(self._img_id)
        self.ans_mask = ans
        self.ctx_mask = ctx
        self.count += int(ans.sum())
        self.count_ctx += int(ctx.sum())
        try:
            return forward_fn(batch)
        finally:
            self.ans_mask = None
            self.ctx_mask = None

    def _coeffs(self, sums, count, tag):
        if count == 0:
            raise RuntimeError(f"no {tag} tokens collected")
        return {idx: (s / count) for idx, s in sums.items() if s is not None}

    def coeffs(self):
        return self._coeffs(self.sums, self.count, "answer")

    def context_coeffs(self):
        return self._coeffs(self.sums_ctx, self.count_ctx, "context")

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []


def compute_gates(cf, ref=None, gamma=1.0, eps=1e-6):
    """Per-layer gate vectors.

    `ref` is the per-neuron reference (C_r for the original KVW, C_ctx for
    KVW-f). `ref=None` falls back to the layer mean, which over-prunes neurons
    the forget answers never activate — kept for ablations only.
    """
    gates = {}
    for idx, c in cf.items():
        if ref is None:
            r = torch.full_like(c, float(c.mean()))
        else:
            if idx not in ref:
                raise KeyError(f"reference coefficients missing layer {idx}")
            r = ref[idx]
        ratio = (c / r.clamp_min(eps)).clamp_min(eps)
        gates[idx] = torch.exp(-gamma * torch.log(ratio).clamp_min(0.0))
    return gates


@torch.no_grad()
def apply_gates(model, gates):
    """Scale `down_proj` columns in place: W[:, i] *= g_i."""
    stats = []
    for idx, mlp in mlp_modules(model):
        g = gates[idx]
        w = mlp.down_proj.weight
        if g.numel() != w.shape[1]:
            raise ValueError(
                f"gate size {g.numel()} != down_proj intermediate dim {w.shape[1]} (layer {idx})")
        g = g.to(device=w.device, dtype=w.dtype)
        w.mul_(g.unsqueeze(0))
        stats.append((idx, float(g.min()), float(g.median()), float(g.mean())))
    return stats


def gate_summary(gates):
    """Compact per-layer summary for logs / args.json."""
    return {int(i): {"min": float(g.min()), "median": float(g.median()),
                     "mean": float(g.mean())} for i, g in gates.items()}
