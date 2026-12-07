"""RMU: Representation Misdirection for Unlearning (Li et al., 2024).

Reference implementation: centerforaisafety/wmdp `rmu/unlearn.py` and
locuslab/open-unlearning `src/trainer/unlearn/rmu.py`.

    L = w_f * mean_tokens ||h_forget - c*u||^2
      + w_r * mean_tokens ||h_retain - h_ref_retain||^2

* `u` is a random vector normalized to unit norm and scaled by `c`.
* Hidden states are the output of decoder module `args.rmu_layer`
  (e.g. `model.language_model.layers[layer]`).
* The retain term needs the frozen reference model and a retain batch.

EXTENDED INTERFACE: this is not a drop-in `Objective`; it needs a retain
batch and hidden-state access. Register it only after framework.py supports
`Objective.needs_retain` and passes the retain batch to the method.
"""
import torch
import torch.nn.functional as F


def _capture(module, model, batch, backbone, no_grad=False):
    cache = []

    def hook(_module, _inputs, output):
        cache.append(output[0] if isinstance(output, tuple) else output)

    handle = module.register_forward_hook(hook)
    try:
        with torch.set_grad_enabled(not no_grad):
            model(**backbone.forward_kwargs(batch), use_cache=False)
    finally:
        handle.remove()
    return cache[0]


def _activation_loss(act, target, mask):
    """Mean over hidden dim, then over valid tokens, then over batch."""
    sq = F.mse_loss(act, target, reduction="none")
    m = mask.unsqueeze(-1).expand_as(sq)
    per_sample = (sq * m).mean(dim=2).sum(dim=1) / mask.sum(dim=-1).clamp_min(1)
    return per_sample.mean()


def _control_vector(dim, coeff, device, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.rand(1, 1, dim, generator=g)
    v = v / v.norm() * coeff
    return v.to(device=device, dtype=dtype)


def rmu_objective(model, ref, l, w, args, retain=None):
    """Framework adapter: `l` is the forget batch, `retain` the retain batch."""
    if retain is None:
        raise ValueError("RMU needs a retain batch; framework must pass needs_retain")
    return rmu_loss(model, ref, l, retain, args)


def rmu_loss(model, ref, forget_batch, retain_batch, args, backbone=None):
    """One RMU step for one modality (call separately for mm and um)."""
    if backbone is None:
        from ..backbones import get_backbone
        backbone = get_backbone(getattr(args, "backbone", "llava"))

    layer = args.rmu_layer
    model_module = backbone.get_layer_module(model, layer)
    ref_module = backbone.get_layer_module(ref, layer)

    f_act = _capture(model_module, model, forget_batch, backbone)
    r_act = _capture(model_module, model, retain_batch, backbone)
    r_ref = _capture(ref_module, ref, retain_batch, backbone, no_grad=True)

    u = _control_vector(
        f_act.shape[-1], args.rmu_steering, f_act.device, f_act.dtype, args.rmu_seed
    ).expand_as(f_act)
    f_mask = forget_batch["labels"] != -100
    r_mask = retain_batch["labels"] != -100

    loss_f = _activation_loss(f_act, u, f_mask)
    loss_r = _activation_loss(r_act, r_ref.to(r_act.device), r_mask)
    loss = args.rmu_forget_w * loss_f + args.rmu_retain_w * loss_r
    return loss, loss_f.detach(), None
