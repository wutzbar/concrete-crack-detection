import copy
import types

import numpy as np
import torch
from scipy.stats import spearmanr
from torchvision.ops import SqueezeExcitation


def _detached_se_forward(self, inp):
    # Detach multiplicative SE gate so LRP routes strictly through the feature branch.
    scale = self._scale(inp).detach()
    return scale * inp


def detach_squeeze_excitation_gates(model):
    patched = 0
    for m in model.modules():
        if isinstance(m, SqueezeExcitation):
            m.forward = types.MethodType(_detached_se_forward, m)
            patched += 1
    return patched


def compute_lrp_map(model, image_tensor, target_class=0, verify_atol=1e-3):
    from zennit.attribution import Gradient
    from zennit.canonizers import SequentialMergeBatchNorm
    from zennit.composites import EpsilonGammaBox

    x = image_tensor.unsqueeze(0) if image_tensor.ndim == 3 else image_tensor
    x = x.detach().cpu().float()

    base_model = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        ref_logits = base_model(x)

    detach_squeeze_excitation_gates(base_model)
    composite = EpsilonGammaBox(
        low=-3.0, high=3.0, canonizers=[SequentialMergeBatchNorm()]
    )

    def attr_output_fn(out):
        mask = torch.zeros_like(out)
        mask[:, target_class] = 1.0
        # Signed-logit starting relevance keeps Red=Cracked / Blue=Uncracked consistent.
        return out * mask

    with Gradient(model=base_model, composite=composite) as attributor:
        out, relevance = attributor(x, attr_output_fn)

    max_diff = float((out.detach() - ref_logits).abs().max().item())
    if verify_atol is not None and max_diff > verify_atol:
        raise RuntimeError(f"Canonized forward parity failed: max_diff={max_diff:.2e}")

    heatmap = relevance.detach().squeeze(0).sum(dim=0).numpy()
    probs = torch.softmax(ref_logits, dim=1).squeeze(0).numpy()
    return {
        "heatmap": heatmap,
        "logits": ref_logits.squeeze(0).numpy(),
        "prob_cracked": float(probs[0]),
        "max_logit_diff": max_diff,
    }


def attribution_similarity(map_a, map_b, top_frac=0.10):
    a = np.asarray(map_a, dtype=np.float64).ravel()
    b = np.asarray(map_b, dtype=np.float64).ravel()

    denom = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = float(np.dot(a, b) / denom) if denom > 0 else 0.0
    rho = float(spearmanr(a, b).statistic)
    if np.isnan(rho):
        rho = 0.0

    k = max(1, int(round(top_frac * a.size)))
    top_a = set(np.argpartition(a, -k)[-k:].tolist())
    top_b = set(np.argpartition(b, -k)[-k:].tolist())
    iou = float(len(top_a & top_b) / len(top_a | top_b))

    return {
        "cosine": cosine,
        "spearman": rho,
        "top_iou": iou,
        "l1_a": float(np.abs(a).sum()),
        "l1_b": float(np.abs(b).sum()),
    }
