"""Signed visual-token path attribution and feature replacement tests."""
from __future__ import annotations

from typing import Any
import torch


def _features(scorer: Any, H0: torch.Tensor, H1: torch.Tensor):
    if H0.ndim != 2 or H0.shape != H1.shape:
        raise ValueError("H0 and H1 must have the same [tokens, hidden] shape.")
    if not torch.isfinite(H0).all() or not torch.isfinite(H1).all():
        raise ValueError("Visual features must be finite.")
    device = getattr(scorer, "device", H0.device)
    return (H0.detach().to(device=device, dtype=torch.float32),
            H1.detach().to(device=device, dtype=torch.float32))


def _score(scorer: Any, H: torch.Tensor, context: Any) -> torch.Tensor:
    value = scorer.score(H, context)
    if value.numel() != 1 or not torch.isfinite(value.detach()).all():
        raise FloatingPointError("Scorer returned a non-finite or non-scalar F.")
    return value.reshape(())


def segment_ig(
    scorer: Any, H0: torch.Tensor, H1: torch.Tensor, context: Any,
    steps: int = 16, max_steps: int = 32, rtol: float = 0.1, atol: float = 0.05,
) -> dict[str, Any]:
    """Midpoint IG from H0 to H1, optionally retried at max_steps.

    Return one signed contribution per token, summing hidden dimensions.
    Completeness is accepted iff |sum(A) - (F1-F0)| <= atol + rtol*|F1-F0|.
    A failure is recorded, never hidden or converted to a successful result.
    This is serial integration to bound GPU memory (one gradient graph at once).
    """
    steps, max_steps = int(steps), int(max_steps)
    if steps < 1 or max_steps < steps:
        raise ValueError("Require 1 <= steps <= max_steps.")
    if rtol < 0 or atol < 0:
        raise ValueError("Completeness tolerances must be nonnegative.")
    h0, h1 = _features(scorer, H0, H1)
    delta = h1 - h0
    with torch.no_grad():
        f0 = float(_score(scorer, h0, context).cpu())
        f1 = float(_score(scorer, h1, context).cpu())
    target = f1 - f0
    attempts = []
    total_gradient_evaluations = 0
    counts = [steps] if max_steps == steps else [steps, max_steps]
    for count in counts:
        gradient_sum = torch.zeros_like(h0, dtype=torch.float32)
        for j in range(count):
            point = (h0 + ((j + 0.5) / count) * delta).detach().requires_grad_(True)
            with torch.enable_grad():
                value = _score(scorer, point, context)
                (gradient,) = torch.autograd.grad(value, point, create_graph=False, retain_graph=False)
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Non-finite gradient in midpoint IG.")
            gradient_sum.add_(gradient.detach().float())
            del gradient, value, point
        scores = (delta * (gradient_sum / count)).sum(dim=-1).detach().cpu()
        abs_error = abs(float(scores.sum(dtype=torch.float64)) - target)
        rel_error = abs_error / abs(target) if abs(target) > 1e-8 else None
        passed = abs_error <= atol + rtol * abs(target)
        attempts.append({"steps": count, "abs_error": abs_error, "passed": passed})
        total_gradient_evaluations += count
        if passed:
            break
    return {"scores": scores, "f0": f0, "f1": f1, "steps": count,
            "abs_error": abs_error, "rel_error": rel_error, "passed": bool(passed),
            "gradient_evaluations": total_gradient_evaluations, "attempts": attempts}


def grad_x_delta(scorer: Any, H0: torch.Tensor, H1: torch.Tensor, context: Any) -> torch.Tensor:
    """First-order attribution patching: gradient at H0 times H1-H0."""
    h0, h1 = _features(scorer, H0, H1)
    point = h0.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        value = _score(scorer, point, context)
        (gradient,) = torch.autograd.grad(value, point, create_graph=False, retain_graph=False)
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Non-finite gradient in grad-times-delta.")
    return ((h1 - h0) * gradient.detach()).sum(dim=-1).detach().cpu()


def signed_topk(scores: torch.Tensor, k: int, direction: str | int = "raise") -> torch.Tensor:
    """Select highest signed scores to raise F, lowest signed scores to lower F.

    All signs remain eligible: if no token is predicted to lower F, the selected
    lowest scores may still be positive. This possibility is evaluated, not
    silently dropped. Stable ties use increasing raster token index.
    """
    if scores.ndim != 1 or not torch.isfinite(scores).all():
        raise ValueError("scores must be a finite one-dimensional tensor.")
    k = int(k)
    if not 0 <= k <= len(scores):
        raise ValueError("k must be between zero and the number of tokens.")
    if direction in ("raise", "increase", "positive", 1):
        values = scores.detach().cpu()
    elif direction in ("lower", "decrease", "negative", -1):
        values = -scores.detach().cpu()
    else:
        raise ValueError(f"Unknown direction: {direction!r}")
    return torch.argsort(values, descending=True, stable=True)[:k]


def patch_delta(
    scorer: Any, H0: torch.Tensor, H1: torch.Tensor, context: Any,
    indices: torch.Tensor | list[int], f0: float | None = None,
) -> float:
    """Return raw F(H0 with selected rows copied from H1)-F(H0).

    Direction multiplication and the >0 metric belong to the experiment runner.
    Optional f0 saves redundant baseline forwards when evaluating many k values.
    """
    h0, h1 = _features(scorer, H0, H1)
    idx = torch.as_tensor(indices, device=h0.device, dtype=torch.long).reshape(-1)
    if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= len(h0)):
        raise IndexError("Patch token index outside visual grid.")
    if idx.unique().numel() != idx.numel():
        raise ValueError("Patch indices must be unique.")
    with torch.no_grad():
        baseline = float(_score(scorer, h0, context).cpu()) if f0 is None else float(f0)
        patched = h0.clone()
        patched[idx] = h1[idx]
        return float(_score(scorer, patched, context).cpu()) - baseline
