"""Fit small pairwise policies locally, with the stock renderer as the abstention."""

import hashlib
import json
import math
import unicodedata

import numpy as np

from ..rendering import quality_weights

DIMENSIONS = {"repair": 20, "lettering": 18}
MIN_MARGIN = 1.5
MIN_TRAIN = 48
MIN_TEST = 16


def title_key(title):
    words = unicodedata.normalize("NFKC", title).casefold()
    return hashlib.sha256("".join(c for c in words if c.isalnum()).encode()).hexdigest()


def held_out(title):
    # A title stays in one fold forever, across reimports and worker restarts.
    return int(title[:8], 16) % 4 == 0


def _features(kind, values):
    params = quality_weights.REPAIR if kind == "repair" else quality_weights.LETTERING
    mean, std, weight, bias = (np.float32(p) for p in params[:4])
    data = np.asarray(values, dtype=np.float32)
    if data.ndim != 3 or data.shape[1:] != (2, DIMENSIONS[kind]) or not np.isfinite(data).all():
        raise ValueError("Invalid visual features")
    # Freeze the shipped network's feature extractor. Learn preferences
    # between the exact alternatives, not absolute scores of unrelated art.
    z = np.clip((data[:, :, : len(mean)] - mean) / std, -4, 4)
    hidden = np.tanh(z @ weight.T + bias)
    parts = [z, hidden]
    if kind == "lettering":
        parts.append(data[:, :, -1:].clip(0, 4))
    view = np.concatenate(parts, axis=-1)
    return view[:, 1] - view[:, 0]


def _encode(kind, weights, margin=MIN_MARGIN):
    content = {"version": 1, "kind": kind, "weights": weights.tolist(), "margin": margin}
    return dict(content, digest=hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest())


def _weights(kind, model):
    if not isinstance(model, dict) or type(model.get("weights")) is not list:
        raise ValueError("Invalid checkpoint")
    w = np.asarray(model["weights"], np.float32)
    margin = model.get("margin")
    if (
        w.shape != (DIMENSIONS[kind] + 16,)
        or not np.isfinite(w).all()
        or np.linalg.norm(w) > 8.01
        or type(margin) is not float
        or not MIN_MARGIN <= margin <= 128
        or model != _encode(kind, w, margin)
    ):
        raise ValueError("Bad visual policy checksum or dimensions")
    return w


def prefer(kind, values, model):
    if not model:
        return False
    try:
        return bool((_features(kind, [values]) @ _weights(kind, model))[0] > model["margin"])
    except (ValueError, TypeError, OverflowError):
        return False


def audit(policies, records, controls):
    """New counterexamples can retire a model even before another is ready.

    Check the rollback copy too. Revisiting known losses never counts as
    validation evidence for promoting a new model.
    """
    safe, retired = {}, []
    for kind in DIMENSIONS:
        for style, model in policies.get(kind, {}).items():
            losses = [
                r["values"] for r in records if r["kind"] == kind and r["style"] == style and not r["winner"]
            ]
            losses.extend(r["values"] for r in controls if r["kind"] == kind and not r["winner"])
            try:
                weights = _weights(kind, model)
                harmful = losses and np.any((_features(kind, losses) @ weights) > model["margin"])
            except (ValueError, TypeError, OverflowError):
                harmful = True
            if harmful:
                retired.append(f"{style} {kind}")
            else:
                safe.setdefault(kind, {})[style] = model
    return safe, retired


def _fit(kind, train, device):
    x = _features(kind, [row["values"] for row in train])
    # A sign flip enforces antisymmetry without a learned side bias.
    direction = np.float32([1 if row["winner"] else -1 for row in train])
    x *= direction[:, None]
    # A bad switch costs more than an abstention. Emphasize measured
    # losses and the scarcer double-blind votes over synthetic wins.
    weights = np.float32(
        [
            3 if row["label"] == "astra" or (row["label"] == "reference" and not row["winner"]) else 1
            for row in train
        ]
    )
    weights /= weights.sum()
    # For signed margin z use softplus(-z) - sigmoid(-z). Its derivative
    # is -sigmoid(-z)^2, reducing the influence of already easy examples.
    # The second derivative is at most 8/27, bounding the full-batch step.
    step = 1 / ((8 / 27) * np.sum((x * x).sum(1) * weights) + 0.02)
    w = np.zeros(x.shape[1], np.float32)
    if device == "cuda":
        import paddle

        place = paddle.CUDAPlace(0)
        x, weights, w = [paddle.to_tensor(a, place=place) for a in (x, weights, w)]
        for _ in range(240):
            errors = paddle.nn.functional.sigmoid(-(x @ w))
            w = w + float(step) * (x.T @ (weights * errors * errors) - 0.02 * w)
        w = w.numpy()
    elif device == "cpu":
        for _ in range(240):
            errors = 1 / (1 + np.exp(np.clip(x @ w, -60, 60)))
            w += step * (x.T @ (weights * errors * errors) - 0.02 * w)
    else:
        raise ValueError("Invalid learning device")
    # Calibrate on training data alone, before looking at a single held-out
    # page. Require more evidence than the strongest known harmful switch.
    raw = _features(kind, [r["values"] for r in train]) @ w
    worst = max((score for score, sign in zip(raw, direction) if sign < 0), default=0)
    model = _encode(kind, w, max(MIN_MARGIN, float(worst) + 0.1))
    _weights(kind, model)
    return model


def _gate(kind, rows, model, incumbent):
    """Count changed decisions per independent PAGE, including regressions."""
    x = _features(kind, [row["values"] for row in rows])
    new = (x @ _weights(kind, model)) > model["margin"]
    old = (x @ _weights(kind, incumbent)) > incumbent["margin"] if incumbent else np.zeros(len(x), bool)
    target = np.asarray([row["winner"] for row in rows], dtype=bool)
    win = (new != old) & (new == target)
    harm = (new != old) & (new != target)
    gained = {r["page"] for r, yes in zip(rows, win) if yes}
    lost = {r["page"] for r, yes in zip(rows, harm) if yes}
    n = len(gained | lost)
    # A conservative one-sided sign test. A spoiled page is always a loss.
    p = sum(math.comb(n, i) for i in range(len(lost) + 1)) / 2**n
    return {
        "pages": n,
        "wins": int(win.sum()),
        "regressions": int(harm.sum()),
        "p": round(p, 6),
        "accepted": bool(p <= 0.025 and not lost),
    }


def evaluate(kind, records, incumbent, device, controls=()):
    """Share features across art styles but require independent evidence for each."""
    train, test = [], []
    for row in records:
        if row["kind"] == kind:
            (test if held_out(row["title"]) else train).append(row)
    stats = {"train": len(train), "test": len(test), "device": device}
    if (
        len(train) < MIN_TRAIN
        or len(test) < MIN_TEST
        or len({r["title"] for r in test}) < 2
        or len({r["title"] for r in train}) < 2
        or {r["winner"] for r in train} != {0, 1}
    ):
        return None, dict(stats, status="collecting")
    if {r["page"] for r in train} & {r["page"] for r in test}:
        return None, dict(stats, status="duplicate")
    model = _fit(kind, train, device)
    fixed = [r for r in controls if r["kind"] == kind]
    canary = _gate(kind, fixed, model, None) if fixed else None
    stats.update(controls=canary, margin=round(model["margin"], 3), styles={})
    approved = {}
    for style in ("mono", "color"):
        rows = [r for r in test if r["style"] == style]
        titles = len({r["title"] for r in rows})
        evidence = {"test": len(rows), "titles": titles, "status": "collecting"}
        stats["styles"][style] = evidence
        if len(rows) < MIN_TEST or titles < 2:
            continue
        proof = _gate(kind, rows, model, (incumbent or {}).get(style))
        stock = _gate(kind, rows, model, None)
        evidence.update(validation=proof, stock=stock, status="retained")
        if proof["accepted"] and stock["accepted"] and canary and not canary["regressions"]:
            approved[style] = model
            evidence["status"] = "promoted"
    return approved or None, dict(stats, status="promoted" if approved else "retained")
