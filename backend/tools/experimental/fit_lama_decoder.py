"""Offline, opt-in Big-LaMa decoder experiment. Never writes a reader model.

Requires ONNX, ONNX Runtime GPU and Paddle CUDA. Supply three disjoint
directories of .npz files with uint8 RGB img (lettered), bg (reference)
and bool gt (removal mask) arrays, at most 512x512. Split by page first.
No model downloads, executable checkpoint formats or production export.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import paddle
from onnx import numpy_helper

from tralens.rendering import visual_quality
from tralens.rendering.reconstruction import MODEL_SHA256
from tralens.rendering.reconstruction_worker import open_session, predict


def read(path):
    with np.load(path, allow_pickle=False) as data:
        reference, image, mask = data["bg"], data["img"], data["gt"]
    if (
        mask.dtype != bool
        or not mask.any()
        or max(mask.shape) > 512
        or mask.ndim != 2
        or any(c.shape != (*mask.shape, 3) or c.dtype != np.uint8 for c in (image, reference))
    ):
        raise ValueError("Expected 512px or smaller RGB and matching binary mask")
    return reference, image, mask


def session(graph):
    return open_session(
        ort, graph.SerializeToString(), {"limits": {"threads": 2, "gpu_arena_bytes": 2 * 1024**3}}, "cuda"
    )


def load_graph(path):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    # Local export of mayocream/lama-manga. No model bytes are distributed.
    if digest not in (MODEL_SHA256, "4512adab295ee5a5e02ccd1bdf8d45dccbac88309d9cff1532ffd5de876f02a4"):
        raise ValueError("Unrecognized checkpoint")
    model = onnx.load_from_string(data)
    head = next(n for n in reversed(model.graph.node) if n.op_type == "Conv")
    params = {p.name: p for p in model.graph.initializer}
    weight, bias = [params[k] for k in head.input[1:]]
    if list(weight.dims) != [3, 64, 7, 7] or list(bias.dims) != [3]:
        raise ValueError("Unexpected final layer")
    return model, head.input[0], weight, bias, digest


def sample(runtime, path, rng, scale):
    """Cache real 7x7 receptive fields at matched native and mirrored pixels."""
    ref, image, mask = read(path)
    h, w = mask.shape
    y, x = np.where(mask)
    i = rng.choice(len(y), size=144, replace=len(y) < 144)
    # Paired neighboring samples also supervise edges spanning the hole.
    dy = rng.integers(0, 2, len(i))
    y = np.concatenate((y[i], np.minimum(y[i] + dy, h - 1)))
    x = np.concatenate((x[i], np.minimum(x[i] + 1 - dy, w - 1)))
    fields = []
    for step in (1, -1):
        rgb = np.pad(image[:, ::step], ((0, 512 - h), (0, 512 - w), (0, 0)), mode="symmetric")
        hole = np.pad(mask[:, ::step], ((0, 512 - h), (0, 512 - w)), mode="symmetric")
        output, features = runtime.run(
            None, {"image": np.float32(rgb.transpose(2, 0, 1)[None]) / 255, "mask": np.float32(hole[None, None])}
        )
        cols = x if step == 1 else w - 1 - x
        windows = np.lib.stride_tricks.sliding_window_view(features[0], (7, 7), axis=(1, 2))
        patches = windows[:, y, cols].transpose(1, 0, 2, 3).reshape(len(x), -1)
        fields.append(patches)
        if step == 1:
            expected = output[0, :, y, cols] / scale
    return np.stack(fields, axis=1), np.float32(ref[y, x]) / 255, mask[y, x, None], expected


def dataset(runtime, files, seed, scale, initial):
    rng = np.random.default_rng(seed)
    features, labels, masks = [], [], []
    for i, path in enumerate(files):
        x, y, m, expected = sample(runtime, path, rng, scale)
        if i == 0:
            actual = 1 / (1 + np.exp(-np.clip(x[:, 0] @ initial[0] + initial[1], -80, 80)))
            if np.max(np.abs(actual[m[:, 0]] - expected[m[:, 0]])) > 0.002:
                raise ValueError("Decoder feature parity check failed")
        features.append(paddle.to_tensor(x.astype(np.float16)))
        labels.append(paddle.to_tensor(y))
        masks.append(paddle.to_tensor(m.astype(np.float32)))
        if (i + 1) % 50 == 0:
            print("Cached", i + 1, "of", len(files), flush=True)
    return [paddle.stack(group) for group in (features, labels, masks)]


def objective(params, batch):
    x, y, mask = batch
    w, b = params
    pixel = paddle.nn.functional.sigmoid(x.astype("float32") @ w + b).mean(axis=2)
    error = (pixel - y) * mask
    first, second = paddle.chunk(error, 2, axis=1)
    return paddle.abs(error).mean() + 0.35 * paddle.abs(first - second).mean()


def fit(initial, train, val):
    params = [paddle.to_tensor(value, stop_gradient=False) for value in initial]
    original = [x.detach().clone() for x in params]
    opt = paddle.optimizer.Adam(learning_rate=0.000025, parameters=params)
    best = float(objective(params, val))
    chosen = initial
    print("Initial validation loss", best, flush=True)
    rng = np.random.default_rng(6474)
    for step in range(10):
        for ids in np.array_split(rng.permutation(train[0].shape[0]), max(1, train[0].shape[0] // 12)):
            batch = [paddle.index_select(z, paddle.to_tensor(ids), axis=0) for z in train]
            err = objective(params, batch) + 0.01 * sum(paddle.sum((w - v) ** 2) for w, v in zip(params, original))
            err.backward()
            opt.step()
            opt.clear_grad()
        with paddle.no_grad():
            metric = float(objective(params, val))
            print("Epoch", step + 1, "validation loss", metric, flush=True)
            if np.isfinite(metric) and metric < best:
                best, chosen = metric, [x.numpy().copy() for x in params]
    return chosen


def metrics_for(reference, candidate, mask):
    """Keep the two terms available for independent comparisons."""
    gray, energy = visual_quality._gray, visual_quality._energy
    mae = float(cv2.absdiff(reference, candidate)[mask].mean())
    edge = float(cv2.absdiff(energy(gray(reference)), energy(gray(candidate)))[mask].mean())
    return {"loss": mae + 0.6 * edge, "mae": mae, "edge_mae": edge}


def evaluate(runtime, files, output, scale):
    output.mkdir()
    metrics = []
    for f in files:
        ref, image, mask = read(f)
        a = predict(runtime, image, mask)
        b = predict(runtime, image[:, ::-1], mask[:, ::-1])[:, ::-1]
        candidate = ref.copy()
        candidate[mask] = np.uint8(np.clip((a[mask] + b[mask]) * (127.5 / scale), 0, 255))
        metrics.append({"name": f.stem, **metrics_for(ref, candidate, mask)})
        if not cv2.imwrite(str(output / (f.stem + ".png")), candidate[:, :, ::-1]):
            raise OSError("Could not save comparison")
    (output / "metrics.json").write_text(json.dumps(metrics))
    print(output.name, "mean reconstruction error", np.mean([m["loss"] for m in metrics]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "train", "validation", "test", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    groups = [sorted(p.glob("*.npz")) for p in (args.train, args.validation, args.test)]
    if not all(groups) or len({p.stem for group in groups for p in group}) != sum(map(len, groups)):
        raise ValueError("Supply distinct, non-empty training, validation and test sets")
    paddle.set_device("gpu:0")
    cv2.setNumThreads(1)
    print(paddle.device.cuda.get_device_name(0), [len(group) for group in groups], flush=True)
    model, feature, weight, bias, digest = load_graph(args.model)
    args.output.mkdir()
    scale = 255.0 if digest == MODEL_SHA256 else 1.0
    arrays = (numpy_helper.to_array(weight).reshape(3, -1).T.copy(), numpy_helper.to_array(bias).copy())
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(feature, onnx.TensorProto.FLOAT, [1, 64, 518, 518])
    )
    runtime = session(model)
    train, val = [dataset(runtime, files, seed, scale, arrays) for seed, files in enumerate(groups[:2])]
    del runtime, model.graph.output[-1]
    w, b = fit(arrays, train, val)
    del train, val
    np.savez(args.output / "decoder.npz", weight=w, bias=b, source=digest)
    evaluate(session(model), groups[2], args.output / "before", scale)
    weight.CopyFrom(numpy_helper.from_array(w.T.reshape(3, 64, 7, 7), weight.name))
    bias.CopyFrom(numpy_helper.from_array(b, bias.name))
    evaluate(session(model), groups[2], args.output / "after", scale)


if __name__ == "__main__":
    main()
