"""Use known pixels as supervision. No uploads or generated labels required."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ..rendering import reconstruction, reconstruction_worker, visual_quality
from .capture import unpack


class Restorer:
    """Use the same pinned weights, inference views and CUDA limits as the reader."""

    def __init__(self, path):
        import onnxruntime as ort

        config = reconstruction.configuration(Path(path), "lama")
        limits = {"threads": reconstruction.lama_threads(config), "gpu_arena_bytes": 2 * 1024**3}
        with TemporaryDirectory() as tmp:
            model, _ = reconstruction_worker.model_bytes(Path(tmp), config)
        self.session = reconstruction_worker.open_session(
            ort, model, {"limits": limits}, config.get("device", "cpu")
        )

    def __call__(self, source, mask):
        predict = reconstruction_worker.predict
        normal = predict(self.session, source, mask)
        mirrored = predict(self.session, source[:, ::-1], mask[:, ::-1])[:, ::-1]
        return ((normal + mirrored) * 0.5).astype(np.uint8)


def loss(reference, image, mask):
    """Mean pixel and contour error against the untouched artwork."""
    pixel = cv2.absdiff(reference, image)[mask].mean()
    gray = visual_quality._gray
    energy = visual_quality._energy
    edges = cv2.absdiff(energy(gray(reference)), energy(gray(image)))[mask].mean()
    return float(pixel + 0.6 * edges)


def _stencil(rng, masks):
    if masks and rng.random() < 0.75:
        mask = masks[int(rng.integers(len(masks)))]
        x, y, w, h = cv2.boundingRect(mask)
        scale = min(1.5, rng.integers(57, 142) / max(w, h))
        small = cv2.resize(
            mask[y : y + h, x : x + w],
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_NEAREST,
        )
        if small.sum() > 64:
            return small
    result = np.zeros((75, 118), np.uint8)
    letters = "".join(rng.choice(list("AEFHKMXZW?!"), 3))
    cv2.putText(result, letters, (5, 54), cv2.FONT_HERSHEY_DUPLEX, 1.35, 1, int(rng.integers(2, 7)))
    return result


def samples(image, evidence, seed, limit=8):
    """Relocate stroke shapes onto other, unlettered parts of this page."""
    rng = np.random.default_rng(seed)
    masks = []
    for region in evidence["regions"]:
        l, t, r, b = region["box"]
        mask = np.uint8(unpack(region["flags"], (b - t, r - l)) & 8 != 0)
        if mask.sum() > 64:
            masks.append(mask)
    side = min(*image.size, 256)
    if side < 160:
        return
    boxes = evidence["avoid"]
    used = []
    for _ in range(limit * 20):
        shape = _stencil(rng, masks)
        h, w = shape.shape
        x, y = int(rng.integers(6, image.width - w - 5)), int(rng.integers(6, image.height - h - 5))
        if any(x < r + 5 and y < b + 5 and x + w > l - 5 and y + h > t - 5 for l, t, r, b in (*boxes, *used)):
            continue
        a = min(image.width - side, max(0, x + (w - side) // 2))
        b = min(image.height - side, max(0, y + (h - side) // 2))
        reference = np.asarray(image.crop((a, b, a + side, b + side)))
        mask = np.zeros((side, side), np.uint8)
        mask[y - b : y - b + h, x - a : x - a + w] = shape
        ink = mask > 0
        mask = visual_quality._dilate(ink, int(rng.choice([3, 5, 7])))
        if reference[mask].std(axis=0).mean() < 4:
            continue
        source = reference.copy()
        source[ink] = 255 if reference[mask].mean() < 128 else 0
        used.append((x, y, x + w, y + h))
        yield reference, source, mask
        if len(used) == limit:
            break


def _negatives(reference, source, mask, view, rng):
    """Make retention of old ink, smearing and a misaligned patch observable.

    Just comparing two inpainting methods can teach a preference for any
    sharp detail, including the original word, on a smooth background.
    """
    alpha = float(rng.uniform(0.1, 1.0))
    ghost = cv2.addWeighted(reference, 1 - alpha, source, alpha, 0)
    blur = reference.copy()
    if rng.random() < 0.5:
        blur[mask] = np.median(reference[mask], axis=0)
    else:
        blur[mask] = cv2.GaussianBlur(reference, (0, 0), rng.uniform(1, 9))[mask]
    copy = reference.copy()
    copy[mask] = np.roll(reference, tuple(rng.integers(-10, 11, size=2)), (0, 1))[mask]
    correct = view.features(reference).tolist()
    for bad in (ghost, blur, copy):
        if loss(reference, bad, mask) > 2:
            yield {
                "kind": "repair",
                "label": "contrast",
                "values": [correct, view.features(bad).tolist()],
                "winner": 0,
            }


def examples(image, evidence, seed, restore, limit=8, *, for_training=False):
    """Train on the same LaMa/classical choice available in real repairs."""
    rng = np.random.default_rng(seed)
    for index, (reference, source, mask) in enumerate(samples(image, evidence, seed, limit)):
        view = visual_quality.Repair(source, mask, np.zeros_like(mask))
        if not view.valid:
            continue
        if for_training and index < limit // 2:
            yield from _negatives(reference, source, mask, view, rng)
        telea = cv2.inpaint(source, np.uint8(mask), 3, cv2.INPAINT_TELEA)
        navier = cv2.inpaint(source, np.uint8(mask), 3, cv2.INPAINT_NS)
        learned = source.copy()
        learned[mask] = restore(source, mask)[mask]
        # Match the offered order: Telea can be retried with LaMa, and
        # a LaMa fill can be challenged by Navier-Stokes. One GPU pass
        # supplies both comparisons. Validation counts independent pages.
        candidates = (telea, learned, navier)
        errors = [loss(reference, image, mask) for image in candidates]
        features = [view.features(image).tolist() for image in candidates]
        for i in (0, 1):
            a, b = errors[i : i + 2]
            # Close calls are poor training targets. On held-out art even
            # a small loss can veto promotion, but a near tie cannot earn it.
            if abs(a - b) < max(0.75, 0.05 * min(a, b)) and (for_training or b <= a):
                continue
            yield {
                "kind": "repair",
                "label": "reference",
                "values": features[i : i + 2],
                "winner": int(b < a),
                "loss": [a, b],
            }
