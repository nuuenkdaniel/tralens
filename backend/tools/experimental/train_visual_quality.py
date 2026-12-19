"""Rebuild the small visual rankers from generated scenes only. No manga or reader data.

The sample command uses OpenCV and Pillow. The train command needs PyTorch,
which is not a runtime dependency. Run in a scratch directory with
PYTHONPATH pointing to backend/src and the path to this script in TRAIN.

    for task in repair lettering; do
        python "$TRAIN" sample "$task" "$task.npy"
        python "$TRAIN" train "$task" "$task.npy"
    done
    python "$TRAIN" export quality_weights.py

Review validation results before replacing tralens/rendering/quality_weights.py.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from tralens.rendering import visual_quality as v


def _scene(rng, h, w):
    """Colored gradients, flat tones, ink contours, dots and stochastic texture."""
    pick = rng.integers
    a, b = pick(0, 256, (2, 3))
    y, x = np.mgrid[:h, :w]
    t = (x / w * 0.65 + y / h * 0.35)[:, :, None]
    image = np.uint8(a + (b - a) * t * rng.choice([0.0, 0.25, 1.0]))
    for _ in range(pick(0, 8)):
        color = tuple(map(int, pick(0, 256, 3)))
        cv2.line(
            image,
            (0, int(pick(0, h))),
            (w, int(pick(0, h))),
            color,
            int(rng.choice([1, 2, 3, 6, 16, 40])),
            cv2.LINE_AA,
        )
    if rng.random() < 0.35:
        image = np.repeat(v._gray(image)[:, :, None], 3, axis=2)
        if rng.random() < 0.45:
            image[(x + pick(1, 4) * y) % pick(3, 8) == 0] //= 3
    noise = rng.normal(0, rng.choice([0, 1, 4, 12, 26]), (h, w, 1))
    return np.uint8(np.clip(image + noise, 0, 255))


def _repair(rng):
    h, w = 96, 144
    image = _scene(rng, h, w)
    ink = np.zeros((h, w), np.uint8)
    for x in range(16, 115, 32):
        for _ in range(rng.integers(3, 9)):
            line = rng.integers((x, 23), (x + 23, 73), (2, 2))
            cv2.line(ink, *line, 255, int(rng.integers(1, 6)), cv2.LINE_AA)
    shade = int(rng.choice([0, 255]))
    source = image.copy()
    if rng.random() < 0.5:
        source[v._dilate(ink > 100, 5)] = 255 - shade
    alpha = np.float32(ink[:, :, None]) / 255
    source = np.uint8(alpha * shade + (1 - alpha) * source)
    mask = v._dilate(ink > 30, int(rng.choice([3, 5, 7, 11])))
    measure = v.Repair(source, mask, np.zeros_like(mask))
    if not measure.valid:
        return
    smooth = v.interpolate(source, mask)
    flat = image.copy()
    flat[mask] = measure.mean
    candidates = [
        cv2.inpaint(source, np.uint8(mask), 3, cv2.INPAINT_NS),
        cv2.inpaint(source, np.uint8(mask), 4, cv2.INPAINT_TELEA),
        flat,
        smooth if smooth is not None else cv2.GaussianBlur(image, (9, 9), 3),
        cv2.addWeighted(image, 1.0, source, 0.0, float(rng.uniform(-16, 16))),
        np.roll(image, int(rng.integers(1, 12)), axis=0),
        cv2.GaussianBlur(image, (9, 9), float(rng.uniform(0.3, 4))),
        cv2.addWeighted(image, 0.8, source, 0.2, 0),
    ]
    # Ground truth is available only here. Score low-frequency color error
    # and lost line structure separately so a blurry solution is penalized.
    target = cv2.GaussianBlur(image, (5, 5), 1.1)
    edge = v._energy(v._gray(target))
    examples = []
    for candidate in candidates:
        estimate = source.copy()
        estimate[mask] = candidate[mask]
        blur = cv2.GaussianBlur(estimate, (5, 5), 1.1)
        loss = (
            cv2.absdiff(target, blur)[mask].mean()
            + cv2.absdiff(edge, v._energy(v._gray(blur)))[mask].mean()
            + 0.3 * cv2.absdiff(image, estimate)[mask].mean()
        )
        examples.append([*measure.features(estimate), np.log1p(loss)])
    return examples


def _lettering(rng):
    """Known paper masks and glyphs let us measure spill without using inferred boundaries."""
    pick = rng.integers
    h, w = 180, 248
    image = _scene(rng, h, w)
    paper = np.zeros((h, w), np.uint8)
    a, b = int(pick(46, 104)), int(pick(30, 74))
    x, y = w // 2, h // 2
    if rng.random() < 0.6:
        cv2.ellipse(paper, (x, y), (a, b), int(pick(-14, 15)), 0, 360, 1, -1)
    else:
        cv2.rectangle(paper, (x - a, y - b), (x + a, y + b), 1, -1)
    if rng.random() < 0.35:
        cv2.circle(paper, (x + a, y + b), int(pick(8, 48)), 0, -1)
    dark = rng.random() < 0.26
    tone = (0 if dark else 255) + int(rng.uniform(0, 44)) * (1 if dark else -1)
    if rng.random() < 0.48:
        edge = v._dilate(paper, int(rng.choice([3, 5])))
        image[edge] = 0 if not dark else 255
    opacity = rng.uniform(0.68, 1.0) if rng.random() < 0.55 else 1.0
    sheet = paper.astype(bool)
    image[sheet] = np.uint8(tone * opacity + image[sheet] * (1 - opacity))
    dx, dy = int(pick(-a // 5, a // 5)), int(pick(-b // 5, b // 5))
    bounds = (x + dx - a // 2, y + dy - b // 2, x + dx + a // 2, y + dy + b // 2)
    view = v.Paper(image, bounds)
    if not view.valid:
        return
    dist = cv2.distanceTransform(paper, cv2.DIST_L2, 5)
    fine = v._energy(v._gray(image))
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Mix narrow and broad letterforms. Keep the same words within each set.
    words = [''.join(rng.choice(list('abhqpnoLlMTkwi'), size=pick(2, 7))) for _ in range(pick(2, 7))]
    examples = []
    size = int(pick(14, 25))
    for k in range(7):
        n = int(pick(1, 4))
        count = (len(words) + n - 1) // n
        lines = [' '.join(words[i : i + count]) for i in range(0, len(words), count)]
        widths = [cv2.getTextSize(line, font, size / 34, 2)[0][0] for line in lines]
        sw, sh = max(widths) + 10, int(size * len(lines) + 10)
        glyphs = np.zeros((sh, sw), np.uint8)
        for i, (line, width) in enumerate(zip(lines, widths)):
            cv2.putText(
                glyphs, line, ((sw - width) // 2, 4 + int((i + 0.72) * size)), font, size / 34, 255, 2, cv2.LINE_AA
            )
        scale = min(rng.uniform(0.64, 1.05), (w - 4) / sw)
        if scale < 0.55:
            return
        core = cv2.resize(glyphs, (round(sw * scale), sh), interpolation=cv2.INTER_AREA)
        sh, sw = core.shape
        ink = 255 if dark else 0
        rgba = np.empty((sh, sw, 4), np.uint8)
        rgba[:, :, :3] = ink
        rgba[:, :, 3] = core
        if rng.random() < 0.55:
            rgba[:, :, :3] = (core if dark else 255 - core)[:, :, None]
            rgba[:, :, 3] = cv2.dilate(core, np.ones((5, 5), np.uint8))
            if rng.random() < 0.3:
                rgba[:, :, 3] = np.maximum(222, rgba[:, :, 3])
        move = rng.normal(0, (0.12 if k == 0 else 0.46), 2)
        left = int(np.clip(round(x + move[0] * a - sw / 2), 0, w - sw))
        top = int(np.clip(round(y + move[1] * b - sh / 2), 0, h - sh))
        area = np.s_[top : top + sh, left : left + sw]
        features = view.features(rgba, (left, top), size, scale)
        if features is None:
            return
        # Error uses the true balloon, including the rim and underlying artwork.
        active = rgba[:, :, 3] > 48
        glyph = core > 128
        spill = (dist[area][glyph] == 0).mean()
        collision = np.maximum(0.0, 1 - dist[area][glyph] / (0.24 * size)).mean()
        damage = np.sum((~sheet[area] & active) * (1 + fine[area] / 65)) / glyph.sum()
        offset = np.hypot(left + sw / 2 - x, top + sh / 2 - y) / size
        loss = 2.1 * spill + 1.5 * collision + 0.42 * damage + 0.18 * offset + 4 * (1 - scale) ** 2
        examples.append([*features, np.log1p(loss)])
    return examples


def _sample(seed, task):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    return _repair(rng) if task == 'repair' else _lettering(rng)


def sample(args):
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = pool.map(partial(_sample, task=args.task), range(args.count), chunksize=16)
        values = np.asarray([r for r in rows if r], dtype=np.float32)
    print('scenes, candidates, columns', values.shape)
    np.save(args.path, values)


def train(args):
    import torch
    from torch import nn

    torch.manual_seed(913)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name() if device.type == 'cuda' else device)
    data = torch.tensor(np.load(args.path), device=device)
    n = len(data) * 9 // 10
    features, target = data[:, :, :-1], data[:, :, -1]
    mu, sigma = features[:n].mean((0, 1)), features[:n].std((0, 1)).clamp_min(0.0001)
    x = ((features - mu) / sigma).clamp(-4, 4)
    model = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.Tanh(), nn.Linear(16, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    for epoch in range(60):
        for i in torch.randperm(n, device=device).split(256):
            score = model(x[i]).squeeze(-1)
            # Compare alternatives for the SAME scene. Keep the magnitude
            # calibrated so that a tiny win does not replace the incumbent.
            err = score - target[i]
            diff = err[:, :, None] - err[:, None, :]
            loss = torch.sqrt(0.01 + diff**2).mean() + 0.25 * err.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch == 44:
            opt.param_groups[0]['lr'] = 0.0015
    with torch.inference_mode():
        truth = target[n:]
        scores = model(x[n:]).squeeze(-1)
        a, b = torch.triu_indices(scores.shape[1], scores.shape[1], 1)
        gap = truth[:, a] - truth[:, b]
        order = ((scores[:, a] - scores[:, b]) * gap) > 0
        choice = scores.argmin(1, keepdim=True)
        print('scenes trained / reserved', n, len(data) - n, 'candidates', scores.shape[1])
        for margin in (0.1, 0.35, 0.6):
            valid = gap.abs() >= margin
            print('margin', margin, int(valid.sum()), 'pairs', order[valid].float().mean().item())
        print(
            'loss first / best / ranked',
            truth[:, 0].mean().item(),
            truth.amin(1).mean().item(),
            truth.gather(1, choice).mean().item(),
        )
        print('above target by >.35', (truth.gather(1, choice).flatten() > truth[:, 0] + 0.35).sum().item())

        # Emit only plain numeric parameters. No pickle or runtime model downloads.
        def vector(tensor):
            return '[' + ', '.join(f'{float(v):.6g}' for v in tensor.detach().cpu()) + ']'

        entries = [
            vector(mu),
            vector(sigma),
            '[\n' + ''.join('        ' + vector(row) + ',\n' for row in model[0].weight) + '    ]',
            vector(model[0].bias),
            vector(model[2].weight[0]),
            vector(model[2].bias),
        ]
        Path(args.task + '_weights.py').write_text(
            args.task.upper() + ' = (\n    ' + ',\n    '.join(entries) + ',\n)\n'
        )
        np.save(args.task + '_validation.npy', scores.cpu().numpy())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['sample', 'train', 'export'])
    cli.add_argument('task', choices=['repair', 'lettering'], nargs='?')
    cli.add_argument('path', type=Path)
    cli.add_argument('--count', type=int, default=16000)
    cli.add_argument('--workers', type=int, default=4)
    opts = cli.parse_args()
    if opts.action == 'export':
        header = '"""Generated by tools/experimental/train_visual_quality.py. Plain numbers, no model loader."""\n'
        opts.path.write_text(
            '\n'.join([header, Path('repair_weights.py').read_text(), Path('lettering_weights.py').read_text()])
        )
    elif not opts.task:
        cli.error('sample and train require a task')
    else:
        (sample if opts.action == 'sample' else train)(opts)
