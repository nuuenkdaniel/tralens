"""One interruptible idle job. All expensive inference happens outside SQLite."""

import hashlib
import json
import sqlite3
import sys
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..devui.import_pages import require_space, working_page
from ..rendering.preparation import source_rgb
from . import controls, store, synthetic, teacher, training
from .capture import pack, unpack
from .proposals import proposals


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def decode(data):
    with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as src:
        return source_rgb(src)


def _apply(page, accepted):
    if not accepted:
        return None, None
    result = page.copy()
    undo = []
    for pair in accepted:
        before = np.asarray(page.crop(pair.box))
        changed = np.any(before != np.asarray(pair.image), axis=2)
        if not np.array_equal(np.asarray(result.crop(pair.box))[changed], before[changed]):
            raise ValueError("Overlapping background edits")
        undo.append([pair.box, pack(before)])
        result.paste(pair.image, pair.box, Image.fromarray(changed))
    png = _png(result)
    restore = json.dumps({"final": _digest(png), "edits": undo}).encode()
    if len(restore) > 1024**2:
        raise ValueError("Undo exceeds the review budget")
    return png, restore


def revert(data, undo):
    plan = json.loads(undo)
    if plan["final"] != _digest(data):
        raise ValueError("This page has changed since the review.")
    image = decode(data)
    for box, values in plan["edits"]:
        x, y, r, b = box
        if not (0 <= x < r <= image.width and 0 <= y < b <= image.height):
            raise ValueError("Invalid review bounds")
        patch = unpack(values, (b - y, r - x, 3))
        image.paste(Image.fromarray(patch), box)
    return _png(image)


def _review(db, row, source, page, evidence, restore, provider, style):
    """Only consented ChatGPT jobs can send a review. Keep the current page on uncertainty."""
    # Past the daily limit keep running the same offline policy as Local GPU.
    # A partially sent vote gets no second chance after a worker restart.
    if row["teacher"] > 1:
        return "interrupted", [], [], []
    remote = row["teacher"] == 1 and provider == "chatgpt" and store.can_review(db)
    active = json.loads(row["active"])
    if not remote and not any(style in models for models in active.values()):
        return "collecting", [], [], []
    pairs = proposals(source, page, evidence["regions"], restore, teacher.MAX_PAIRS, teacher_review=remote)
    if not pairs:
        return "no_alternative", [], [], []
    if remote:

        def gate(remaining):
            store.reserve(db, row, remaining)

        try:
            decisions = teacher.compare(source, page, pairs, gate)
        except store.Ineligible:
            return "budget_or_cancelled", [], [], []
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            return "unavailable", [], [], []
        method = teacher.MODEL
    else:
        decisions = [
            {
                "vote": "candidate"
                if training.prefer(p.kind, p.features, active.get(p.kind, {}).get(style))
                else "abstain",
                "issues": [],
            }
            for p in pairs
        ]
        method = "local" if not row["teacher"] else "local_fallback"
    samples, changes = [], []
    for pair, vote in zip(pairs, decisions, strict=True):
        vote.update(unit=pair.unit, kind=pair.kind)
        if method == teacher.MODEL and pair.features is not None and vote["vote"] in ("candidate", "baseline"):
            samples.append(
                {
                    "kind": pair.kind,
                    "label": "astra",
                    "values": pair.features.tolist(),
                    "winner": int(vote["vote"] == "candidate"),
                }
            )
        if vote["vote"] == "candidate":
            changes.append(pair)
    return method, decisions, samples, changes


def _capacity(db, path, limit, growth):
    require_space(path, max(0, growth))
    blocks = db.execute("PRAGMA page_count").fetchone()[0] - db.execute("PRAGMA freelist_count").fetchone()[0]
    if blocks * db.execute("PRAGMA page_size").fetchone()[0] + growth > limit:
        raise ValueError("Review storage limit")


def process(db, row, restore, provider, path, limit):
    evidence = json.loads(row["evidence"])
    if evidence["final"] != _digest(row["final"]):
        raise ValueError("Stale visual evidence")
    source = decode(working_page(row["source"], row["mime"]))
    page = decode(row["final"])
    fingerprint = _digest(source.tobytes())
    # Reimporting the same pixels must not generate extra votes or teach on a
    # second copy of an example held out under a different title.
    if db.execute(
        "SELECT 1 FROM visual_reviews WHERE fingerprint=? AND page<>?", (fingerprint, row["page"])
    ).fetchone():
        with db:
            db.execute(
                "UPDATE visual_reviews SET state='duplicate',evidence=NULL WHERE page=? AND epoch=?",
                (row["page"], row["epoch"]),
            )
        return
    if source.size != page.size:
        raise ValueError("Mismatched review pages")
    small = np.asarray(source.resize((128, 128)))
    style = "color" if (np.ptp(small, axis=2) > 12).mean() > 0.025 else "mono"
    title = training.title_key(row["title"])
    samples = list(
        synthetic.examples(
            source, evidence, int(fingerprint[:16], 16), restore, for_training=not training.held_out(title)
        )
    )
    method, decisions, labels, changes = _review(db, row, source, page, evidence, restore, provider, style)
    samples.extend(labels)
    for item in samples:
        item["style"] = style
    report = {"method": method, "decisions": decisions, "changed": len(changes)}
    png, undo = _apply(page, changes)
    encoded = json.dumps(samples, allow_nan=False, separators=(",", ":"))
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute(
            "SELECT p.final" + store.ELIGIBLE + " AND v.page=? AND v.job=? AND v.epoch=?",
            (row["page"], row["job"], row["epoch"]),
        ).fetchone()
        if not current:
            return
        if current[0] != row["final"]:
            raise ValueError("Page updated during review")
        growth = len(encoded) + len(undo or b"") + len(png or current[0]) - len(current[0])
        _capacity(db, path, limit, growth)
        if png:
            db.execute("UPDATE pages SET final=?,updated=updated+1 WHERE id=?", (png, row["page"]))
        db.execute(
            """UPDATE visual_reviews SET state='done',evidence=NULL,report=?,examples=?,undo=?,
                     fingerprint=?,series=?,updated=unixepoch() WHERE page=?""",
            (json.dumps(report), encoded, undo, fingerprint, title, row["page"]),
        )
        db.execute("""UPDATE visual_reviews SET examples=NULL WHERE page IN (
                     SELECT page FROM visual_reviews WHERE examples IS NOT NULL
                     ORDER BY updated DESC,rowid DESC LIMIT -1 OFFSET 1024)""")


def train(db, device):
    settings = db.execute("SELECT * FROM learning_settings").fetchone()
    if settings["mode"] == "off" or settings["trained"] == settings["revision"]:
        return
    # Bounded rolling window of features. No images, account names, title
    # strings, OCR text, or provider credentials are model inputs.
    samples = []
    for row in db.execute("""SELECT fingerprint,series,examples FROM visual_reviews WHERE examples IS NOT NULL
                            ORDER BY updated DESC,rowid DESC LIMIT 1024"""):
        samples.extend(dict(s, page=row["fingerprint"], title=row["series"]) for s in json.loads(row["examples"]))
    fixed = list(controls.regression_set())
    safe, retired = training.audit(json.loads(settings["active"]), samples, fixed)
    active = {kind: dict(styles) for kind, styles in safe.items()}
    summary = {"retired": retired}
    for kind in training.DIMENSIONS:
        model, summary[kind] = training.evaluate(kind, samples, active.get(kind), device, fixed)
        if model:
            active.setdefault(kind, {}).update(model)
    previous = None
    if active != safe:
        previous = safe
    elif settings["previous"] is not None:
        earlier, _ = training.audit(json.loads(settings["previous"]), samples, fixed)
        if earlier != active:
            previous = earlier
    with db:
        db.execute(
            """UPDATE learning_settings SET previous=?,
                    active=?,result=?,trained=revision WHERE epoch=? AND revision=? AND mode!='off'""",
            (
                None if previous is None else json.dumps(previous),
                json.dumps(active),
                json.dumps(summary),
                settings["epoch"],
                settings["revision"],
            ),
        )


def run(db, path, weights, limit, provider):
    cv2.setNumThreads(2)
    restore = None
    while not (path.parent / "queue.paused").exists():
        if db.execute("SELECT 1 FROM pages WHERE status IN ('queued','running') LIMIT 1").fetchone():
            return
        row = db.execute(
            """SELECT v.*,p.source,p.mime,p.final,b.title,s.active"""
            + store.ELIGIBLE
            + " ORDER BY v.rowid LIMIT 1"
        ).fetchone()
        if not row:
            del restore
            train(db, "cuda")
            return
        if restore is None:
            restore = synthetic.Restorer(weights)
            if restore.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA unavailable for background learning")
        try:
            process(db, row, restore, provider, path, limit)
        # ONNX exposes driver-specific exception classes. Quarantine a bad
        # item here so one unreadable page cannot wedge a background queue.
        except Exception as exc:  # noqa: BLE001
            print(f"Skipped background review ({type(exc).__name__}).", file=sys.stderr)
            with db:
                db.execute(
                    "UPDATE visual_reviews SET state='failed',evidence=NULL WHERE page=? AND epoch=?",
                    (row["page"], row["epoch"]),
                )


def main():
    root, weights, limit, provider = sys.argv[1:]
    path = Path(root)
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        run(db, path, weights, int(limit), provider)
    finally:
        db.close()
