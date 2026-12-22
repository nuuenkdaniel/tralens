"""Keep the translation queue ahead of the optional GPU learner."""

import os
import sqlite3
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from . import store


def read_plan(directory):
    from .capture import FILE, MAX_PLAN

    path = directory / "run" / FILE
    try:
        if not path.is_symlink() and path.is_file() and path.stat().st_size <= MAX_PLAN:
            return path.read_bytes()
    except OSError:
        return None
    finally:
        with suppress(OSError):
            path.unlink(missing_ok=True)


def _busy():
    # Computer may also be running a game. Missing nvidia-smi is normal in
    # some minimal containers; the CUDA worker still checks its own provider.
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        free, load = map(int, output.splitlines()[0].split(","))
        return free < 4096 or load > 65
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return False


def run_idle(library):
    config = library.app.config
    if not store.available(config) or library.wake.is_set():
        return
    try:
        with library.db() as db:
            if (
                not store.needs_training(db)
                and not db.execute("SELECT 1" + store.ELIGIBLE + " LIMIT 1").fetchone()
            ):
                return
        if library.wake.wait(2) or _busy():
            return
        _launch(library, config)
    except (OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        print(f"Background review unavailable ({type(exc).__name__}).", file=sys.stderr)
        library.wake.wait(30)


def _launch(library, config):
    from ..devui import process_launcher
    from ..rendering.reconstruction import lama_cuda_cache

    command = [
        sys.executable,
        "-c",
        "from tralens.learning.worker import main; main()",
        str(library.path),
        str(config.reconstruction_config),
        str(config.root_storage_bytes),
        config.frontier_provider,
    ]
    entry = 'import runpy,sys; runpy.run_path(sys.argv[1])["main"](sys.argv[2:])'
    pause = library.app.root / "queue.paused"
    with TemporaryDirectory(prefix="tralens-learner-") as tmp:
        env = dict(
            os.environ,
            TMPDIR=tmp,
            PYTHONPATH=str(Path(__file__).resolve().parents[2]),
            CUDA_CACHE_PATH=str(lama_cuda_cache()),
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
        )
        process = subprocess.Popen(
            [sys.executable, "-c", entry, process_launcher.__file__, *command],
            stdin=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        start = time.monotonic()
        try:
            process.stdin.write(b"G")
            process.stdin.close()
            while process.poll() is None:
                if (
                    library.stopped.is_set()
                    or pause.exists()
                    or library.wake.wait(0.2)
                    or library.app.active is not None
                    or time.monotonic() - start > 1800
                ):
                    return
            if process.returncode:
                library.wake.wait(30)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
