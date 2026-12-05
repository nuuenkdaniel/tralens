"""Exercise Compose selection without requiring a host GPU, network, or daemon."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
DOCKER = """#!/bin/bash
echo "${COMPOSE_FILE:-base}|${TRALENS_GPU_IMAGE:-}|$*" >> calls
case "$1 $2" in
  'compose config')
    if [[ $3 == --images ]]; then echo "$BASE"; else env; fi ;;
  'info --format') [[ $HARDWARE == cdi ]] && echo nvidia.com/gpu=all || true ;;
  'image inspect') exit 1 ;;
  'run --rm')
    if [[ $* == *'/bin/sh'* ]]; then [[ $HARDWARE == legacy && $* == *'--gpus all'* ]]
    else [[ $CUDA == ok ]]; fi ;;
  'compose pull'|'compose up') exit 0 ;;
  *) exit 2 ;;
esac
"""


class ReaderImageSelectionTests(unittest.TestCase):
    def launch(self, hardware, cuda="ok", device="auto", base="registry.test/reader:dev", gpu=""):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            docker = work / "docker"
            docker.write_text(DOCKER)
            docker.chmod(0o755)
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", HARDWARE=hardware,
                       CUDA=cuda, BASE=base, TRALENS_OCR_DEVICE=device, TRALENS_GPU_IMAGE=gpu,
                       COMPOSE_FILE="compose.yml:mine.yml")
            result = subprocess.run([ROOT / "reader-up.sh"], cwd=work, env=env, capture_output=True)
            calls = (work / "calls").read_text().splitlines()
            return result.returncode, [row for row in calls if "|compose up" in row], [
                row for row in calls if "|compose pull" in row]

    def test_cdi_host_pulls_only_gpu_and_preserves_other_overrides(self):
        code, up, pulls = self.launch("cdi")
        self.assertEqual(code, 0)
        self.assertEqual(len(pulls), 1)
        for row in [*pulls, *up]:
            self.assertTrue(row.startswith("compose.yml:mine.yml:"))
            self.assertIn("compose.gpu-cdi.yml|registry.test/reader:dev-gpu|", row)
        self.assertEqual(len(up), 1)

    def test_cpu_host_and_explicit_cpu_never_pull_gpu(self):
        for hardware, device in [("cpu", "auto"), ("cdi", "cpu")]:
            code, up, pulls = self.launch(hardware, device=device)
            self.assertEqual(code, 0)
            self.assertEqual(len(up), 1)
            self.assertTrue(all(row.startswith("compose.yml:mine.yml||") for row in pulls + up))

    def test_legacy_runtime_accepts_separate_gpu_digest(self):
        code, up, _ = self.launch("legacy", base="cpu@sha256:abc", gpu="gpu@sha256:def")
        self.assertEqual(code, 0)
        self.assertIn("compose.gpu.yml|gpu@sha256:def|", up[0])

    def test_failed_cuda_probe_restores_cpu_compose_or_fails_if_required(self):
        code, up, _ = self.launch("cdi", cuda="failed")
        self.assertEqual(code, 0)
        self.assertEqual(len(up), 1)
        self.assertTrue(up[0].startswith("compose.yml:mine.yml|registry.test/reader:dev-gpu|"))
        code, up, _ = self.launch("cdi", cuda="failed", device="gpu:0")
        self.assertNotEqual(code, 0)
        self.assertEqual(up, [])
