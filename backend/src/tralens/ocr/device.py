"""Choose a reader OCR device before starting the queue or any page workers."""
import re
import subprocess
import sys


_PROBE = """
import sys
import paddle

if not paddle.is_compiled_with_cuda():
    sys.exit('installed Paddle runtime is CPU-only')
device = int(sys.argv[1].split(':')[1])
if device >= paddle.device.cuda.device_count():
    sys.exit('no visible CUDA device at the requested index')
value = paddle.to_tensor([1], place=paddle.CUDAPlace(device))
if (value + value).numpy().item() != 2:
    sys.exit('Paddle CUDA computation failed')
"""


def reader_device(requested):
    if requested == 'cpu':
        return 'cpu'
    if requested != 'auto' and not re.fullmatch(r'gpu:(0|[1-9][0-9]*)', requested):
        raise ValueError('OCR device must be auto, cpu or gpu:N')
    target = 'gpu:0' if requested == 'auto' else requested
    # Probe in a child: a failed CUDA initialization cannot crash the reader or
    # leave the web server holding GPU memory that belongs to the page worker.
    try:
        check = subprocess.run([sys.executable, '-c', _PROBE, target],
                               capture_output=True, text=True, timeout=60)
        if check.returncode == 0:
            return target
        detail = (check.stderr.strip().splitlines() or [f'probe exited {check.returncode}'])[-1]
    except subprocess.TimeoutExpired:
        detail = 'CUDA probe timed out'
    if requested != 'auto':
        raise ValueError(f'Requested Paddle OCR device {target} is unavailable: {detail}')
    print(f'Paddle OCR using CPU: {detail}', file=sys.stderr, flush=True)
    return 'cpu'
