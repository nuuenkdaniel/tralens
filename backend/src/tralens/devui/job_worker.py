"""Owned private-viewer process; model initialization occurs only after upload."""
import ctypes
import json
import os
from pathlib import Path
import resource
import signal
import sys


def main(request):
    # Linux parent-death handling prevents inference continuing after viewer loss.
    parent=os.getppid()
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGKILL,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_PDEATHSIG')
    if os.getppid()!=parent or parent==1:raise RuntimeError('viewer parent disappeared')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))

    resource.setrlimit(resource.RLIMIT_FSIZE,(512*1024**2,512*1024**2))
    doc=json.loads(request.read_bytes())
    policy = doc['job']['options'].get('reconstruction_policy')
    gpu_enabled = policy == 'sdxl' or (policy == 'auto' and doc['config'].get('sdxl_config'))
    lama_config = doc['config'].get('reconstruction_config')
    if (not gpu_enabled and doc['job']['options'].get('mode') == 'render'
            and policy in ('auto', 'lama') and lama_config):
        with Path(lama_config).open('rb') as stream:
            data = stream.read(16385)
        if len(data) <= 16384:
            lama = json.loads(data)
            gpu_enabled = lama.get('backend') == 'lama-onnx-512' and lama.get('device') == 'cuda'
    if not gpu_enabled and not doc['config'].get('device', 'cpu').startswith('gpu:'):
        resource.setrlimit(resource.RLIMIT_AS,(12*1024**3,12*1024**3))
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from tralens.devui.server import Config,execute_job
    from tralens.translation.workflow import _atomic_json
    config=doc['config']
    for key in ('root','model_root','fonts','manga_reread_model','reconstruction_config','text_mask_model','crop_reader_model','sdxl_config'):
        if config.get(key) is not None:config[key]=Path(config[key])
    job=doc['job']
    for key in ('directory','image'):job[key]=Path(job[key])
    # A dense page can spend over a minute in OCR before the next model request.
    # Allow a longer idle window when OCR and artwork repair both run on CPU.
    local_keep_alive = 180 if config.get('device') == 'cpu' and not gpu_enabled else 60
    result=execute_job(Config(**config),job,local_keep_alive=local_keep_alive)
    _atomic_json(job['directory']/'worker-result.json',result)
