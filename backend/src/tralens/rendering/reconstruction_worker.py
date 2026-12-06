"""Standalone installed-runtime entry point. No downloads and no upstream code."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import time


def inputs(directory):
    """Recheck decoded transport bytes before importing the native model parser."""
    import numpy as np
    from PIL import Image
    source = str(Path(__file__).resolve().parents[2])
    if source not in sys.path:
        sys.path.insert(0, source)
    from tralens.rendering import reconstruction as rec
    try:
        doc=json.loads((directory/'request.json').read_bytes());config=doc['config'];req=doc['request']
        with Image.open(directory/'input.png') as image:
            rec.require(image.mode=='RGB' and max(image.size)<=512,'invalid worker crop')
            rgb=np.asarray(image).copy()
        masks=[]
        for name in ('mask','commit','protected'):
            with Image.open(directory/(name+'.png')) as image:
                rec.require(image.mode=='L' and image.size==(rgb.shape[1],rgb.shape[0]),'invalid worker mask')
                values=np.asarray(image)
                rec.require(np.isin(values,[0,255]).all(),'nonbinary worker mask')
                masks.append(values!=0)
        rec.validate(req,rgb,*masks)
        rec.require(req['model']==rec.model_identity(config),'worker model binding mismatch')
        return config,req,rgb,masks[0]
    except (ValueError,KeyError,TypeError,OSError) as error:
        (directory/'binding-error.json').write_text(json.dumps({'error':str(error)}))
        raise rec.BindingError('worker input binding failure') from error


def model_bytes(directory, config, verified_stamp=None):
    # The session owns the verified weights. Recheck the file if it changes.
    with Path(config['model']).open('rb') as weights:
        stat = os.fstat(weights.fileno())
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if stamp == verified_stamp:
            return None, stamp
        if (config['sha256'] == '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6'
                and stat.st_size == 208044816):
            model = weights.read(stat.st_size + 1)
            if len(model) == stat.st_size and hashlib.sha256(model).hexdigest() == config['sha256']:
                return model, stamp
    (directory/'binding-error.json').write_text(json.dumps({'error':'model bytes changed'}))
    raise ValueError('model bytes changed before worker inference')


def predict(session, rgb, mask):
    import numpy as np
    h,w=mask.shape
    # Reflect masked lettering as masked too. Zero mask padding would expose
    # mirrored source glyphs to the model as known context.
    image=np.pad(rgb,((0,512-h),(0,512-w),(0,0)),mode='symmetric')
    removal=np.pad(mask,((0,512-h),(0,512-w)),mode='symmetric')
    feed={}
    for value in session.get_inputs():
        if value.type!='tensor(float)' or len(value.shape)!=4 or value.shape[0] not in (1,'batch'):
            raise ValueError('unexpected LaMa input type/batch')
        if value.shape[1:]==[3,512,512]:feed[value.name]=image.transpose(2,0,1)[None].astype(np.float32)/255
        elif value.shape[1:]==[1,512,512]:feed[value.name]=removal[None,None].astype(np.float32)
        else:raise ValueError('unexpected LaMa input contract '+str(value.shape))
    if len(feed)!=2:raise ValueError('two model inputs required')
    outputs=session.run(None,feed)
    if len(outputs)!=1 or outputs[0].shape!=(1,3,512,512) or not np.isfinite(outputs[0]).all():
        raise ValueError('invalid LaMa output contract')
    return np.clip(outputs[0][0].transpose(1,2,0)[:h,:w],0,255)


def set_limits(device):
    if device not in ('cpu', 'cuda'):
        raise ValueError('unsupported LaMa worker device')
    if device == 'cpu':
        resource.setrlimit(resource.RLIMIT_AS,(6*1024**3,6*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**2,8*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))


def open_session(ort, model, req, device):
    options=ort.SessionOptions();options.intra_op_num_threads=req['limits']['threads'];options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    providers = ['CPUExecutionProvider']
    if device == 'cuda':
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDA LaMa requires onnxruntime-gpu in the configured Python runtime')
        providers = [('CUDAExecutionProvider', {'use_tf32': '0', 'cudnn_conv_algo_search': 'HEURISTIC',
                      'cudnn_conv_use_max_workspace': '0', 'gpu_mem_limit': str(req['limits']['gpu_arena_bytes'])})]
    session=ort.InferenceSession(model,sess_options=options,providers=providers)
    if device == 'cuda' and session.get_providers()[0] != 'CUDAExecutionProvider':
        raise RuntimeError('CUDA LaMa could not initialize the GPU provider')
    session.disable_fallback()
    return session


def run_region(directory, device, cache, *, cpu_after_oom=False):
    import numpy as np
    from PIL import Image
    config,req,rgb,mask=inputs(directory)
    if config.get('device', 'cpu') != ('cuda' if cpu_after_oom else device):
        raise ValueError('LaMa worker device does not match the validated configuration')
    import onnxruntime as ort
    key = (config, req['limits'])
    reused = bool(cache)
    load = 0.
    if reused and cache['key'] != key:
        raise ValueError('LaMa session configuration changed')
    model, stamp = model_bytes(directory, config, cache.get('stamp'))
    if reused:
        session = cache['session']
    else:
        started = time.monotonic()
        session = open_session(ort, model, req, device)
        load = time.monotonic() - started
        cache.update(key=key, session=session)
    cache['stamp'] = stamp
    del model
    started = time.monotonic()
    prediction=predict(session,rgb,mask)
    # Reflect before padding so both predictions see the same native context.
    # Averaging also reduces directional streaks across monochrome screen tones.
    mirrored=predict(session,rgb[:,::-1],mask[:,::-1])[:,::-1]
    prediction=(prediction+mirrored)*.5
    views=['native','horizontal_reflection']
    result=prediction.astype(np.uint8)
    elapsed=time.monotonic()-started
    Image.fromarray(result).save(directory/'output.png')
    (directory/'result.json').write_text(json.dumps({'request_revision':req['revision'],
        'output_pixels_sha256':hashlib.sha256(str((result.dtype.str,result.shape)).encode()+result.tobytes()).hexdigest(),
        'model_sha256':config['sha256'],'backend':'lama-onnx-512','runtime':ort.__version__,
        **({'fallback_reason':'cuda_out_of_memory'} if cpu_after_oom else {}),
        'providers':session.get_providers(),'session_reused':reused,'load_seconds':load,'inference_seconds':elapsed,
        'views':views,'output_minimum':float(prediction.min()),'output_maximum':float(prediction.max()),
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'pid':os.getpid()}))


def main(directory, device="cpu"):
    set_limits(device)
    seconds = 90 if device == 'cuda' else 30
    resource.setrlimit(resource.RLIMIT_CPU,(seconds,seconds))
    run_region(directory, device, {})


def cuda_oom(error):
    message = str(error).lower()
    if 'bfcarena::allocaterawinternal' in message and 'smaller than requested bytes' in message:
        return True
    return any(marker in message for marker in ('cudaerroroutofmemory', 'cuda_error_out_of_memory',
        'cuda failure 2: out of memory', 'cudnn_status_alloc_failed', 'cublas_status_alloc_failed',
        'failed to allocate memory for requested buffer'))


def serve(fd, device):
    cpu_after_oom = device == 'cpu-after-cuda-oom'
    if cpu_after_oom:
        device = 'cpu'
    set_limits(device)
    signal.signal(signal.SIGXCPU, signal.SIG_DFL)
    inherited_soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    seconds = 90 if device == 'cuda' else 30
    cache = {}
    with socket.socket(fileno=fd) as channel, channel.makefile('rb') as requests:
        for line in requests:
            directory = Path(json.loads(line))
            usage = resource.getrusage(resource.RUSAGE_SELF)
            limit = math.ceil(usage.ru_utime + usage.ru_stime) + seconds
            for cap in (inherited_soft, hard):
                if cap != resource.RLIM_INFINITY:
                    limit = min(limit, cap)
            resource.setrlimit(resource.RLIMIT_CPU, (limit, hard))
            try:
                run_region(directory, device, cache, cpu_after_oom=cpu_after_oom)
            except Exception as error:
                (directory/'worker-error.txt').write_text(str(error)[:1500])
                channel.sendall(b'M' if device == 'cuda' and cuda_oom(error) else b'E')
                return
            channel.sendall(b'K')


def warmup(model_path, threads):
    import numpy as np
    import onnxruntime as ort
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        return 1
    weights = Path(model_path).read_bytes()
    if hashlib.sha256(weights).hexdigest() != '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6':
        raise ValueError('LaMa warmup checkpoint changed')
    limits = {'threads': threads, 'gpu_arena_bytes': 2*1024**3}
    try:
        session = open_session(ort, weights, {'limits': limits}, 'cuda')
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        predict(session, np.zeros((32, 32, 3), dtype=np.uint8), mask)
    except Exception as error:
        if cuda_oom(error):
            print('LaMa GPU busy during warmup; page workers will retry on CPU if needed.', flush=True)
            return 75
        raise
    print(f'LaMa CUDA cache ready at {os.environ["CUDA_CACHE_PATH"]}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(warmup(sys.argv[1], int(sys.argv[2])))
