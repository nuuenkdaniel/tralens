"""Explicit crop-bound direct reconstruction, with isolated local model execution.

No model search, acquisition, source-code imports, or deployment-rights inference.
Predicted pixels are candidates, never a recovery of unknowable original artwork.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from ..translation.contracts import canonical, revision


MODEL_SHA256 = '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6'
MODEL_BYTES = 208044816
POLICY = 'bound_crop_reconstruction_v1'


class BindingError(ValueError):
    """Integrity failure, never aesthetic uncertainty or retry authorization."""


def require(value,message):
    if not value:raise BindingError(message)


def pixels_hash(array):
    return hashlib.sha256(str((array.dtype.str,array.shape)).encode()+array.tobytes()).hexdigest()


def lama_threads(config):
    threads = config.get('threads', 2)
    require(type(threads) is int and 1 <= threads <= 4, 'LaMa threads must be an integer from 1 to 4')
    return threads


def model_identity(config):
    identity = {key:config.get(key) for key in ('backend','sha256','config_revision')}
    if config.get('backend') == 'lama-onnx-512' and 'threads' in config:
        identity['threads'] = lama_threads(config)
    if config.get('backend') == 'lama-onnx-512' and config.get('device', 'cpu') != 'cpu':
        require(config['device'] == 'cuda', 'unsupported LaMa device')
        identity['device'] = 'cuda'
    if config.get('prefill'):
        identity['prefill'] = config['prefill']
    return identity


@lru_cache(maxsize=128)
def _file_digest(path, signature):
    """Avoid rereading unchanged multi-gigabyte weights on each page preflight."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def _asset_signature(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _sdxl_identity(model, assets):
    signatures = {file: _asset_signature(file) for file in assets}
    cache = os.environ.get('TRALENS_SDXL_VERIFICATION_CACHE')
    if cache:
        key = revision([str(model), Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                        {str(f.relative_to(model)): sig for f, sig in signatures.items()}])
        try:
            saved = json.loads(Path(cache).read_bytes())
            if (isinstance(saved, dict) and saved.get('key') == key and isinstance(saved.get('identity'), str)
                    and len(saved['identity']) == 64 and all(c in '0123456789abcdef' for c in saved['identity'])):
                return saved['identity']
        except (OSError, ValueError):
            pass
    identity = revision({str(f.relative_to(model)): _file_digest(f, sig) for f, sig in signatures.items()})
    require(all(_asset_signature(f) == sig for f, sig in signatures.items()), 'SDXL assets changed during verification')
    if cache:
        from ..storage import atomic_bytes
        atomic_bytes(cache, json.dumps({'key': key, 'identity': identity}).encode(), replace_owned=True)
    return identity


def configuration(path, policy=None, *, reader_device=None):
    """Validate explicit operator config and bytes before any upstream inference."""
    if policy == 'auto':
        # Reader jobs supply configured paths directly. CLI manifests resolve
        # model config paths relative to the manifest, just like SDXL assets.
        entries = {} if path is None else path
        if not isinstance(entries, dict):
            manifest = Path(entries).expanduser().absolute()
            require(manifest.is_file() and manifest.stat().st_size <= 16384, 'invalid Auto manifest')
            entries = json.loads(manifest.read_bytes())
            require(isinstance(entries, dict), 'Auto manifest must contain model config paths')
            require(all(isinstance(value, str) and value for value in entries.values()),
                    'Auto manifest values must be local config paths')
            entries = {key: manifest.parent/value for key, value in entries.items()}
        require(entries.keys() <= {'lama', 'sdxl'}, 'unknown Auto model')
        return dict(backend='auto', models={key: configuration(value, key)
                    for key, value in entries.items() if value})
    path=Path(path).expanduser().absolute()
    require(path.is_file() and path.stat().st_size<=16384,'explicit reconstruction configuration required')
    config=json.loads(path.read_bytes())
    if config.get('backend') == 'sdxl-inpaint':
        require(policy in (None, 'sdxl'), 'inpainting configuration does not match selection')
        require(set(config) == {'backend', 'model', 'python'}, 'invalid SDXL configuration')
        model = (path.parent/config['model']).absolute()
        python = (path.parent/config['python']).absolute()
        require(python.is_file() and os.access(python, os.X_OK), 'SDXL Python runtime unavailable')
        index = model/'model_index.json'
        require(index.is_file() and json.loads(index.read_bytes()).get('_class_name') == 'StableDiffusionXLInpaintPipeline',
                'local SDXL inpainting pipeline required')
        files = [model/component/filename for component, filename in (
            ('unet','diffusion_pytorch_model.fp16.safetensors'), ('vae','diffusion_pytorch_model.fp16.safetensors'),
            ('text_encoder','model.fp16.safetensors'), ('text_encoder_2','model.fp16.safetensors'))]
        require(all(f.is_file() for f in files), 'incomplete SDXL fp16 weights')
        assets = sorted(set(files) | set(model.rglob('*.json')) | set(model.rglob('*.txt')))
        identity = _sdxl_identity(model, assets)
        return dict(backend='sdxl-inpaint', model=str(model), python=str(python), sha256=identity,
                    config_revision=revision(config))
    require(policy != 'sdxl', 'inpainting configuration does not match selection')
    require(set(config) - {'threads', 'device'} == {'backend','model','sha256','python','use_scope'}
        and config['backend']=='lama-onnx-512' and config['sha256']==MODEL_SHA256
        and config['use_scope']=='private-noncommercial-evaluation', 'unsupported reconstruction configuration/scope')
    lama_threads(config)
    require(config.get('device', 'auto') in ('cpu', 'cuda', 'auto'), 'unsupported LaMa device')
    model=Path(config['model']);python=Path(config['python'])
    require(model.is_absolute() and model.is_file() and not model.is_symlink()
        and model.stat().st_size==MODEL_BYTES,'explicit pinned LaMa model unavailable')
    require(hashlib.sha256(model.read_bytes()).hexdigest()==MODEL_SHA256,'reconstruction model digest mismatch')
    require(python.is_absolute() and python.is_file() and os.access(python,os.X_OK),'explicit reconstruction runtime unavailable')
    configured_revision = revision(config)
    selected = reader_device or os.environ.get('TRALENS_READER_LAMA_DEVICE')
    if selected and config.get('device') != 'cpu':
        require(selected in ('cpu', 'cuda'), 'invalid reader LaMa device')
        config = {**config, 'device': selected}
    elif config.get('device') == 'auto':
        config = {**config, 'device': 'cpu'}
    return {**config,'config_revision':configured_revision,'model_bytes':MODEL_BYTES,
        'provenance':'Carve/LaMa-ONNX@c3c0c9e468934d62e79c329e35d82dd09ff8c444; upstream checkpoint chain unresolved',
        'commercial_or_distribution_clearance':False}


def lama_cuda_cache():
    base = Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')
    return base/'tralens/lama-cuda'


def prepare_reader_lama(path):
    config = configuration(path, 'lama', reader_device='cuda')
    device = 'cpu'
    if config.get('device') == 'cuda':
        cache = lama_cuda_cache()
        worker = Path(__file__).with_name('reconstruction_worker.py')
        try:
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            entry = 'import runpy,sys; sys.exit(runpy.run_path(sys.argv[1])["warmup"](sys.argv[2], int(sys.argv[3])))'
            run = subprocess.run([config['python'], '-c', entry, str(worker), config['model'], str(lama_threads(config))],
                                 env={**os.environ, 'CUDA_CACHE_PATH': str(cache)}, timeout=120, check=False)
            if run.returncode in (0, 75):
                device = 'cuda'
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f'LaMa warmup unavailable: {error}', flush=True)
    os.environ['TRALENS_READER_LAMA_DEVICE'] = device
    print(f'LaMa reader device: {device}', flush=True)


def request(source,binding,bounds,crop,inference,commit,protected,*,attempt,model=None):
    require(crop.dtype==np.uint8 and crop.ndim==3 and crop.shape[2]==3,'RGB original crop required')
    h,w=crop.shape[:2];x,y,r,b=bounds
    require(0<w<=512 and 0<h<=512 and [r-x,b-y]==[w,h]
        and 0<=x<r<=source['size'][0] and 0<=y<b<=source['size'][1],'crop/page transform invalid')
    require(all(m.dtype==bool and m.shape==(h,w) for m in (inference,commit,protected)), 'typed local masks required')
    require(commit.any() and not (commit & ~inference).any() and not (commit & protected).any(),
        'commit support escapes inference mask or overwrites protected output')
    require(binding.get('member_ids') and binding.get('request_revision') and binding.get('text'), 'source-bound translation required')
    evidence={'policy':POLICY,'source':source,'binding':binding,'bounds':list(bounds),'origin':[x,y],
        'original_crop':pixels_hash(crop),'inference_mask':pixels_hash(inference),'commit_mask':pixels_hash(commit),
        'protected_mask':pixels_hash(protected),'attempt':attempt,'seed':0,'model':model,
        'parameters':{'padding':'symmetric image AND mask to 512; no resize','mask_one':'remove'},
        'limits':{'seconds':30,'address_space_bytes':6*1024**3,'cpu_seconds':30,'threads':2},
        'generated_art_is_speculative':True}
    if model and model.get('backend') == 'lama-onnx-512':
        evidence['limits']['threads'] = lama_threads(model)
        if model.get('device') == 'cuda':
            # The CUDA driver reserves virtual address space beyond the CPU worker limit.
            evidence['limits'] = dict(device='cuda', seconds=90, cpu_seconds=90,
                                      threads=lama_threads(model), gpu_arena_bytes=2*1024**3)
    if model and model.get('backend') == 'sdxl-inpaint':
        evidence.update(seed=42, parameters={'padding':'symmetric to 1024', 'steps':25, 'strength':0.78, 'guidance':6},
                        limits={'seconds':120, 'device':'cuda'})
    return {**evidence,'revision':revision(evidence)}


def validate(req,crop,inference,commit,protected):
    expected=request(req['source'],req['binding'],req['bounds'],crop,inference,commit,protected,attempt=req['attempt'],model=req.get('model'))
    require(req==expected,'stale reconstruction request/pixel/mask binding')


def compose(req,crop,inference,commit,protected,result):
    validate(req,crop,inference,commit,protected)
    require(type(result) is dict and result.get('request_revision')==req['revision'],'foreign reconstruction result')
    candidate=result.get('pixels')
    require(type(candidate) is np.ndarray and candidate.dtype==np.uint8 and candidate.shape==crop.shape,
        'invalid reconstruction output shape/type')
    output=crop.copy();output[commit]=candidate[commit]
    require(np.array_equal(output[~commit],crop[~commit]) and np.array_equal(output[protected],crop[protected]),
        'reconstruction composition outside declared support')
    return output


@dataclass
class Budget:
    maximum_calls:int=8
    maximum_seconds:float=120
    calls:int=0
    seconds:float=0

    def available(self):return self.calls<self.maximum_calls and self.seconds<self.maximum_seconds


def wide_lama(backend, source, binding, bounds, crop, inference, commit, protected, budget, *, long_strip=False):
    """Repair a wide painted region in overlapping native-resolution windows."""
    h,w = commit.shape
    limit = 1724 if long_strip and min(h,w)<=512 else 896
    if (source is None or backend is None or max(h,w)<=512 or max(h,w)>limit
            or not budget.available()):
        return None
    if backend.config.get('backend')=='auto':
        config = backend.config['models'].get('lama')
        if not config:
            return None
        backend = LocalReconstruction(config,backend.worker)
    if backend.config.get('backend')!='lama-onnx-512':
        return None
    def starts(length, axis):
        if length <= 512:
            return [0]
        if length > 896:
            # Up to four windows, each overlapping the next by at least 108 pixels.
            count = 1 + (length-512+403)//404
            return np.linspace(0, length-512, count, dtype=int).tolist()
        # A few pixels of extra context should not cost a second inference.
        # Keep the entire repair and a clear margin inside one native tile.
        offset = (length - 512) // 2
        if length <= 544:
            occupied = commit.any(axis=axis)
            if not occupied[:offset+12].any() and not occupied[offset+500:].any():
                return [offset]
        return [0, length-512]

    tiles = [(x,y,min(x+512,w),min(y+512,h)) for y in starts(h, 1)
             for x in starts(w, 0) if commit[y:y+512,x:x+512].any()]
    if not tiles or len(tiles)>budget.maximum_calls-budget.calls:
        return None
    accum = np.zeros(crop.shape,np.float32)
    weights = np.zeros(commit.shape,np.float32)
    revisions = []
    started = time.monotonic()
    try:
        for x,y,r,b in tiles:
            seconds = budget.maximum_seconds-budget.seconds-(time.monotonic()-started)
            if seconds <= 0:
                return None
            area = np.s_[y:b,x:r]
            part = crop[area]
            masks = inference[area],commit[area],protected[area]
            coords = [bounds[0]+x,bounds[1]+y,bounds[0]+r,bounds[1]+b]
            req = request(source,binding,coords,part,*masks,attempt=0,model=model_identity(backend.config))
            budget.calls += 1
            result = backend.reconstruct(req,part,*masks,timeout=min(seconds,req['limits']['seconds']))
            repaired = compose(req,part,*masks,result)
            # Prefer the prediction with more real context at internal tile edges.
            xx = np.arange(r-x); yy = np.arange(b-y)
            wx = np.minimum(xx+1 if x else 64, r-x-xx if r<w else np.full(r-x,64))
            wy = np.minimum(yy+1 if y else 64, b-y-yy if b<h else np.full(b-y,64))
            weight = np.minimum(wy[:,None],wx[None,:]).clip(1,64)*masks[1]
            accum[area] += repaired*weight[:,:,None]
            weights[area] += weight
            revisions.append(req['revision'])
    finally:
        budget.seconds += time.monotonic()-started
    require(np.all(weights[commit]>0),'tiled reconstruction failed to cover source ink')
    output = crop.copy()
    output[commit] = np.rint(accum[commit]/weights[commit,None]).astype(np.uint8)
    return output,revisions


class CudaOutOfMemory(RuntimeError):
    pass


class PageLamaWorker:
    """One sequential ONNX session, created on the first learned repair."""
    def __init__(self):
        self.process = None
        self.channel = None
        self.cpu_after_oom = False

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None

    def run(self, python, worker, device, env, directory, timeout):
        deadline = time.monotonic() + timeout
        if device == 'cuda':
            if not self.cpu_after_oom:
                try:
                    return self._run(python, worker, device, env, directory, timeout)
                except CudaOutOfMemory:
                    self.cpu_after_oom = True
            device = 'cpu-after-cuda-oom'
            env = {**env, 'CUDA_VISIBLE_DEVICES': ''}
        self._run(python, worker, device, env, directory, deadline - time.monotonic())

    def _run(self, python, worker, device, env, directory, timeout):
        deadline = time.monotonic() + timeout
        try:
            if self.process is None:
                self.channel, child = socket.socketpair()
                with child:
                    entry = 'import runpy,sys; runpy.run_path(sys.argv[1])["serve"](int(sys.argv[2]),sys.argv[3])'
                    self.process = subprocess.Popen(
                        [python, '-c', entry, str(worker), str(child.fileno()), device],
                        env=env, pass_fds=(child.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('LaMa deadline elapsed')
            self.channel.settimeout(remaining)
            self.channel.sendall(json.dumps(str(directory)).encode('ascii') + b'\n')
            reply = self.channel.recv(1)
            if reply == b'M' and device == 'cuda':
                raise CudaOutOfMemory('LaMa CUDA allocation failed')
            if reply != b'K':
                if (directory/'binding-error.json').exists():
                    raise BindingError('reconstruction worker rejected input binding')
                detail = directory/'worker-error.txt'
                raise RuntimeError(detail.read_text() if detail.exists() else 'LaMa worker exited before returning a result')
        except TimeoutError as error:
            self.close()
            raise subprocess.TimeoutExpired(str(worker), timeout) from error
        except BaseException:
            self.close()
            raise


@contextmanager
def page_backend(config):
    worker = PageLamaWorker()
    try:
        yield LocalReconstruction(config, worker) if config else None
    finally:
        worker.close()


class LocalReconstruction:
    def __init__(self,config,worker=None):
        self.config=config
        self.worker=worker

    def reconstruct(self,req,crop,inference,commit,protected,*,timeout=30):
        validate(req,crop,inference,commit,protected)
        require(req.get('model')==model_identity(self.config),'request/model configuration mismatch')
        if self.worker is None and self.config.get('device') == 'cuda':
            with page_backend(self.config) as backend:
                return backend.reconstruct(req,crop,inference,commit,protected,timeout=timeout)
        # Each native session is in a killable process; no parser/model lifetime
        # survives timeout/OOM. Inputs/outputs use PNG and JSON, never pickle.
        with tempfile.TemporaryDirectory(prefix='tralens-reconstruct-') as directory:
            directory=Path(directory)
            Image.fromarray(crop).save(directory/'input.png')
            Image.fromarray(inference.astype(np.uint8)*255).save(directory/'mask.png')
            Image.fromarray(commit.astype(np.uint8)*255).save(directory/'commit.png')
            Image.fromarray(protected.astype(np.uint8)*255).save(directory/'protected.png')
            (directory/'request.json').write_text(canonical({'request':req,'config':self.config}))
            worker=Path(__file__).with_name('reconstruction_worker.py')
            threads = str(req['limits'].get('threads', 2))
            env={**os.environ,'OMP_NUM_THREADS':threads,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':threads,
                'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
            if self.config['backend'] == 'sdxl-inpaint':
                from ..ocr.chapter_session import release_gpu
                release_gpu()
                worker = worker.with_name('sdxl_worker.py')
                # Numeric Compose users may have no passwd entry. PyTorch's
                # default cache name looks it up even during eager inference.
                cache_root = Path(env.get('XDG_CACHE_HOME') or directory)
                env.setdefault('TORCHINDUCTOR_CACHE_DIR', str(cache_root / 'torchinductor'))
            elif self.config.get('device') == 'cuda':
                env['CUDA_CACHE_PATH'] = str(lama_cuda_cache())
            else:
                env['CUDA_VISIBLE_DEVICES'] = ''
            start=time.monotonic()
            limit = min(req['limits']['seconds'], timeout)
            if self.worker is not None and self.config['backend'] == 'lama-onnx-512':
                self.worker.run(self.config['python'], worker, self.config.get('device', 'cpu'), env, directory, limit)
            else:
                if self.worker is not None:
                    # Let diffusion use the full GPU budget before starting SDXL.
                    self.worker.close()
                entry='import runpy,sys,pathlib; runpy.run_path(sys.argv[1])["main"](pathlib.Path(sys.argv[2]), *sys.argv[3:])'
                result=subprocess.run([self.config['python'],'-c',entry,str(worker),str(directory)],env=env,
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=limit,check=False)
                if result.returncode:
                    if (directory/'binding-error.json').exists():
                        raise BindingError('reconstruction worker rejected input binding')
                    raise RuntimeError(self.config['backend']+' worker failed (exit '+str(result.returncode)+'): '+result.stderr.decode(errors='replace')[-1500:])
            with Image.open(directory/'output.png') as image:
                require(image.mode=='RGB' and image.size==(crop.shape[1],crop.shape[0]),'invalid worker output image')
                output=np.asarray(image).copy()
            meta=json.loads((directory/'result.json').read_bytes())
            require(type(meta) is dict and meta.get('request_revision')==req['revision'] and meta.get('model_sha256')==self.config['sha256']
                and meta.get('output_pixels_sha256')==pixels_hash(output),
                'worker output binding changed')
            return {**meta,'pixels':output,'wall_seconds':time.monotonic()-start}


def outline_strength(crop, repaired, commit, *, relative=False):
    """Measure stroke-aligned contrast, optionally subtracting adjacent paint contrast."""
    import cv2

    def gradient(image):
        rgb = image.astype(np.float32)
        return np.stack((cv2.Sobel(rgb, -1, 1, 0, scale=.125),
                         cv2.Sobel(rgb, -1, 0, 1, scale=.125)), axis=-1)

    ink = gradient(crop)
    channel_strength = np.linalg.norm(ink, axis=-1)
    channel = channel_strength.argmax(axis=2)
    y, x = np.indices(commit.shape)
    normal = ink[y, x, channel]
    magnitude = channel_strength.max(axis=2)
    binary = commit.astype(np.uint8)
    band = cv2.dilate(binary, np.ones((3, 3), np.uint8)) != 0
    edges = band & (magnitude >= 15)
    if edges.sum() < 32:
        return None if relative else 0.
    # A highlight or panel line passing through a stroke can dominate its
    # residual. Prefer stroke edges next to observable, low-texture artwork.
    known = (cv2.dilate(binary, np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    coverage = cv2.blur(known, (21, 21))
    surrounding = cv2.blur(magnitude * known, (21, 21))
    quiet = edges & (coverage > .12) & (surrounding < 3 * coverage)
    if quiet.sum() >= 32:
        edges = quiet
    grad = gradient(repaired)
    if not relative:
        projected = (grad[edges] * normal[edges, None, :]).sum(axis=-1)
        response = np.abs(projected).max(axis=1) / magnitude[edges]
        return float(np.minimum(response, 25).mean())
    y, x = np.nonzero(edges)
    direction = normal[edges] / magnitude[edges, None]

    def contrast(y, x):
        projected = (grad[y, x] * direction[:, None, :]).sum(axis=-1)
        return np.minimum(np.abs(projected).max(axis=1), 25)

    center = contrast(y, x)
    # Raw contrast can increase when LaMa restores paint texture. A ghost
    # concentrates that contrast on the old glyph rather than on its flanks.
    dx, dy = np.rint(3 * direction).astype(int).T
    h, w = commit.shape
    left, right = (x-dx).clip(0, w-1), (x+dx).clip(0, w-1)
    top, bottom = (y-dy).clip(0, h-1), (y+dy).clip(0, h-1)
    valid = (commit[y, x] & commit[top, left] & commit[bottom, right]
             & (x >= abs(dx)) & (x < w-abs(dx)) & (y >= abs(dy)) & (y < h-abs(dy)))
    if valid.sum() < 32:
        return None
    flanks = .5 * (contrast(top, left) + contrast(bottom, right))
    return float((center - flanks)[valid].mean())


def review_outline(router, req, result, crop, inference, commit, protected, budget, deadline):
    """Compare a suspect SDXL repair with one budgeted LaMa alternative."""
    if (not router or router.config.get('backend') != 'auto'
            or (req.get('model') or {}).get('backend') != 'sdxl-inpaint'
            or 'lama' not in router.config['models']):
        return req, inference, result
    initial = compose(req, crop, inference, commit, protected, result)
    strength = outline_strength(crop, initial, commit)
    audit = dict(sdxl_request_revision=req['revision'], sdxl_outline=strength,
                 selected='sdxl-inpaint', status='below_threshold')
    result = {**result, 'outline_review': audit}
    from . import line_continuity
    bridges = line_continuity.bridges(crop, inference | protected, commit)
    initial_line_error = line_continuity.error(initial, bridges) if bridges else 0.
    if bridges:
        audit.update(line_crossings=len(bridges), sdxl_line_error=initial_line_error)
    if strength < 1.5 and initial_line_error < 4:
        return req, inference, result
    if not budget.available() or deadline <= time.monotonic():
        audit['status'] = 'budget_exhausted'
        return req, inference, result

    import cv2
    # Hide the antialiased fringe from LaMa. Only original commit pixels
    # can reach the output, including when this region was a tile.
    context = inference
    binary = commit.astype(np.uint8)
    neighborhood = np.ones((3, 3), np.uint8)
    boundary = commit & (cv2.erode(binary, neighborhood) == 0)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, neighborhood)
    # Tight, high-contrast cutouts already end at the ink edge. A wider
    # inference hole would also hide the art that should continue through it.
    if boundary.any() and np.mean(contrast[boundary] >= 24) < .75:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        expanded = cv2.dilate(binary, kernel) != 0
        context = inference | (expanded & ~protected)
    lama = LocalReconstruction(router.config['models']['lama'], router.worker)
    retry = request(req['source'], req['binding'], req['bounds'], crop, context, commit, protected,
                    attempt=req['attempt'], model=model_identity(lama.config))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        audit['status'] = 'budget_exhausted'
        return req, inference, result
    budget.calls += 1
    audit['lama_request_revision'] = retry['revision']
    try:
        answer = lama.reconstruct(retry, crop, context, commit, protected, timeout=remaining)
        alternate = compose(retry, crop, context, commit, protected, answer)
    except BindingError:
        raise
    except (RuntimeError, OSError, MemoryError, subprocess.SubprocessError) as error:
        audit.update(status='retry_failed', error=str(error)[:500])
        return req, inference, result
    alternative = outline_strength(crop, alternate, commit)
    audit.update(status='compared', lama_outline=alternative)
    reason = None
    if strength - alternative >= max(.35, .2 * strength):
        reason = 'weaker_outline'
    if bridges:
        other_line_error = line_continuity.error(alternate, bridges)
        audit['lama_line_error'] = other_line_error
        if reason is None and initial_line_error - other_line_error >= max(2., .2 * initial_line_error):
            if alternative <= max(1.5, strength + .35):
                reason = 'line_continuity'
            else:
                excess = outline_strength(crop, alternate, commit, relative=True)
                audit['lama_outline_above_surroundings'] = excess
                if excess is not None and excess <= 0:
                    reason = 'line_continuity'
    if reason:
        audit['reason'] = reason
        audit['selected'] = 'lama-onnx-512'
        return retry, context, {**answer, 'outline_review': audit}
    if bridges and initial_line_error >= 4:
        from . import stroke_repair
        refined = stroke_repair.refine(crop, commit, inference | protected, initial)
        if refined is not None:
            refined_error = line_continuity.error(refined, bridges)
            if initial_line_error - refined_error >= max(2., .2 * initial_line_error):
                audit.update(reason='preserved_paint', refined_line_error=refined_error,
                             sdxl_output_pixels_sha256=pixels_hash(result['pixels']))
                result = {**result, 'pixels': refined, 'output_pixels_sha256': pixels_hash(refined)}
    return req, inference, result


def region_backend(backend, crop, mask, *, prefer_structure=False):
    """Choose using only surviving pixels immediately around the lettering."""
    if backend is None or backend.config.get('backend') != 'auto':
        return backend
    import cv2

    models = backend.config['models']
    if not models or not mask.any():
        return None
    binary = mask.astype(np.uint8)
    outer = cv2.dilate(binary, np.ones((25, 25), np.uint8))
    inner = cv2.dilate(binary, np.ones((7, 7), np.uint8))
    ring = outer > inner
    choice = 'lama'
    if ring.sum() >= 32:
        pixels = crop[ring].astype(np.float32)
        spread = (np.percentile(pixels, 90, axis=0) - np.percentile(pixels, 10, axis=0)).max()
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        edge_fraction = np.mean(cv2.Canny(gray, 45, 110)[ring] != 0)
        if spread <= 12 and edge_fraction < 0.012:
            return None
        # Prefer structure completion for ink and screen tones. Diffusion is
        # reserved for broad holes amid varied paint without strong contours.
        width = cv2.distanceTransform(binary, cv2.DIST_L2, 3).max()
        if (not (prefer_structure and 'lama' in models) and width >= 5
                and np.median(np.ptp(pixels, axis=1)) >= 20
                and spread >= 32 and edge_fraction < 0.10 and 'sdxl' in models):
            choice = 'sdxl'
    if choice == 'sdxl':
        return LocalReconstruction({**models[choice], 'prefill': 'classical_context'}, backend.worker)
    return LocalReconstruction(models[choice], backend.worker) if choice in models else None


# Existing callers may inject the LaMa worker by its original name.
LocalLama = LocalReconstruction
