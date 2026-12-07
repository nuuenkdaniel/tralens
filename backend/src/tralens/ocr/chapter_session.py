"""Share only Paddle's native predictor between supervised GPU reader pages."""
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from types import SimpleNamespace

FD = 'TRALENS_CHAPTER_PADDLE_FD'
FIELDS = ('dt_polys', 'dt_scores', 'rec_polys', 'rec_texts', 'rec_scores', 'text_word_region',
          'rec_text', 'rec_score')


class ChapterSession:
    def __init__(self):
        self.chapter = self.process = self.socket = None

    def open(self, chapter):
        if self.process is None or self.chapter != chapter or self.process.poll() is not None:
            self.close()
            self.socket, child = socket.socketpair()
            launcher = Path(__file__).resolve().parents[1] / 'devui/process_launcher.py'
            entry = 'import runpy,sys;runpy.run_path(sys.argv[1])["main"](sys.argv[2:])'
            with child:
                fd = child.fileno()
                self.process = subprocess.Popen(
                    [sys.executable, '-c', entry, str(launcher), sys.executable, __file__, str(fd)],
                    pass_fds=(fd,), stdin=subprocess.PIPE, start_new_session=True,
                    env={**os.environ, 'OMP_NUM_THREADS':'2', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'2',
                         'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1'})
            with self.process.stdin as gate:
                gate.write(b'G')
            self.chapter = chapter
        return self.socket.fileno()

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.process.wait()
            self.process = None
        self.chapter = None


def _call(op, args, images=()):
    import numpy as np
    arrays = [np.ascontiguousarray(image) for image in images]
    if any(a.dtype != np.uint8 for a in arrays):
        raise ValueError('Paddle crop must be uint8')
    with Connection(os.dup(int(os.environ[FD]))) as channel:
        channel.send_bytes(json.dumps([op, args, [a.shape for a in arrays]]).encode())
        for a in arrays:
            channel.send_bytes(memoryview(a).cast('B'))
        def array_value(value):
            if '_array' in value:
                array = np.asarray(value['_array'], dtype=value['dtype'])
                return array[()] if value.get('scalar') else array
            return value
        result = json.loads(channel.recv_bytes(), object_hook=array_value)
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result['value']


class ChapterPredictor:
    def __init__(self, settings):
        _call('open', settings)
        self.paddlex_pipeline = SimpleNamespace(text_rec_model=self.recognize)

    def predict(self, image, **options):
        if isinstance(image, str):
            return _call('predict', [image, options])
        return _call('predict', [None, options], [image])

    def recognize(self, images):
        return _call('recognize', {}, images)

    def close(self):
        # Page data and the proxy die with the page. Only the native models stay warm.
        pass


def release_gpu():
    if FD in os.environ:
        _call('release', None)


def serve(fd):
    import numpy as np
    from tralens.ocr.detection import create_paddle_ocr
    def array_value(value):
        return {'_array': value.tolist(), 'dtype': value.dtype.str, 'scalar': isinstance(value, np.generic)}
    engine = current = None
    with Connection(fd) as channel:
        while True:
            try:
                op, args, shapes = json.loads(channel.recv_bytes())
            except EOFError:
                return
            try:
                images = [np.frombuffer(channel.recv_bytes(), np.uint8).reshape(shape) for shape in shapes]
                value = None
                if op == 'release' or (op == 'open' and current != args):
                    if engine is not None:
                        engine.close()
                        engine = current = None
                        import paddle
                        paddle.device.cuda.empty_cache()
                if op == 'open' and engine is None:
                    engine = create_paddle_ocr(**args)
                    current = args
                if op in ('predict', 'recognize'):
                    if op == 'predict':
                        path, options = args
                        pages = engine.predict(path if path is not None else images[0], **options)
                    else:
                        pages = engine.paddlex_pipeline.text_rec_model(images)
                    value = [{key: page[key] for key in FIELDS if key in page} for page in pages]
                    del pages
                reply = json.dumps({'value':value}, default=array_value).encode()
            except Exception as error:
                reply = json.dumps({'error':f'{type(error).__name__}: {error}'}).encode()
            channel.send_bytes(reply)


if __name__ == '__main__':
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024**2, 512 * 1024**2))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    serve(int(sys.argv[1]))
