"""Each page gets fresh OCR evidence while sharing the native GPU models."""
import os
import socket
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from tralens.ocr import chapter_session as session


class ChapterSessionTests(unittest.TestCase):
    def test_prediction_crops_and_turned_text_use_one_predictor(self):
        pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        polygon = np.array([[1, 2], [3, 4]], dtype=np.int16)
        engine = Mock()
        engine.predict.return_value = [{'dt_polys': [polygon], 'rec_texts': ['字']}]
        engine.paddlex_pipeline.text_rec_model.return_value = [{'rec_text': '字', 'rec_score': .99}]
        client, worker = socket.socketpair()
        with client, patch.dict(os.environ, {session.FD: str(client.fileno())}), patch(
                'tralens.ocr.detection.create_paddle_ocr', return_value=engine) as create:
            # Use a thread to exercise the actual binary channel with a synthetic predictor.
            thread = threading.Thread(target=session.serve, args=(worker.detach(),))
            thread.start()
            try:
                for image in ('/first.png', pixels[:, ::-1]):
                    reader = session.ChapterPredictor({'device': 'gpu:0'})
                    result, = reader.predict(image, return_word_box=True)
                    np.testing.assert_array_equal(result['dt_polys'][0], polygon, strict=True)
                    reader.close()
                np.testing.assert_array_equal(engine.predict.call_args.args[0], pixels[:, ::-1])
                self.assertEqual(reader.paddlex_pipeline.text_rec_model([pixels])[0]['rec_text'], '字')
                create.assert_called_once_with(device='gpu:0')
            finally:
                client.close()
                thread.join(5)
            self.assertFalse(thread.is_alive())
