import json
import pathlib
import shutil
import tempfile
import unittest
import torch
from brainsnn_video.checkpoint_replay import pixel_chunks, write_mp4
from brainsnn_video.v2_lab import inspect_clip


class ReplayTests(unittest.TestCase):
    def test_pixel_stream_has_no_dropped_frames(self):
        data=torch.rand(13,3,54,96)
        chunks=list(pixel_chunks(data[:2],data,chunk=4))
        self.assertEqual([len(c) for c in chunks],[4,4,4,1])
        self.assertTrue(torch.equal(torch.cat(chunks),data))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"requires ffmpeg")
    def test_encode_native_future(self):
        data=torch.rand(12,3,54,96)
        with tempfile.TemporaryDirectory() as td:
            path=pathlib.Path(td)/"future.mp4"
            r=write_mp4(pixel_chunks(data[:2],data),path,12,12)
            decoded=inspect_clip(path)
            self.assertEqual(decoded["sha256"],r["sha256"])
            self.assertEqual(decoded["frames"],12)
            self.assertEqual((decoded["width"],decoded["height"]),(96,54))


if __name__=="__main__":
    unittest.main()
