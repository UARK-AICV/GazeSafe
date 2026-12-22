import json
from pathlib import Path
import subprocess
import numpy as np

def _json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


class VideoStream:
    """Only the current montage is retained; ffmpeg stdout/stderr stay visible."""
    def __init__(self, path, fps, width=1280, height=960, *, retain_spool=True):
        self.deferred = None
        if Path(path).exists():
            raise FileExistsError(path)
        self.width, self.height, self.frames = width, height, 0
        command = [
            'ffmpeg', '-nostdin', '-n', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
            '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-threads', '1', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def append(self, image):
        if self.deferred is not None:
            return self.deferred.append(image)
        image = np.asarray(image)
        if image.shape != (self.height, self.width, 3) or image.dtype != np.uint8:
            raise ValueError('Invalid RGB montage shape/type')
        self.process.stdin.write(np.ascontiguousarray(image).tobytes())
        self.frames += 1

    def close(self):
        if self.deferred is not None:
            return self.deferred.close()
        if self.process.stdin and not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        code = self.process.wait()
        if code:
            raise RuntimeError(f'ffmpeg exited {code}; partial recording retained')
        if not self.frames:
            raise RuntimeError('No temporal frames recorded')


def _pose(view):
    positions, orientations = view.get_world_poses()
    return np.r_[positions[0], orientations[0]].astype(float)
