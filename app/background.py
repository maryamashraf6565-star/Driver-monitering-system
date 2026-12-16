"""
background.py
-------------
Runs ONE slow model (YOLO, hands, face recognition) in its own thread, so the video loop does
not have to wait for it. The models do their work outside Python, so they really run in parallel.

    worker = Background(slow_function)
    worker.start(frame)          # does nothing if the previous job is still running
    done, result = worker.poll() # (True, result) once per finished job, else (False, None)

The result belongs to a frame of a moment ago (about 0.1 s), which is fine: every warning in this
project needs 1 second or more.
"""

from concurrent.futures import ThreadPoolExecutor


class Background:
    def __init__(self, function):
        self._function = function
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._job = None

    @property
    def busy(self):
        return self._job is not None

    def start(self, *args):
        if self._job is None:
            self._job = self._pool.submit(self._function, *args)

    def poll(self):
        if self._job is None or not self._job.done():
            return False, None
        job, self._job = self._job, None
        return True, job.result()          # an error inside the thread is raised here, not hidden

    def close(self):
        self._pool.shutdown(wait=True)     # let a running job finish before the model is closed
