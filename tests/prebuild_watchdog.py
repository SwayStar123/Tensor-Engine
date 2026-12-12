"""Imported first by the run's background build (`tests.prebuild`): it lives no longer than the run that started it.
Its stdin is a pipe from the run, which ends when the run does, however it ends (SIGKILL included); the build then kills
its process group: itself and every process it started. (A child the run forks without exec keeps the pipe open, so
the build outlives the run until that child ends; the run's pipe is not inherited across exec.)"""
import os
import subprocess
import sys
import threading


def _end_with_the_run():
    while os.read(0, 4096):        # the raw fd: a buffered read would abort the interpreter's exit when the build ends
        pass
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(os.getpid())], capture_output=True)
    else:
        os.killpg(0, 9)


threading.Thread(target=_end_with_the_run, daemon=True).start()
