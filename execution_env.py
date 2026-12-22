"""Minimal environment for benchmark test subprocesses. This is not a sandbox."""
import os


def test_process_env(workdir):
    allowed = ("PATH", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT",
               "LANG", "LC_ALL", "LC_CTYPE", "TZ")
    env = {name: os.environ[name] for name in allowed if name in os.environ}
    env.update(TMP=workdir, TEMP=workdir, TMPDIR=workdir, PYTHONIOENCODING="utf-8")
    return env
