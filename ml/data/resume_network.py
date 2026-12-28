"""Bounded network retries for interrupted model and slide transfers on Windows."""
from pathlib import Path
import subprocess
import sys
import time


def retry(kind, pid):
    import _winapi
    if kind == "slides":
        base = Path("data/camelyon17")
        args = ["ml.data.acquire", "slides"]
        marker = "Transfer interrupted. Rerun to resume."
    elif kind == "models":
        base = Path(".gated")
        args = ["ml.models.gated_store", "CONCH", "UNI"]
        marker = "Resume later"
    else:
        raise ValueError(kind)
    try:
        handle = _winapi.OpenProcess(0x00100000, False, int(pid))
    except OSError as exc:
        if exc.winerror != 87:
            raise
    else:
        try:
            _winapi.WaitForSingleObject(handle, _winapi.INFINITE)
        finally:
            _winapi.CloseHandle(handle)
    errors = base / "resume.err"
    deadline = time.monotonic()+24*3600
    while time.monotonic() < deadline:
        if not errors.read_text(errors="replace").strip().endswith(marker):
            return
        with (base / "resume.log").open("a") as log, errors.open("a") as err:
            print(time.ctime(), "Reconnecting after transfer failure", file=log, flush=True)
            print(time.ctime(), "Retrying", file=err, flush=True)
            rc = subprocess.call([sys.executable, "-u", "-m", *args], stdout=log, stderr=err)
        if rc == 0:
            return
        time.sleep(180)


if __name__ == "__main__":
    retry(*sys.argv[1:])
