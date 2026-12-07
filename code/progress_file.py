"""Tiny helper: standalone scripts report progress to the monitor's 'Now running' panel via logs/progress/<name>.json."""
import json, os, time
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "progress")


class Progress:
    def __init__(self, name, label, total, unit="item"):
        os.makedirs(_DIR, exist_ok=True)
        self.path = os.path.join(_DIR, f"{name}.json")
        self.d = dict(label=label, total=total, unit=unit, done=0, item="", pid=os.getpid(), started=time.time())
        self._write()

    def update(self, done, item=""):
        self.d.update(done=done, item=item); self._write()

    def _write(self):
        tmp = self.path + ".tmp"; json.dump(self.d, open(tmp, "w")); os.replace(tmp, self.path)
