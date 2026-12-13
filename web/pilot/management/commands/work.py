import fcntl
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.contrib.sessions.models import Session
from django.core.management.base import BaseCommand, CommandError
from django.db.models import F
from django.utils import timezone

from pilot.models import Attempts, Run


def read_output(path, maximum):
    # Only regular, bounded files created in this job may cross the parser boundary.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
            raise ValueError("Unexpected output")
        return stream.read(maximum + 1)


def process(run, revision):
    failed = "Não foi possível ler ou analisar estes arquivos. Confira o par GRO/XTC, o resíduo e a caixa periódica."
    with tempfile.TemporaryDirectory(prefix="sozlab-") as scratch:
        root = Path(scratch)
        inputs = root / "inputs"
        inputs.mkdir()
        for ext, field in [("gro", "topology"), ("xtc", "trajectory")]:
            path = inputs / ("system." + ext)
            if run.parameters["source"] == "demo":
                shutil.copyfile(settings.DEMO / ("demo." + ext), path)
            else:
                path.write_bytes(getattr(run, field))
        (root / "parameters.json").write_text(json.dumps(run.parameters))
        env = {"PATH": os.defpath, "HOME": scratch, "TMPDIR": scratch, "MPLCONFIGDIR": scratch, "MPLBACKEND": "Agg",
               "SOZLAB_REVISION": revision,
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            child = subprocess.run([sys.executable, str(settings.BASE.parent / "analyse.py")],
                                   cwd=root, env=env, timeout=120, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL)
            if child.returncode == 0:
                result = json.loads(read_output(root / "view.json", 1024**2))
                archive = read_output(root / "result.zip", 20 * 1024**2)
                Run.objects.filter(pk=run.pk).update(status="done", result=result, archive=archive,
                                                     topology=b"", trajectory=b"", error="")
                return
            if child.returncode == 2 and (root / "error.txt").is_file():
                failed = read_output(root / "error.txt", 1400).decode()[:350]
        except subprocess.TimeoutExpired:
            failed = "A análise excedeu dois minutos. Reduza a trajetória ou aumente o intervalo de amostragem."
    Run.objects.filter(pk=run.pk).update(status="failed", error=failed, topology=b"", trajectory=b"")


class Command(BaseCommand):
    help = "Process private SOZLab analyses on this workstation."

    def handle(self, *args, **options):
        with (settings.STATE / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CommandError("A SOZLab worker is already active") from exc
            Run.objects.filter(status="running", attempts__gte=2).update(status="failed", topology=b"", trajectory=b"",
                error="A estação interrompeu a análise duas vezes. Envie uma trajetória menor para tentar novamente.")
            Run.objects.filter(status="running").update(status="queued")
            revision = os.environ.get("SOZLAB_REVISION") or subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=settings.BASE, text=True).strip()
            purge_at = 0
            while True:
                if time.monotonic() >= purge_at:
                    Run.objects.filter(created__lt=timezone.now() - timedelta(days=7)).delete()
                    Attempts.objects.filter(started__lt=int(time.time()) - 86400).delete()
                    Session.objects.filter(expire_date__lt=timezone.now()).delete()
                    purge_at = time.monotonic() + 900
                run = Run.objects.filter(status="queued").defer("archive").order_by("created").first()
                if run is None:
                    time.sleep(1)
                    continue
                Run.objects.filter(pk=run.pk).update(status="running", attempts=F("attempts")+1)
                try:
                    process(run, revision)
                except Exception as exc:
                    self.stderr.write(f"Run {run.pk} failed ({type(exc).__name__})")
                    Run.objects.filter(pk=run.pk).update(status="failed", topology=b"", trajectory=b"",
                                                         error="Falha ao processar a análise na estação. Tente novamente.")
