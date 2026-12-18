"""Evaluate independent, locked test policies in isolated processes on one node.

Only explicit workers=2..4 restrict each child to one of the verified devices.
Every policy still runs the original 100 episodes in a fresh process. Training
and timing commands using the same runs directory can share exclusive().
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys

from dashboard_data import _json
from txt_eval import _one, _safe_tag, _source


HERE = Path(__file__).resolve().parent
GPU = re.compile(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}")


@contextmanager
def exclusive(root):
    """Prevent overlapping cooperating drivers on this runs root, including resume."""
    import fcntl
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("Expected a real runs directory")
    fd = os.open(root/".experiment.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another experiment is active in {root}") from exc
        yield
    finally:
        os.close(fd)


def _cuda_uuids(count):
    # Lazy imports let the server test the orchestration without PyTorch.
    import torch
    from probe_links import cuda_identifier, query
    if torch.cuda.device_count() != count:
        raise RuntimeError(f"Expected exactly {count} visible CUDA device(s)")
    return [query(cuda_identifier(i), ("uuid",)).get("uuid") for i in range(count)]


def _assigned(root):
    assigned = [v.strip() for v in os.environ.get("VLA_GPU_UUIDS", "").split(",")]
    cards = _json(root/"hardware"/"topology.json").get("devices", [])
    if (len(assigned) != 4 or len(set(assigned)) != 4 or not all(GPU.fullmatch(u) for u in assigned)
            or len(cards) != 4 or {c.get("logical"): c.get("uuid") for c in cards} != dict(enumerate(assigned))
            or _cuda_uuids(4) != assigned):
        raise RuntimeError("Check CUDA logical order, VLA_GPU_UUIDS and hardware/topology.json")
    return assigned


def _worker():
    # CUDA was masked by the scheduler *before* this interpreter started.
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if (not GPU.fullmatch(device) or device != os.environ.get("VLA_GPU_UUIDS")
            or _cuda_uuids(1) != [device]):
        raise RuntimeError("Evaluation worker did not see precisely its assigned GPU")
    from evaluate_pickcube import main
    sys.argv = [str(HERE/"evaluate_pickcube.py"), *sys.argv[2:]]
    main()


def _launch(folder, ckpt, actor, device):
    args = [str(folder), "--checkpoint", ckpt]
    args.extend(["--eval-actor", str(actor)] if actor is not None else ["--base-only"])
    print("Independent test", folder.name, flush=True)
    if device is None:
        subprocess.run([sys.executable, str(HERE/"evaluate_pickcube.py"), *args], check=True)
    else:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, VLA_GPU_UUIDS=device)
        subprocess.run([sys.executable, str(HERE/"parallel_eval.py"), "--worker", *args],
                       check=True, env=env)


def _matches(config, ckpt, actor):
    recorded = config.get("actor")
    return (config.get("checkpoint") == ckpt and "actor" in config and
            ((actor is None and recorded is None) or
             (actor is not None and isinstance(recorded, str)
              and Path(recorded).resolve() == actor.resolve())))


def _checked(folder, ckpt, actor, source):
    if (folder.is_symlink() or not folder.is_dir()
            or not _matches(_json(folder/"config.json"), ckpt, actor)):
        raise ValueError(f"Incompatible evaluation directory {folder}")
    row, issues = _one(folder, "test", folder.name)
    if issues or not row["valid"] or row["source"] != source:
        raise ValueError(f"Check evaluation {folder}: {issues or 'wrong actor source'}")
    return row


def run_targets(root: Path, ckpt: str, targets: dict[str, Path | None], workers: int = 1):
    """Return requested label -> verified on-disk label, reusing the same actor only.

    Call after selection is locked and all timing runs have stopped. The root lock
    cannot protect against unrelated jobs on other roots. Leave incomplete outputs
    in place for inspection. Never replace an existing evaluation on retry.
    """
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Set workers to an integer between 1 and 4")
    if not ckpt:
        raise ValueError("Specify a pinned checkpoint")
    root, ckpt = Path(root), str(ckpt)
    sources, jobs = {}, {}
    for label, actor in targets.items():
        if not isinstance(label, str) or not _safe_tag(label):
            raise ValueError("Invalid evaluation label")
        actor = Path(actor) if actor is not None else None
        source = _source({"actor": str(actor) if actor is not None else None})
        if not source or actor is not None and actor.resolve() != (root/source/"actor.pt").resolve():
            raise ValueError(f"Expected an actor from this experiment for {label}")
        sources[label] = source
        jobs.setdefault(source, (label, actor))
    if not jobs:
        return {}

    with exclusive(root):
        parent = root/"test"
        if parent.is_symlink():
            raise ValueError("Use a real test directory")
        parent.mkdir(exist_ok=True)
        done = {}
        initial = set()

        def accept(folder, source):
            row = _checked(folder, ckpt, jobs[source][1], source)
            initial.add(row["initial_hash"])
            if len(initial) != 1:
                raise ValueError("Initial observations disagree across evaluation targets")
            if source in done and row["success_bits"] != done[source]["success_bits"]:
                raise ValueError(f"Conflicting tests of the same actor: {source}")
            done.setdefault(source, row)

        # A canonical label with stale or partial results must not be silently
        # bypassed via an alias. Check every match before spending any GPU time.
        for folder in sorted(parent.iterdir()):
            if folder.name in sources:
                accept(folder, sources[folder.name])
            elif _safe_tag(folder.name) and folder.is_dir() and not folder.is_symlink():
                config = _json(folder/"config.json")
                source = _source(config)
                if source in jobs and _matches(config, ckpt, jobs[source][1]):
                    accept(folder, source)

        remaining = [source for source in jobs if source not in done]
        for source in remaining:
            actor = jobs[source][1]
            if actor is not None and not actor.is_file():
                raise FileNotFoundError(actor)
        if remaining:
            devices = [None] if workers == 1 else _assigned(root)[:workers]
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                pending = iter(remaining)
                active = {}

                def enqueue(device):
                    source = next(pending, None)
                    if source is not None:
                        label, actor = jobs[source]
                        folder = parent/label
                        job = pool.submit(_launch, folder, ckpt, actor, device)
                        active[job] = (device, folder, source)

                for device in devices:
                    enqueue(device)
                while active:
                    finished, _ = wait(active, return_when=FIRST_COMPLETED)
                    for job in finished:
                        job.result()
                        _, folder, source = active[job]
                        accept(folder, source)
                    # Keep at most one live child on each GPU. On a failed check,
                    # only in-flight tasks finish and no new targets are launched.
                    for job in finished:
                        enqueue(active.pop(job)[0])
        return {label: done[source]["tag"] for label, source in sources.items()}


if __name__ == "__main__":
    if sys.argv[1:2] != ["--worker"]:
        raise SystemExit("Use fast_study.py evaluate")
    _worker()
