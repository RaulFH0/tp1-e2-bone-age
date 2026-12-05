"""Fila automatica de experimentos TP2 para multiplas GPUs."""

import os
import sys
import json
import time
import subprocess

from pathlib import Path
from datetime import datetime
from collections import deque


TP2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = TP2_DIR.parent
WORKER = TP2_DIR / "modelos" / "queue_worker.py"

REQUIRED_FILES = (
    "completed.json",
    "summary.json",
    "configuration.json",
    "history.json",
    "best_model.pt",
    "predictions_dev.csv",
)


def timestamp():
    return datetime.now().isoformat(timespec="seconds")


def config_id(task):

    return (
        f"{task['architecture']}_"
        f"{task['strategy']}_"
        f"{task.get('image_size', 224)}_"
        f"{task.get('augmentation_id', 'aug_main')}"
    )


def task_id(task):
    return f"{config_id(task)}__seed_{task['seed']}"


def run_directory(task):

    return (
        Path(task["output_dir"])
        / "development"
        / config_id(task)
        / f"seed_{task['seed']}"
    )


def is_completed(task):

    directory = run_directory(task)

    if not all(
        (directory / name).is_file()
        for name in REQUIRED_FILES
    ):
        return False

    try:

        summary = json.loads(
            (directory / "summary.json").read_text(
                encoding="utf-8"
            )
        )

        return (
            summary["config_id"] == config_id(task)
            and summary["seed"] == task["seed"]
            and summary["phase"] == "development"
            and summary["epochs"] == task.get("epochs", 5)
            and summary["batch_size"] == task.get("batch_size", 16)
            and summary["train_images"] == 11350
            and summary["dev_images"] == 1261
        )

    except (OSError, ValueError, KeyError):
        return False


def preserve_incomplete(task):

    directory = run_directory(task)

    if not directory.exists():
        return

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destination = directory.with_name(
        f"{directory.name}_interrupted_{stamp}"
    )

    directory.rename(destination)

    print(
        "Execucao anterior preservada:",
        destination,
        flush=True,
    )


def write_status(path, status):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            status,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    os.replace(temporary, path)


def main():

    queue_file = Path(sys.argv[1])

    settings = json.loads(
        queue_file.read_text(encoding="utf-8-sig")
    )

    tasks = settings["tasks"]
    gpus = settings.get("gpus", [0, 1])

    log_dir = Path(settings["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    status_path = log_dir / "queue_status.json"

    ids = [task_id(task) for task in tasks]

    if len(ids) != len(set(ids)):
        raise ValueError("Experimentos duplicados na fila.")

    if len(gpus) != len(set(gpus)) or not gpus:
        raise ValueError("Lista de GPUs invalida.")

    pending = deque()
    active = {}
    status = {}

    for task in tasks:

        name = task_id(task)

        if is_completed(task):

            status[name] = {
                "status": "completed",
                "reused": True,
            }

        else:

            pending.append(task)

            status[name] = {
                "status": "pending",
            }

    write_status(status_path, status)

    print("=== FILA AUTOMATICA TP2 ===")
    print("Experimentos:", len(tasks))
    print("Pendentes:", len(pending))
    print("GPUs:", gpus)

    start = time.perf_counter()

    while pending or active:

        for gpu in gpus:

            if gpu in active:

                item = active[gpu]
                process = item["process"]

                code = process.poll()

                if code is None:
                    continue

                task = item["task"]
                name = task_id(task)

                success = (
                    code == 0 and is_completed(task)
                )

                status[name].update({
                    "status": (
                        "completed" if success else "failed"
                    ),
                    "returncode": code,
                    "finished_at": timestamp(),
                    "duration_seconds": (
                        time.perf_counter() - item["start"]
                    ),
                })

                print(
                    f"GPU {gpu} | {name} | "
                    f"{status[name]['status']}",
                    flush=True,
                )

                del active[gpu]

                write_status(status_path, status)

            if gpu not in active and pending:

                task = pending.popleft()
                name = task_id(task)

                preserve_incomplete(task)

                env = os.environ.copy()

                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
                env["PYTHONUNBUFFERED"] = "1"

                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"

                env["TP2_IMAGE_CACHE"] = settings[
                    "cache_dir"
                ]

                env["PYTHONPATH"] = (
                    str(TP2_DIR)
                    + os.pathsep
                    + env.get("PYTHONPATH", "")
                )

                stamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                log_path = (
                    log_dir / f"{name}_{stamp}.log"
                )

                with open(log_path, "w") as log:

                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(WORKER),
                            json.dumps(task),
                        ],
                        cwd=REPO_DIR,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )

                active[gpu] = {
                    "process": process,
                    "task": task,
                    "start": time.perf_counter(),
                }

                status[name] = {
                    "status": "running",
                    "gpu": gpu,
                    "pid": process.pid,
                    "log": str(log_path),
                    "started_at": timestamp(),
                }

                write_status(status_path, status)

                print(
                    f"GPU {gpu} | INICIADO | {name}",
                    flush=True,
                )

        if pending or active:
            time.sleep(5)

    completed = sum(
        item["status"] == "completed"
        for item in status.values()
    )

    failed = sum(
        item["status"] == "failed"
        for item in status.values()
    )

    print("\n=== RESUMO FINAL DA FILA ===")
    print("Concluidos:", completed)
    print("Falhas:", failed)
    print(
        "Tempo total minutos:",
        round((time.perf_counter() - start) / 60, 2),
    )

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
