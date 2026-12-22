"""Dataset generation: random permeability -> exact pressure, in parallel, cached.

Every sample has its own random stream, built from (dataset seed, sample index).
The data therefore does not depend on how many worker processes are used, and
two datasets with different seeds can never contain the same sample.

This module must not import torch: worker processes import it, and they should
stay light.
"""

import hashlib
import json
import multiprocessing
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fields import FieldFamily, sample_permeability
from .solver import solve_darcy

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset: its name, which family it is drawn from, its size and its seed."""
    name: str
    family: FieldFamily
    count: int
    seed: int

    def file_name(self, n):
        return f"{self.name}_n{n}_N{self.count}_seed{self.seed}.npz"


def sample_rng(dataset_seed, index):
    """Independent random generator for sample `index` of a dataset."""
    return np.random.default_rng([dataset_seed, index])


def make_sample(task):
    """Worker function: draw one permeability field and solve for its pressure."""
    family, n, dataset_seed, index = task
    a = sample_permeability(family, n, sample_rng(dataset_seed, index))
    u = solve_darcy(a)
    return a.astype(np.float32), u.astype(np.float32)


@contextmanager
def worker_pool(workers):
    """A pool of worker processes that each use exactly one thread.

    The thread limits are set through environment variables, which a new process
    reads when it first loads numpy. They are put back right after the workers
    start, so the main process is not affected.
    """
    saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update({name: "1" for name in THREAD_VARIABLES})
    try:
        pool = multiprocessing.get_context("spawn").Pool(workers)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    try:
        yield pool
    finally:
        pool.close()
        pool.join()


def generate_dataset(spec, n, pool, log=print):
    """Generate all samples of `spec` on an n x n grid using the worker pool."""
    tasks = [(spec.family, n, spec.seed, index) for index in range(spec.count)]
    a = np.empty((spec.count, n, n), dtype=np.float32)
    u = np.empty((spec.count, n, n), dtype=np.float32)
    report_every = max(1, spec.count // 5)
    start = time.perf_counter()
    for index, (a_i, u_i) in enumerate(pool.imap(make_sample, tasks, chunksize=8)):
        a[index], u[index] = a_i, u_i
        if (index + 1) % report_every == 0 or index + 1 == spec.count:
            log(f"  [data] {spec.name}: {index + 1}/{spec.count} samples "
                f"({time.perf_counter() - start:.1f}s)")
    return a, u, time.perf_counter() - start


def build_datasets(specs, n, data_dir, workers, log=print):
    """Return {name: dict(a, u, generation_seconds, ...)} for all specs.

    A dataset that already exists in `data_dir` is loaded instead of rebuilt.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [spec for spec in specs if not (data_dir / spec.file_name(n)).exists()]
    if missing:
        log(f"[data] generating {len(missing)} dataset(s) with {workers} worker process(es)")
        with worker_pool(workers) as pool:
            for spec in missing:
                a, u, seconds = generate_dataset(spec, n, pool, log)
                path = data_dir / spec.file_name(n)
                temporary = path.with_name(path.stem + ".partial.npz")
                np.savez(temporary, a=a, u=u, generation_seconds=seconds, workers=workers,
                         family=json.dumps(spec.family.to_dict()))
                os.replace(temporary, path)   # a killed run never leaves a half-written file
                log(f"[data] saved {path.name} ({seconds:.1f}s)")

    datasets = {}
    for spec in specs:
        path = data_dir / spec.file_name(n)
        with np.load(path) as stored:
            if json.loads(str(stored["family"])) != spec.family.to_dict():
                raise ValueError(f"{path} was made with different family settings; "
                                 "delete it or use another --data folder")
            datasets[spec.name] = {
                "a": stored["a"],
                "u": stored["u"],
                "generation_seconds": float(stored["generation_seconds"]),
                "generation_workers": int(stored["workers"]),
                "from_cache": spec not in missing,
            }
        if spec not in missing:
            log(f"[data] loaded {path.name} from cache")
    return datasets


def _fingerprint(field):
    return hashlib.sha256(field.tobytes()).digest()


def count_shared_samples(a_first, a_second):
    """Number of permeability fields that appear in both arrays (should be 0)."""
    seen = {_fingerprint(field) for field in a_first}
    return sum(_fingerprint(field) in seen for field in a_second)


def _time_solves(a_fields):
    """Average seconds per solve (matrix assembly + direct solve) in this process."""
    solve_darcy(a_fields[0])   # warm-up: the first call pays one-off costs
    start = time.perf_counter()
    for a in a_fields:
        solve_darcy(a)
    return (time.perf_counter() - start) / len(a_fields)


def time_solver_single_core(a_fields):
    """Seconds per sample for the exact solver on one core.

    Runs in a separate one-thread process, with nothing else running, so the
    number is a fair single-core time.
    """
    with worker_pool(1) as pool:
        return pool.apply(_time_solves, (a_fields,))
