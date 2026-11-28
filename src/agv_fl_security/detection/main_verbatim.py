"""Verbatim end-to-end run of the notebook's own ``main()`` (Change 30, deliverable 5).

The code cell is exec'd by ``native_loader`` (hash-verified, unedited); ``ns.main()`` is called with cwd set to a
sandbox directory that contains ``data -> <worktree>/data/My_Datasets_3client`` so that main()'s own
``_resolve_base_and_varlist`` falls through to ``Path("data")`` and its results land in ``DATA/Results`` (relative).

Why a memo layer: main() performs 9 x (run_streaming_fl_and_detection + run_controlled_anomaly_validation) in ONE
process (~13 min) while a foreground tool call is limited to 10 min.  The only non-verbatim element is therefore a
memoisation wrapper around exactly those two notebook functions: on a cache MISS it calls the unmodified notebook
function with the unmodified arguments main() passed (and stores result + printed text + log-file writes), on a HIT
it replays the stored result/printed text/log-file writes.  After ``--budget-seconds`` of compute the process stops
(exit code 3, 'INCOMPLETE') and main() is simply invoked again; the invocation that finds every call cached runs
the whole of main() (loop, plots, effectiveness matrix, QSS, summaries, CSV/TXT writing) to the end.
The notebook functions are executed plain (no instrumentation) so this run is independent of the instrumented runs.
"""
from __future__ import annotations

import os
import sys


def _early_threads(argv):
    n = 3
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = int(argv[i + 1])
    return n


_THREADS = _early_threads(sys.argv)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(_THREADS))
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

from agv_fl_security.detection import native_loader as nl  # noqa: E402


class BudgetExhausted(RuntimeError):
    pass


class _Capture:
    """File-like that forwards to a sink and records the text."""

    def __init__(self, sink):
        self.sink = sink
        self.chunks = []

    def write(self, s):
        self.chunks.append(s)
        return self.sink.write(s)

    def flush(self):
        self.sink.flush()


class _TxtProxy:
    def __init__(self, real):
        self.real = real
        self.writes = []

    def write(self, s):
        self.writes.append(s)
        return self.real.write(s)

    def flush(self):
        return self.real.flush()


class _CsvProxy:
    def __init__(self, real):
        self.real = real
        self.rows = []

    def writerow(self, row):
        self.rows.append(list(row))
        return self.real.writerow(row)


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha(path: Path):
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def install_memo(ns, cache_dir: Path, budget_s: float, t_start: float, log):
    cache_dir.mkdir(parents=True, exist_ok=True)
    orig_stream, orig_ctrl = ns.run_streaming_fl_and_detection, ns.run_controlled_anomaly_validation
    sig_stream = inspect.signature(orig_stream)
    state = {"last_key": None, "events": []}

    def _dump(path, obj):
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    def memo_stream(*a, **k):
        b = sig_stream.bind(*a, **k)
        b.apply_defaults()
        ar = b.arguments
        key = f"{ar['mode']}_seed{ar['cfg'].seed}"
        state["last_key"] = key
        path = cache_dir / f"{key}.stream.pkl"
        if path.exists():
            d = pickle.loads(path.read_bytes())
            sys.stdout.write(d["stdout"])
            if ar["txt_log_file"] is not None:
                for s in d["txt_writes"]:
                    ar["txt_log_file"].write(s)
            if ar["csv_writer"] is not None:
                for r in d["csv_rows"]:
                    ar["csv_writer"].writerow(r)
            state["events"].append({"key": key, "kind": "stream", "cached": True, "wall_s": d["wall_s"]})
            log(f"[memo] replay stream {key} (original wall {d['wall_s']:.1f}s)")
            return d["outputs"]
        if time.time() - t_start > budget_s:
            raise BudgetExhausted(f"budget {budget_s}s exhausted before {key}")
        log(f"[memo] COMPUTE stream {key}")
        cap = _Capture(sys.stdout)
        txt = None if ar["txt_log_file"] is None else _TxtProxy(ar["txt_log_file"])
        csvp = None if ar["csv_writer"] is None else _CsvProxy(ar["csv_writer"])
        kk = dict(ar)
        kk["txt_log_file"], kk["csv_writer"] = txt, csvp
        t0 = time.time()
        with contextlib.redirect_stdout(cap):
            out = orig_stream(**kk)
        wall = time.time() - t0
        _dump(path, {"outputs": out, "stdout": "".join(cap.chunks), "wall_s": wall,
                     "txt_writes": [] if txt is None else txt.writes, "csv_rows": [] if csvp is None else csvp.rows})
        state["events"].append({"key": key, "kind": "stream", "cached": False, "wall_s": wall})
        return out

    def memo_ctrl(*a, **k):
        key = state["last_key"]
        path = cache_dir / f"{key}.ctrl.pkl"
        if path.exists():
            d = pickle.loads(path.read_bytes())
            sys.stdout.write(d["stdout"])
            state["events"].append({"key": key, "kind": "control", "cached": True, "wall_s": d["wall_s"]})
            return d["df"]
        cap = _Capture(sys.stdout)
        t0 = time.time()
        with contextlib.redirect_stdout(cap):
            df = orig_ctrl(*a, **k)
        wall = time.time() - t0
        _dump(path, {"df": df, "stdout": "".join(cap.chunks), "wall_s": wall})
        state["events"].append({"key": key, "kind": "control", "cached": False, "wall_s": wall})
        log(f"[memo] computed control {key} ({wall:.1f}s)")
        return df

    ns.run_streaming_fl_and_detection = memo_stream
    ns.run_controlled_anomaly_validation = memo_ctrl
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=str(nl.DEFAULT_C30_ROOT))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--budget-seconds", type=float, default=400.0)
    a = ap.parse_args(argv)
    c30 = Path(a.run_root)
    root = c30 / "native_v2" / "main_verbatim"
    sandbox = root / "sandbox"
    cache_dir = root / "cache"
    sandbox.mkdir(parents=True, exist_ok=True)
    # NOTE: sandbox/data is a REAL directory holding symlinks to the four hash-verified data files.  A symlink
    # sandbox/data -> data/My_Datasets_3client would let main()'s relative results path ``DATA/Results`` land INSIDE the
    # shared data directory on a case-insensitive filesystem (macOS: DATA == data) - that happened in the first invocation.
    link = sandbox / "data"
    assert not link.is_symlink(), "sandbox/data must not be a symlink to the shared data directory"
    link.mkdir(exist_ok=True)
    for name in nl.DATA_SHA256:
        if not (link / name).exists():
            (link / name).symlink_to(nl.DATA_DIR / name)
    data_listing_before = sorted(p.name for p in nl.DATA_DIR.iterdir())
    assert data_listing_before == sorted(nl.DATA_SHA256), f"shared data dir polluted: {data_listing_before}"
    assert not Path("/content/drive/MyDrive/DATA/My_Datasets_3client").is_dir(), "colab path must not exist"

    inputs = nl.verify_inputs(c30)
    t_start = time.time()
    ns = nl.load_native(c30, threads=a.threads, module_name="olena_nb_v2_main")
    plog = root / "invocations.log"

    def log(msg):
        with open(plog, "a") as f:
            f.write(f"{_now()} {msg}\n")
        print(msg, file=sys.__stdout__, flush=True)  # console only: never into the captured main() stdout

    status = {"status": "RUNNING", "start_utc": _now(), "cell_sha256": nl.CELL_SHA256, "notebook_sha256": nl.NOTEBOOK_SHA256,
              "inputs_sha256": inputs, "torch_threads": int(ns._loader_info["torch_threads_final"]),
              "loader": ns._loader_info, "cwd": str(sandbox), "memo": "see module docstring"}
    prev_cwd = os.getcwd()
    os.chdir(sandbox)
    stdout_path = root / "main_stdout.log"
    part = root / "main_stdout.log.partial"
    memo = install_memo(ns, cache_dir, a.budget_seconds, t_start, log)
    code = 0
    try:
        with open(part, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            ns.main()
        part.replace(stdout_path)
        status["status"] = "COMPLETE"
    except BudgetExhausted as e:
        status["status"] = "INCOMPLETE"
        status["note"] = str(e)
        code = 3
    except BaseException as e:  # noqa: BLE001
        status["status"] = "FAILED"
        status["exception"] = {"type": type(e).__name__, "msg": str(e), "traceback": traceback.format_exc()}
        code = 1
    finally:
        os.chdir(prev_cwd)
        status["shared_data_dir_unchanged"] = sorted(p.name for p in nl.DATA_DIR.iterdir()) == data_listing_before
        status["end_utc"] = _now()
        status["wall_seconds_this_invocation"] = time.time() - t_start
        status["events"] = memo["events"]
        res_dir = sandbox / "DATA" / "Results"
        if status["status"] == "COMPLETE" and res_dir.exists():
            status["results_dir"] = str(res_dir)
            status["result_files"] = {p.name: _sha(p) for p in sorted(res_dir.iterdir()) if p.is_file() and p.suffix in (".csv", ".txt")}
        if status["status"] == "COMPLETE":
            ev = {}
            for p in sorted(cache_dir.glob("*.pkl")):
                d = pickle.loads(p.read_bytes())
                ev[p.name] = d["wall_s"]
            status["original_compute_wall_s"] = ev
            status["original_compute_wall_total_s"] = float(sum(ev.values()))
        (root / "status.json").write_text(json.dumps(status, indent=2, default=str))
    log(f"[main_verbatim] {status['status']} wall(this invocation)={status['wall_seconds_this_invocation']:.1f}s")
    if status["status"] == "FAILED":
        print(status["exception"]["traceback"])
    sys.exit(code)


if __name__ == "__main__":
    main()
