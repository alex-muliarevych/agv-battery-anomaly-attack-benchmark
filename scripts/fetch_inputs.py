"""Download the inputs that belong to Olena Pavliuk and check them against the hashes the experiments were run with.

Neither file is redistributed in this repository:

- the telemetry of the three AGV sessions (``out_client1.csv`` to ``out_client3.csv``) and the list of its channel
  names (``varlist.txt``), published in https://github.com/opavliuk1980/IEEE-BigData-2026 (folder ``data``); the
  experiments read the channel list as ``var_list.txt`` with Windows line endings, which is rebuilt from it;
- her notebook ``Anomaly&FL_Final_v2.ipynb`` with the eight detectors and the federated pipeline, published in
  https://github.com/opavliuk1980/Anomaly_select.

Both are downloaded at the commits listed below. The code cell of the notebook is then written to
``cell1_source.py``, the file the experiment code executes. Run from the repository root:

    python scripts/fetch_inputs.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "My_Datasets_3client"
SNAPSHOT_DIR = REPO / "research_artifacts/olena-new-benchmark/change30-final-v2/native_notebook_snapshot"

DATA_COMMIT = "1f43e2bb367997a342178667b77eaeff94bf4e85"      # opavliuk1980/IEEE-BigData-2026
NOTEBOOK_COMMIT = "e671296d3a78db1bda3ae444fc931886199ef29c"  # opavliuk1980/Anomaly_select

# The same hashes are checked by agv_fl_security.olena29.native_loader and agv_fl_security.olena30.native_loader.
DATA = {
    "out_client1.csv": "6d9264f21096a0b69fc412813c249d2f6bb7c86154e067afef21bc029e5c3a09",
    "out_client2.csv": "a05cf6c432f7fc4b5d15b07e438d59e0108fd80813e0d4a80451a6fd6e221f4e",
    "out_client3.csv": "19121ad1a35df1ce9b715c0a3c22c827c664393a42543f62769ed9b6765c1390",
}
VARLIST = ("varlist.txt", "844ddb66afeec63414c2b8f5b9578f9031ed35f3f633c655e03f2152c5b181c3")
VAR_LIST = ("var_list.txt", "bd12b9c7fe8c150606726e68294126da64bf71ad0bb1fcdb5a9ebc25e59afad6")
NOTEBOOK = ("Anomaly&FL_Final_v2.ipynb", "a586c1591c23b407a45a82272939a66cb05c583b0877f1bea2a0c028e68944a3")
CELL = ("cell1_source.py", "cf4a3fde44b31b11f22cb33854073cd75c323ccea552772b6824a7009af85b29")
CELL_INDEX = 1  # the notebook's single code cell with the whole pipeline


def raw_url(repo: str, commit: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/opavliuk1980/{repo}/{commit}/{urllib.parse.quote(path)}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str, dest: Path, want: str) -> bytes:
    if dest.exists() and sha256(dest.read_bytes()) == want:
        print(f"ok (present)  {dest.relative_to(REPO)}")
        return dest.read_bytes()
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    got = sha256(data)
    if got != want:
        sys.exit(f"sha256 mismatch for {url}: {got}, expected {want}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"ok            {dest.relative_to(REPO)}")
    return data


def main() -> None:
    for name, want in DATA.items():
        fetch(raw_url("IEEE-BigData-2026", DATA_COMMIT, f"data/{name}"), DATA_DIR / name, want)
    with urllib.request.urlopen(raw_url("IEEE-BigData-2026", DATA_COMMIT, f"data/{VARLIST[0]}"), timeout=120) as r:
        names = r.read()
    if sha256(names) != VARLIST[1]:
        sys.exit(f"sha256 mismatch for {VARLIST[0]}: {sha256(names)}")
    crlf = names.replace(b"\n", b"\r\n")
    if sha256(crlf) != VAR_LIST[1]:
        sys.exit(f"{VAR_LIST[0]} rebuilt from {VARLIST[0]} does not match: {sha256(crlf)}")
    (DATA_DIR / VAR_LIST[0]).write_bytes(crlf)
    print(f"ok            {(DATA_DIR / VAR_LIST[0]).relative_to(REPO)}")
    nb = fetch(raw_url("Anomaly_select", NOTEBOOK_COMMIT, NOTEBOOK[0]), SNAPSHOT_DIR / NOTEBOOK[0], NOTEBOOK[1])
    source = "".join(json.loads(nb.decode("utf-8"))["cells"][CELL_INDEX]["source"]).encode("utf-8")
    if sha256(source) != CELL[1]:
        sys.exit(f"code cell {CELL_INDEX} of the notebook does not match {CELL[0]} ({sha256(source)})")
    (SNAPSHOT_DIR / CELL[0]).write_bytes(source)
    print(f"ok            {(SNAPSHOT_DIR / CELL[0]).relative_to(REPO)}")


if __name__ == "__main__":
    main()
