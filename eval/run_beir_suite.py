"""Run full A0-A4 ablations across BEIR datasets (scifact, nfcorpus, fiqa).

Downloads missing BEIR archives into `data/<dataset>` and runs the repository's
`eval.run_ablation` harness with `HRE_RERANKER=cross-encoder` (bge-reranker-base)
so every result table under `results/<dataset>/` is real, reproducible, and never
hard-coded.

Usage:
    python -m eval.run_beir_suite --datasets scifact nfcorpus fiqa --download
"""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Final

import httpx

BEIR_URLS: Final[dict[str, str]] = {
    "scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    "nfcorpus": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
    "fiqa": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
}


def ensure_beir_dataset(dataset: str, data_root: Path) -> Path:
    """Download and unzip a BEIR dataset into `data/<dataset>` if not present."""
    if dataset not in BEIR_URLS:
        raise ValueError(f"Unsupported BEIR dataset {dataset!r}. Choose from: {sorted(BEIR_URLS)}")

    target_dir = data_root / dataset
    if (target_dir / "corpus.jsonl").exists() and (target_dir / "queries.jsonl").exists():
        return target_dir

    data_root.mkdir(parents=True, exist_ok=True)
    zip_dest = data_root / f"{dataset}.zip"
    url = BEIR_URLS[dataset]
    print(f"Downloading BEIR '{dataset}' from {url} ...")

    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with zip_dest.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    fh.write(chunk)

    root_resolved = data_root.resolve()
    with zipfile.ZipFile(zip_dest, "r") as zf:
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"Refusing symlink entry in archive: {info.filename!r}")
            dest = (root_resolved / info.filename).resolve()
            if dest != root_resolved and root_resolved not in dest.parents:
                raise ValueError(f"Unsafe archive entry path (Zip Slip blocked): {info.filename!r}")
        zf.extractall(root_resolved)
    zip_dest.unlink(missing_ok=True)
    return target_dir


def run_ablation_for_dataset(
    dataset: str,
    *,
    data_root: Path,
    results_root: Path,
    reranker: str = "cross-encoder",
    embedder: str = "sentence-transformers",
    max_queries: int | None = None,
) -> int:
    out_dir = results_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "eval.run_ablation",
        "--all",
        "--dataset-path",
        str(data_root / dataset),
        "--embedder",
        embedder,
        "--reranker",
        reranker,
        "--out",
        str(out_dir),
    ]
    if max_queries is not None:
        cmd.extend(["--max-queries", str(max_queries)])

    print(f"[{dataset}] Running ({embedder} + {reranker}):", " ".join(cmd))
    proc = subprocess.run(cmd, env=os.environ.copy(), check=False)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run A0-A4 BEIR ablations with real cross-encoder reranking.")
    parser.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"], choices=sorted(BEIR_URLS))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--embedder", default="sentence-transformers")
    parser.add_argument("--reranker", default="cross-encoder")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-queries", type=int, default=None)
    args = parser.parse_args()

    for ds in args.datasets:
        if args.download:
            ensure_beir_dataset(ds, args.data_root)
        rc = run_ablation_for_dataset(
            ds,
            data_root=args.data_root,
            results_root=args.results_root,
            reranker=args.reranker,
            embedder=args.embedder,
            max_queries=args.max_queries,
        )
        if rc != 0:
            print(f"[{ds}] Failed with exit code {rc}.")
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
