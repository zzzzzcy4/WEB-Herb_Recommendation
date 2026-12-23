"""Train the herb recommendation model or verify a previously generated submission."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

# Required by deterministic CUDA matrix multiplication. Set before importing torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from records import INPUT_SHA256, Records

EXPECTED_SHA256 = "faa129bc3ef2b4a9e6a435b427757099d62b954f67ca9677d8b65fed49e6d59c"
HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE


def check_csv(d, raw):
    """Independent CSV audit. This function never edits a prediction."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != ["user_id", "item_ids"]:
        raise ValueError("Expected the course CSV header")
    seen = set()
    outputs = {}
    for row in reader:
        uid = int(row["user_id"])
        if uid in seen or uid not in d.keys or uid in d.y:
            raise ValueError(f"Unexpected or repeated test ID {uid}")
        seen.add(uid)
        items = json.loads(row["item_ids"])
        if (
            type(items) is not list
            or len(items) != 5
            or not all(type(i) is int and 0 <= i < len(d.herb) for i in items)
            or len(set(items)) != 5
        ):
            raise ValueError(f"Invalid herb list at test ID {uid}")
        key = d.keys[uid]
        if outputs.setdefault(key, items) != items:
            raise ValueError("Inconsistent order for an identical symptom set")
    if seen != set(d.test) or len(outputs) != 1663:
        raise ValueError("Incomplete test coverage")
    actual = hashlib.sha256(raw).hexdigest()
    print(f"Cases {len(seen)} | symptom sets {len(outputs)} | SHA-256 {actual}", flush=True)
    if actual != EXPECTED_SHA256:
        raise ValueError(
            "CSV structure is valid but the bytes differ from the competition submission."
        )
    print("Submission verified.")


def train(d, out):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    import conditional, cross, dense, rare, retrieval, shift, views, voters
    from pipeline import predict, csv_bytes

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training needs a CUDA GPU with bfloat16 support. See README.md.")
    start = perf_counter()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    h = d.panel()

    with threadpool_limits(4):
        print("[1/6] Training retrieval voters and semantic ridge models", flush=True)
        data = retrieval.retrieve(d, h, voters.networks(d, h))
        print("[2/6] Training symptom graphs and reverse retrieval", flush=True)
        for name, value in views.heads(d, h):
            data[name] = value
            print(name, flush=True)
        torch.cuda.empty_cache()

    for i, module in enumerate((dense, cross, conditional), start=3):
        threads = 4 if module is dense else 3
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32 = module is cross
        with threadpool_limits(threads):
            print(f"[{i}/6] {module.__name__}", flush=True)
            for name, value in module.heads(d, h):
                data[name] = value
                print(name, flush=True)
        torch.cuda.empty_cache()

    print("[6/6] Fitting rare-symptom networks and calibrating the final ranking", flush=True)
    torch.set_num_threads(2)
    with threadpool_limits(3):
        for head in ("global", "names", "no_tags"):
            data[head] = rare.train_pair(d, head)
    with threadpool_limits(2):
        data["shift"] = shift.estimate(d, h.tr, [d.keys[t] for t in h.q])
        scores = predict(d, h, data)
        raw = csv_bytes(d, h, scores)

    out.mkdir(parents=True, exist_ok=True)
    # Save the unmodified probabilities and the raw generated CSV, even for numerical diagnostics.
    np.savez_compressed(out / "scores.npz", ids=np.asarray(h.ids), scores=scores[h.ix])
    dest = out / "submission.csv"
    dest.write_bytes(raw)
    print(f"{dest} | {perf_counter()-start:.1f} s")
    check_csv(d, dest.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA,
        help="Course folder containing data/ and features/ (default: %(default)s)",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--output-dir", type=Path, default=HERE / "output", help="Destination for training results"
    )
    options.add_argument(
        "--verify", type=Path, metavar="CSV", help="Audit a submission without starting training"
    )
    options.add_argument(
        "--check-data", action="store_true", help="Validate the bundled dataset without training"
    )
    args = parser.parse_args()
    missing = [name for name in INPUT_SHA256 if not (args.data_dir / name).is_file()]
    if missing:
        parser.error(
            f"Missing files in {args.data_dir}: {', '.join(missing)}. "
            "Use --data-dir to specify the folder containing data/ and features/."
        )
    if args.verify is not None and not args.verify.is_file():
        parser.error(f"Submission file not found: {args.verify}")
    d = Records(args.data_dir)
    if args.check_data:
        print(f"Verified {len(INPUT_SHA256)} inputs in {args.data_dir.resolve()}")
        print(f"Training cases: {len(d.train)} | Test cases: {len(d.test)} | Herbs: {len(d.herb)}")
    elif args.verify is not None:
        check_csv(d, args.verify.read_bytes())
    else:
        train(d, args.output_dir)


if __name__ == "__main__":
    main()
