"""Run the frozen BIGANN10M v0 workload on a four-node server."""
import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify-inputs", "check", "perf"])
    parser.add_argument("variant", nargs="?", choices=["v0", "interleave"])
    parser.add_argument("--paths", type=Path, default=ROOT / "config/local.json")
    args = parser.parse_args()
    if args.action != "verify-inputs" and not args.variant:
        parser.error("choose v0 or interleave")
    paths = {key: Path(path).expanduser() for key, path in json.loads(args.paths.read_text()).items()}
    manifest = json.loads((ROOT / "config/bigann10m.json").read_text())
    if args.action == "verify-inputs":
        for key, item in manifest.items():
            if sha256(paths[key]) != item["sha256"]:
                raise SystemExit(f"input mismatch: {key}")
        print("Verified all frozen input hashes.")
        return

    segmented = args.variant == "v0"
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.variant}-{args.action}-", dir=runs))
    print(out, flush=True)
    cmd = [str(ROOT / "bin" / args.variant), "--mode", "handoff",
           "--ho-arm", "B" if segmented else "I0", "--ho-kind", args.action,
           "--index", str(paths["index_G" if segmented else "index_I0"]),
           "--query", str(paths["query"]), "--k", "10", "--efs", "120",
           "--threads", "40", "--cpus", "0-39", "--qid-begin", "6000",
           "--qid-count", "4000", "--metrics", "off", "--dataset", "bigann10m",
           "--index-policy", "interleave:0,1,2,3", "--ho-qid-order", str(paths["order"]),
           "--out", str(out / "result.jsonl")]
    if segmented:
        cmd += ["--seg-layout", str(paths["seglayout"]), "--seg-bind", "node"]
    if args.action == "check":
        cmd += ["--ho-dump", str(out / "answers.bin"), "--ho-route", str(out / "routes.tsv")]
        if segmented:
            cmd += ["--ho-n2o", str(paths["n2o"])]
    else:
        cmd += ["--ho-warmup-requests", "320000", "--ho-timed-requests", "1200000"]
    (out / "command.json").write_text(json.dumps(cmd, indent=2))
    with (out / "run.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    if args.action == "check":
        if sha256(out / "answers.bin") != manifest["ref_dump"]["sha256"]:
            raise SystemExit("top-10 label or distance mismatch")
        with (out / "routes.tsv").open() as stream:
            routes = list(csv.DictReader(stream, delimiter="\t"))
        if len(routes) != 4000 or {int(r["qid"]) for r in routes} != set(range(6000, 10000)):
            raise SystemExit("query coverage mismatch")
        for r in routes:
            owner = r["target_node"] if segmented else r["init_node"]
            if r["l0_node"] != owner or int(r["cont_enq"]) != int(segmented) or int(r["cont_pop"]) != int(segmented):
                raise SystemExit(f"route mismatch for query {r['qid']}")
        print("Verified 4000 routes and all top-10 labels and distance bits.")


if __name__ == "__main__":
    main()
