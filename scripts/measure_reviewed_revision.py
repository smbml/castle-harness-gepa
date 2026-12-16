"""Evaluate one actor inside the registered Castle worker checkout and GPU lease."""

import argparse
from pathlib import Path
import threading

from castle_harness.paper_study import ROOT, runtime_hashes
from scripts.parallel_episodes import ParallelStudy, observe_gpu, pool_width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    if ROOT.resolve() != Path.cwd().resolve():
        raise ValueError(
            "Castle simulator imports must resolve to the selected frozen checkout"
        )
    study = ParallelStudy(args.study)
    if runtime_hashes() != study.manifest["source_hashes"]:
        raise ValueError(
            "Frozen evaluation runtime differs from the registered manifest"
        )
    study.workers = pool_width(study.directory, 18)
    if not study.cases(args.revision):
        study.measure(args.revision)
        return
    stop = threading.Event()
    observer = threading.Thread(
        target=observe_gpu, args=(study.directory, stop), daemon=True
    )
    observer.start()
    try:
        study.measure(args.revision)
    finally:
        stop.set()
        observer.join(timeout=10)


if __name__ == "__main__":
    main()
