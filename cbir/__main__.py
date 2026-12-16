import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from .settings import ROOT, load_settings


def main():
    parser = argparse.ArgumentParser(description="Prepare, index and evaluate a local texture image library.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download and deduplicate the official DTD dataset")
    commands.add_parser("index", help="Incrementally index the prepared dataset")
    commands.add_parser("evaluate", help="Run held-out and transformed-image evaluation and benchmarks")
    commands.add_parser("benchmark", help="Run CPU feature extraction and search benchmarks")
    commands.add_parser("compare-models", help="Time ViT Small and ViT Base at the configured resolution")
    commands.add_parser("reconcile", help="Mark missing files and check if restored files match")
    search = commands.add_parser("search", help="Search from an image file")
    search.add_argument("image", type=Path)
    search.add_argument("--top", type=int, default=6)
    args = parser.parse_args()

    settings = load_settings(args.config)
    if args.device:
        settings = replace(settings, device=args.device)
    if args.command == "prepare":
        from .dataset import acquire, prepare

        summary = prepare(acquire())
        print(json.dumps({key: value for key, value in summary.items() if key != "rejected_images"}, indent=2))
        return

    from .dataset import MANIFEST
    from .evaluation import benchmark, run, save_json
    from .library import InputImage, Library

    if args.command in {"index", "compare-models"}:
        if not MANIFEST.is_file():
            parser.error("Run prepare before this command.")
        with MANIFEST.open(encoding="utf-8", newline="") as manifest:
            items = [InputImage(MANIFEST.parent / row["path"], "DTD", row["category"],
                                row["split"], row["digest"]) for row in csv.DictReader(manifest)]

    if args.command == "compare-models":
        from .features import Extractor
        from .images import read_image

        variants = [
            replace(settings, device="cpu", model="facebook/dinov2-small",
                    revision="ed25f3a31f01632728cabb09d1542f84ab7b0056"),
            replace(settings, device="cpu", model="facebook/dinov2-base",
                    revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
        ]
        samples = [read_image(item.path).image for item in items[::max(1, len(items) // 48)][:48]]
        comparison = {}
        for variant in variants:
            extractor = Extractor(variant)
            started = perf_counter()
            extractor.model
            load_seconds = perf_counter() - started
            extractor.deep(samples[:1])
            started = perf_counter()
            for image in samples[:16]:
                extractor.deep([image])
            single_ms = (perf_counter() - started) * 1000 / 16
            started = perf_counter()
            for offset in range(0, len(samples), variant.batch_size):
                extractor.deep(samples[offset:offset+variant.batch_size])
            comparison[variant.model] = {
                "dimensions": extractor.dimensions[0], "cold_local_load_seconds": load_seconds,
                "single_mean_ms": single_ms, "batch_images_per_second": len(samples) / (perf_counter() - started),
                "threads": variant.threads, "resolution": variant.resolution, "batch_size": variant.batch_size,
            }
            print(variant.model, comparison[variant.model], flush=True)
        save_json(args.reports / "model_comparison.json", comparison)
        return

    library = Library(settings)
    if args.command == "index":
        result = library.build(items)
        counts = {key: val for key, val in result.items() if key != "extraction_batches"}
        result["corpus_size"] = len(library.snapshot().ids)
        report = args.reports / "index_build.json"
        if result["indexed"] or not report.exists():
            save_json(report, result)
        print(json.dumps({**counts, "corpus_size": result["corpus_size"]}, indent=2))
    elif args.command == "evaluate":
        run(library, args.reports)
    elif args.command == "benchmark":
        print(json.dumps(benchmark(library, args.reports), indent=2))
    elif args.command == "reconcile":
        print(f"Updated {library.reconcile()} image statuses.")
    else:
        from .images import read_image

        sample = read_image(args.image)
        query = library.extractor.extract([sample.image])[0]
        for hit in library.search(query, args.top):
            print(f"{hit.image.id:5}  {hit.score: .4f}  {hit.image.category:20} {hit.image.path}")


if __name__ == "__main__":
    main()
