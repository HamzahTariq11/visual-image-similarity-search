from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import platform
from time import perf_counter

import faiss
import numpy as np
from PIL import Image, ImageEnhance

from .features import DEFAULT_WEIGHTS, Extractor, Features
from .images import pixel_digest, read_image
from .library import Library, make_index


ABLATION = {
    "DINOv2": (1, 0, 0),
    "Gabor": (0, 1, 0),
    "HSV": (0, 0, 1),
    "DINOv2 + Gabor": (.5, .3, 0),
    "DINOv2 + HSV": (.5, 0, .2),
    "Hybrid (50/30/20)": DEFAULT_WEIGHTS,
}
SWEEP = {
    **ABLATION,
    "Balanced (34/33/33)": (.34, .33, .33),
    "Structure-led (75/15/10)": (.75, .15, .10),
    "Structure-led (90/05/05)": (.90, .05, .05),
    "Texture-led (30/55/15)": (.30, .55, .15),
    "Colour-led (30/15/55)": (.30, .15, .55),
}


def metrics(relevance: np.ndarray, possible: int, k: int) -> np.ndarray:
    ranks = np.flatnonzero(relevance) + 1
    hits = int(relevance[:k].sum())
    ap = (np.arange(1, len(ranks) + 1) / ranks).sum() / possible
    return np.array([hits / k, hits / possible, ap, 1 / ranks[0] if ranks.size else 0])


def measure(gallery: Features, queries: Features, gallery_labels, query_labels, weights, k=10):
    gallery_vectors = gallery.fuse(weights)
    query_vectors = queries.fuse(weights)
    ids = np.arange(len(gallery_labels), dtype=np.int64)
    index = make_index(gallery_vectors, ids)
    k = min(k, len(ids))
    totals = np.zeros(4)
    latencies = []
    counts = Counter(gallery_labels)
    for offset, query in enumerate(query_vectors):
        label = query_labels[offset]
        possible = counts[label]
        if not possible:
            continue
        started = perf_counter()
        _, ranking = index.search(query[None, :], len(ids))
        latencies.append((perf_counter() - started) * 1000)
        totals += metrics(gallery_labels[ranking[0]] == label, possible, k)
    if not latencies:
        raise ValueError("The protocol has no query with a relevant gallery image.")
    values = dict(zip(("precision_at_k", "recall_at_k", "map", "mrr"), totals / len(latencies)))
    return {**values, "query_count": len(latencies), "gallery_count": len(ids), "k": k,
            "retrieval_mean_ms": float(np.mean(latencies)),
            "retrieval_p95_ms": float(np.percentile(latencies, 95))}


def save_json(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def _transform(image: Image.Image, kind: int) -> Image.Image:
    if kind == 0:
        width, height = image.size
        return image.crop((width // 9, height // 10, width * 9 // 10, height * 8 // 9)).resize(
            (width, height), Image.Resampling.BICUBIC,
        )
    if kind == 1:
        return image.rotate(19, resample=Image.Resampling.BICUBIC, fillcolor=(127, 127, 127))
    reduced = image.resize((max(1, image.width // 2), max(1, image.height // 2)), Image.Resampling.BILINEAR)
    reduced = ImageEnhance.Brightness(reduced).enhance(.72)
    encoded = BytesIO()
    reduced.save(encoded, "JPEG", quality=45)
    return read_image(encoded.getvalue()).image


def _extract(extractor, images, batch_size, timings=None) -> Features:
    results = [extractor.extract(images[i:i + batch_size], timings) for i in range(0, len(images), batch_size)]
    return Features(*(np.concatenate(parts) for parts in zip(*(result.groups() for result in results))))


def _stratified(records, indices, per_category, rng):
    categories = sorted({records[index].category for index in indices})
    selected = []
    for category in categories:
        available = [index for index in indices if records[index].category == category]
        selected.extend(rng.choice(available, min(per_category, len(available)), replace=False))
    return np.array(selected, dtype=np.int64)


def category_diagnostics(library: Library, reports: Path) -> dict:
    snapshot = library.snapshot()
    gallery = [i for i, row in enumerate(snapshot.records) if row.source == "DTD" and row.split == "train"]
    test = [i for i, row in enumerate(snapshot.records) if row.source == "DTD" and row.split == "test"]
    if not gallery or not test:
        raise ValueError("Category diagnostics require both the DTD train and test partitions.")
    labels = np.array([row.category for row in snapshot.records])
    gallery_labels = labels[gallery]
    totals = np.zeros((3, 2), dtype=np.float64)
    counts = np.zeros(2, dtype=np.int64)
    groups = snapshot.features[gallery].groups()
    for offset in range(0, len(test), 64):
        indices = test[offset:offset+64]
        same = labels[indices, None] == gallery_labels
        positives = int(same.sum())
        counts += (positives, same.size - positives)
        for group, (queries, corpus) in enumerate(zip(snapshot.features[indices].groups(), groups, strict=True)):
            scores = queries @ corpus.T
            total = scores.sum(dtype=np.float64)
            positive = scores[same].sum(dtype=np.float64)
            totals[group] += (positive, total - positive)
    diagnostics = {}
    for name, (same_mean, other_mean) in zip(("DINOv2", "Gabor", "HSV"), totals / counts, strict=True):
        diagnostics[name] = {
            "same_category_mean_cosine": same_mean, "different_category_mean_cosine": other_mean,
            "mean_gap": same_mean - other_mean,
        }
    output = {"same_category_pairs": int(counts[0]), "different_category_pairs": int(counts[1]),
              "feature_groups": diagnostics}
    save_json(reports / "category_diagnostics.json", output)
    return output


def run(library: Library, reports: Path):
    snapshot = library.snapshot()
    if snapshot.features is None:
        raise ValueError("Build the DTD index first.")
    records = snapshot.records
    groups = {split: np.array([i for i, row in enumerate(records) if row.source == "DTD" and row.split == split],
                             dtype=np.int64) for split in ("train", "val", "test")}
    if not all(len(group) for group in groups.values()):
        raise ValueError("Evaluation requires indexed train, validation and test images.")
    labels = np.array([row.category for row in records])
    features = snapshot.features
    gallery = groups["train"]
    sample_indices = groups["test"][np.linspace(0, len(groups["test"]) - 1, 36, dtype=int)]
    extraction_ms = _single_image_benchmark(library, [records[i].path for i in sample_indices])
    extraction_fields = {"DINOv2": "deep", "Gabor": "texture", "HSV": "colour"}

    def category(split, configs):
        indices = groups[split]
        output = {}
        for name, weights in configs.items():
            result = measure(features[gallery], features[indices], labels[gallery], labels[indices], weights)
            result["feature_mean_ms"] = sum(extraction_ms[group]["mean_ms"] for group, w in zip(
                extraction_fields.values(), weights, strict=True,
            ) if w > 0)
            output[name] = result
        return output

    print("Running category retrieval against the official training partition", flush=True)
    validation = category("val", SWEEP)
    hybrid_name = max((name for name, weights in SWEEP.items() if all(weights)),
                      key=lambda name: validation[name]["map"])
    category_test = category("test", {**ABLATION, hybrid_name: SWEEP[hybrid_name]})

    rng = np.random.default_rng(2026)
    fine = _stratified(records, groups["test"], 3, rng)
    all_test = groups["test"]
    source_images = [read_image(records[i].path).image for i in fine]
    transformed = [_transform(image, offset % 3) for offset, image in enumerate(source_images)]
    gallery_digests = {records[i].digest for i in all_test}
    distinct = np.array([pixel_digest(image) not in gallery_digests for image in transformed])
    identical_queries = int((~distinct).sum())
    fine = fine[distinct]
    source_images = [image for image, keep in zip(source_images, distinct, strict=True) if keep]
    transformed = [image for image, keep in zip(transformed, distinct, strict=True) if keep]
    fine_times = {}
    transformed_features = _extract(library.extractor, transformed, library.settings.batch_size, fine_times)
    ids = snapshot.ids
    print("Running transformed-image retrieval and alternative descriptors", flush=True)
    related = {name: measure(features[all_test], transformed_features, ids[all_test], ids[fine], weights)
               for name, weights in {**ABLATION, hybrid_name: SWEEP[hybrid_name]}.items()}
    for name, result in related.items():
        weights = SWEEP[name]
        result["feature_mean_ms_batched"] = sum(fine_times[group] * 1000 / len(fine) for group, w in zip(
            extraction_fields.values(), weights, strict=True,
        ) if w > 0)

    # Keep gallery, exact rank calculation and transformed queries identical in each descriptor comparison.
    extras = {}
    size = library.settings.batch_size
    baseline = features[fine]
    coarse = Extractor(library.settings, gabor_wavelengths=(6, 9, 13, 18))
    for name, weights in (
        ("Mean patch token", (1, 0, 0)),
        ("Coarser Gabor wavelengths", (0, 1, 0)),
        ("Joint HSV", (0, 0, 1)),
    ):
        extras[name] = {}
        for variant, images, standard in (
            ("gallery", source_images, baseline), ("query", transformed, transformed_features),
        ):
            if name == "Mean patch token":
                patches = [library.extractor.deep(images[i:i+size], include_patches=True)[1]
                           for i in range(0, len(images), size)]
                values = Features(np.concatenate(patches), standard.texture, standard.colour)
            elif name == "Joint HSV":
                joint = np.stack([library.extractor.hsv(image, joint=True) for image in images])
                values = Features(standard.deep, standard.texture, joint)
            else:
                texture = np.stack([coarse.gabor(image) for image in images])
                values = Features(standard.deep, texture, standard.colour)
            extras[name][variant] = values
        extras[name] = {
            "baseline": measure(baseline, transformed_features, ids[fine], ids[fine], weights),
            "alternative": measure(extras[name]["gallery"], extras[name]["query"], ids[fine], ids[fine], weights),
        }

    results = {
        "model": library.settings.model, "resolution": library.settings.resolution, "seed": 2026,
        "best_validation_hybrid": hybrid_name, "weights": SWEEP,
        "validation": validation, "category_test": category_test,
        "transformed_test": related, "descriptor_experiments": extras,
        "transformed_identical_queries_excluded": identical_queries,
        "split_counts": {split: len(group) for split, group in groups.items()},
    }
    save_json(reports / "evaluation_results.json", results)
    chart(results, reports / "charts" / "ablation.png")
    benchmark(library, reports, extraction_ms)
    category_diagnostics(library, reports)
    return results


def chart(results, output: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(ABLATION)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for axis, key, title, colour in zip(
        axes, ("category_test", "transformed_test"), ("Held-out categories", "Transformed source images"),
        ("#245eaa", "#248575"), strict=True,
    ):
        scores = [results[key][name]["map"] for name in names]
        bars = axis.barh(names, scores, color=colour, height=.57)
        axis.invert_yaxis()
        axis.set(xlim=(0, 1.1), xlabel="Mean average precision", title=title)
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=.25)
        axis.bar_label(bars, fmt="%.3f", padding=5)
        axis.spines[["top", "right", "left"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)

    validation = sorted(results["validation"].items(), key=lambda row: row[1]["map"], reverse=True)
    labels = [name for name, _ in validation]
    values = [result["map"] for _, result in validation]
    fig, axis = plt.subplots(figsize=(9.5, 5.25), layout="constrained")
    bars = axis.barh(labels, values, height=.65, color=[
        "#248575" if name == results["best_validation_hybrid"] else "#245eaa" for name in labels
    ])
    axis.invert_yaxis()
    axis.set(title="Weight selection on the validation partition", xlabel="Mean average precision",
             xlim=(0, max(values) * 1.17))
    axis.bar_label(bars, fmt="%.3f", padding=5)
    axis.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output.with_name("validation_weights.png"), dpi=150, facecolor="white")
    plt.close(fig)


def _stats(samples):
    return {"mean_ms": float(np.mean(samples)), "p95_ms": float(np.percentile(samples, 95))}


def _single_image_benchmark(library, paths):
    extractor = library.extractor
    extractor.extract([read_image(paths[0]).image])
    samples = {key: [] for key in ("deep", "texture", "colour", "decode", "total")}
    for path in paths:
        values = {}
        started = perf_counter()
        image = read_image(path).image
        decoded = perf_counter()
        extractor.extract([image], values)
        for key, seconds in values.items():
            samples[key].append(seconds * 1000)
        samples["decode"].append((decoded - started) * 1000)
        samples["total"].append((perf_counter() - started) * 1000)
    return {key: _stats(times) for key, times in samples.items()}


def benchmark(library: Library, reports: Path, single=None):
    snapshot = library.snapshot()
    subset = snapshot.records[:min(len(snapshot.ids), 96)]
    if not subset:
        raise ValueError("Benchmark requires an indexed dataset.")
    paths = [row.path for row in subset]
    single = single or _single_image_benchmark(library, paths[:36])
    images = [read_image(path).image for path in paths]
    started = perf_counter()
    _extract(library.extractor, images, library.settings.batch_size)
    batched_seconds = perf_counter() - started
    search = {"faiss": [], "custom_weights": []}
    for offset in range(min(48, len(snapshot.ids))):
        for name, weights in (("faiss", DEFAULT_WEIGHTS), ("custom_weights", (.75, .15, .1))):
            started = perf_counter()
            library.search(snapshot.features[offset], 10, weights, int(snapshot.ids[offset]))
            search[name].append((perf_counter() - started) * 1000)
    machine = platform.processor()
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            machine = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    output = {
        "platform": platform.platform(), "python": platform.python_version(), "processor": machine,
        "device": library.extractor.model[1], "torch_threads": library.settings.threads,
        "batch_size": library.settings.batch_size, "corpus_size": len(snapshot.ids),
        "dimensions": snapshot.features.dimensions, "single_image": single,
        "batch_images": len(images), "batched_features_images_per_second": len(images) / batched_seconds,
        "top_10_search": {name: _stats(values) for name, values in search.items()},
        "faiss_bytes": library.index_path.stat().st_size,
    }
    save_json(reports / "benchmark_results.json", output)
    return output
