# Visual Image Similarity Search

A local app for finding images with similar patterns, textures, and colours. Upload a photo or pick one from the built-in gallery, then adjust how much shape, texture, and colour matter to the search.

Try **Dataset explorer → honeycombed → Find similar**, or upload a close-up of a woven blanket or patterned tile to see what comes back.

![Image search in Streamlit](reports/screenshots/search.png)

## Run locally

The tested environment is Windows x64 with Python 3.14. Run the following from the project root in Windows PowerShell. For other platforms, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```powershell
python -m venv .venv
& .venv/Scripts/python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
& .venv/Scripts/python.exe -m pip install -r requirements.txt
& .venv/Scripts/python.exe -m cbir prepare
& .venv/Scripts/python.exe -m cbir --device cpu index
& .venv/Scripts/python.exe -m streamlit run app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). In the prepared checkout, only the last command is needed. The first build needs network access for the DTD archive, dependencies and pretrained model. The archive is about 596 MiB. The prepared images, model, dependency environment and indexes need a few gigabytes. Once cached, the app and evaluation can run offline.

`config.yaml` controls the checkpoint, processor resolution, texture resolution, batch size and PyTorch threads. The default device selects CUDA or Apple MPS when available and uses CPU otherwise. Set `device: cpu` to force CPU in the app. Set `CBIR_CONFIG` or pass `--config PATH` to the CLI for a separate configuration. Use a separate storage directory when changing the model revision or extraction resolution, since existing vectors belong to the original feature space.

## Data

Oxford VGG's **Describable Textures Dataset, release 1.0.1** spans 47 perceptual categories, with 120 source images per category. Its categories cover directional patterns, knitted and woven surfaces, repeated motifs and a range of colours. The labels support reproducible retrieval experiments. We considered KTH-TIPS2-b for variations in pose, scale and lighting, and chose DTD for its broader vocabulary of perceptual texture attributes. [DTD release and benchmark](https://www.robots.ox.ac.uk/~vgg/data/dtd/) · [KTH-TIPS2 downloads](https://www.csc.kth.se/cvap/databases/kth-tips/download.html)

Oxford makes DTD available for computer vision research. The project page identifies Google and Flickr as the original discovery sources and gives no named blanket license covering the individual photos. Keep the downloaded images and screenshots that contain them within the intended research use. Review image rights before redistribution or commercial use. DINOv2 Small is distributed under Apache 2.0. [DTD terms and provenance](https://www.robots.ox.ac.uk/~vgg/data/dtd/) · [DINOv2 Small model card](https://huggingface.co/facebook/dinov2-small)

`prepare` downloads from Oxford, checks the release digest, extracts only JPEGs and the supplied labels, validates each decoded RGB image, and preserves partition 1 in `data/dtd.csv`. It rejects exact matches using SHA-256 over the decoded, oriented RGB pixels and dimensions. It also screens for near duplicates using two 64-bit hashes, a Hamming threshold of six on both, and a 16×16 RGB thumbnail mean absolute difference threshold of ten intensity levels. Train takes priority over validation, which takes priority over test.

The prepared dataset contains **5,550 images** in 47 categories. It retained 1,869 train, 1,845 validation and 1,836 test images after dropping 17 exact and 73 near duplicates. Categories retain 103–120 images each. See the [per-category counts and duplicate decisions](reports/dataset_summary.json).

## How it works

```mermaid
flowchart LR
    A["DTD files or image upload"] --> B["Validate and orient RGB"]
    B --> C["Frozen DINOv2 CLS"]
    B --> D["Gabor magnitude statistics"]
    B --> E["HSV histograms"]
    C --> F["Normalize feature groups"]
    D --> F
    E --> F
    F --> G["SQLite features and metadata"]
    F --> H["Weighted query"]
    G --> I["Persisted FAISS IDMap2 / FlatIP"]
    G --> J["Exact custom-weight scoring"]
    H --> I
    H --> J
    I --> K["Streamlit ranked results"]
    J --> K
    G --> K
```

Python ties together PyTorch and Hugging Face Transformers, OpenCV and NumPy, SQLite, FAISS CPU and Streamlit. Pytest covers core behaviour and the real-data smoke test. Matplotlib produces the evaluation chart.

| Feature | Implementation | Rationale |
|---|---|---|
| Structure | DINOv2 Small CLS token with model-specific resize, center crop and RGB normalization. Frozen inference in batches. | The self-supervised ViT provides global features and patch tokens for pattern experiments. The choice reflects the image-only query modality. CNN feature maps and CLIP text alignment suit other retrieval designs, including spatial matching and text prompts. |
| Texture | Four orientations at 0°, 45°, 90° and 135° and four wavelengths at 4, 6, 9 and 12 pixels on 160×160 grayscale. Quadrature Gabor magnitude summarized by mean and standard deviation gives 32 values. | Wavelengths span fine and coarse repetition at the analysis resolution. Each phase kernel has zero mean and unit energy. Sigma is 0.56 times wavelength, aspect ratio is 0.65, and support extends 2.5 sigma on each side. Contrast standardization and removal of border responses reduce brightness and edge artifacts. |
| Colour | OpenCV HSV with 32 hue, 16 saturation and 16 value bins. Hue votes are saturation-weighted and each histogram uses a square-root transform before group normalization. | The bins separate chromatic composition from brightness, and weighting down uncertain hue makes grey regions contribute mostly through saturation and value. Spatial layout is discarded. The evaluation also checks a 12×4×4 joint histogram with low-saturation hue collapsed. |

The model and preprocessing details follow the [DINOv2 paper](https://arxiv.org/abs/2304.07193) and [Transformers DINOv2 documentation](https://huggingface.co/docs/transformers/model_doc/dinov2). The comparison with text-aligned embeddings refers to the [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html).

The groups are independently L2-normalized. For weights $w_i$ summing to one, the fused vector is $[\sqrt{w_1}x_1;\sqrt{w_2}x_2;\sqrt{w_3}x_3]$, normalized again. With nonzero groups this makes the combined inner product $\sum_i w_i(x_i \cdot y_i)$. With a zero group, both vectors' remaining weighted norms determine the denominator. Non-finite feature values become zero before normalization. The initial 50/30/20 preset remains available alongside custom weights and three single-descriptor modes.

SQLite is authoritative for image IDs, paths, labels, indexing status, timestamps and feature vectors. FAISS stores an exact inner-product index with those same IDs. It loads the persisted default index on startup and replaces it atomically after changes. Revision checks allow rebuilding an absent or stale index from persisted vectors. New inserts append to the index when the active IDs form a prefix of the new IDs. Custom weights score the same cached groups directly and normalize both sides. These exact operations are suitable at this gallery size. Approximate indexes would need a measured recall, memory and latency comparison at larger scale.

FAISS documents the normalization required for cosine similarity and the space trade-offs for its index families. [Metric types](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances) · [Index types](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

`index` is resumable at batch boundaries and skips known decoded-pixel digests. `reconcile` checks missing paths and restores their status if the original content reappears. Search omits missing files even before reconciliation. Originals live under `data/raw` and uploads under `storage/uploads`. Back up both directories with `storage/images.db` to preserve the library. Clone or copy the project at a consistent point when no ingestion command is running.

## Search experiments

To rerun the experiments and tests from the project root, use the existing virtual environment.

```powershell
& .venv/Scripts/python.exe -m cbir --device cpu evaluate
& .venv/Scripts/python.exe -m pytest -q
```

- **Category retrieval.** Gallery is the deduplicated training partition. Validation selects weights by mAP. The final test uses the held-out test partition and the same training gallery. Relevance is equality of the primary DTD category. Secondary texture attributes and human pair preferences are outside this protocol.
- **Transformed source retrieval.** A seeded sample of three test images per category receives a deterministic crop, 19° rotation, or resize plus brightness change and JPEG compression. The transformed image is held out and the original is its one relevant result in the full test gallery. This probes invariance to specific edits and source matching.
- **Descriptor experiments.** A smaller controlled gallery holds the same source images and transformed queries fixed while comparing mean patch pooling against CLS, joint HSV against marginal HSV, and a coarser Gabor bank against the default set.
- **Metrics.** Precision@10 is relevant results divided by ten. Recall@10 uses the number of relevant images in the gallery. AP uses precision at each relevant rank over the full ranking. mAP averages AP over queries, and MRR averages the reciprocal of the first relevant rank. Evaluation retrieval timing is full exact ranking with precomputed embeddings. App retrieval timing measures top-K and includes result lookup and filename checks. Feature stages are measured separately with a warmed model.

The underlying reports are [evaluation results](reports/evaluation_results.json), [index construction](reports/index_build.json), [CPU benchmarks](reports/benchmark_results.json), and the [Small/Base comparison](reports/model_comparison.json).

DINOv2 Small was selected for the default 480-dimensional hybrid descriptor, with 384 structural, 32 texture and 64 colour values. On the Ryzen 5 5600 at 168 pixels with four Torch threads, the model-size trial measured 73.3 ms per single image and 18.6 images/s in batches for Small. Base measured 167.1 ms and 6.6 images/s under the same settings. This trial timed model preprocessing and structural extraction. The initial Small load also included the first framework import.

### Results

Category test used 1,836 queries and 1,869 gallery images. Transformed-source test used 141 queries and 1,836 gallery images. With one relevant source per transformed query, a perfect Precision@10 is 0.100.

| Configuration | Category P@10 | Category R@10 | Category mAP | Category MRR | Transformed R@10 | Transformed mAP |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2 | 0.593 | 0.149 | 0.41257 | 0.802 | 0.993 | 0.9825 |
| Gabor | 0.111 | 0.028 | 0.06227 | 0.280 | 0.709 | 0.6089 |
| HSV | 0.071 | 0.018 | 0.04503 | 0.220 | 0.801 | 0.7431 |
| DINOv2 + Gabor | 0.576 | 0.145 | 0.39227 | 0.792 | 0.993 | 0.9791 |
| DINOv2 + HSV | 0.570 | 0.143 | 0.38548 | 0.787 | 1.000 | 0.9868 |
| Hybrid (50/30/20) | 0.557 | 0.140 | 0.37133 | 0.787 | **1.000** | **0.9876** |
| Validation-selected hybrid (90/5/5) | 0.592 | 0.149 | **0.41261** | 0.800 | 0.993 | 0.9862 |

The validation-selected 90/5/5 configuration had the highest category test mAP by 0.00004 over DINOv2 alone. DINOv2 alone led on category Precision@10 and MRR. The 50/30/20 preset lowered category mAP by 0.0412 relative to DINOv2 alone and produced the highest transformed-source mAP. It recovered all 141 sources in the top ten. These are point estimates on one partition and one transformation sample.

Across all 3.43 million test–gallery pairs, DINOv2's mean cosine was 0.273 higher for same-category pairs than for different-category pairs. The gaps were 0.036 for Gabor and 0.039 for HSV. Different DTD categories frequently share similar frequency or colour profiles, so giving those groups half the weight reduced the category signal in this run. Smaller weights preserved it. [Pair diagnostics](reports/category_diagnostics.json)

In the controlled 141-image gallery, mean patch pooling moved transformed-source mAP from 0.9953 to 0.9965, a coarser Gabor filter bank from 0.7580 to 0.7954, and joint HSV from 0.8341 to 0.7785. These experiments use a smaller gallery than the main ablation, and the default pipeline keeps CLS, the original wavelengths and marginal HSV.

![Six-method ablation comparing the two retrieval protocols](reports/charts/ablation.png)

The [validation weight chart](reports/charts/validation_weights.png) highlights the selected three-feature configuration.

### CPU performance

Measured on an AMD Ryzen 5 5600 with four Torch threads, batch size 16 and 5,550 indexed images.

| Operation | Measured performance |
|---|---:|
| Complete first index build, including feature extraction and SQLite writes | 10 min 18 s |
| FAISS construction and persistence within that build | 0.248 s |
| Batched feature extraction, predecoded images | 12.1 images/s |
| Single-image decode and all descriptors, warm model | 107.8 ms mean, 120.4 ms p95 |
| Exact FAISS top 10, cached query features | 2.36 ms mean, 2.86 ms p95 |
| Exact custom-weight top 10, cached query features | 2.78 ms mean, 3.24 ms p95 |
| Persisted FAISS index | 10.7 MB |

All ten Pytest cases passed, including the real DTD smoke test. Rerunning indexing reused all 5,550 feature records with zero new extractions. Headless Chrome verified uploads, custom weights, texture mode, dataset-image queries, the dashboard and mobile layout. An isolated copy of the library was used for the incremental upload check.

## More screenshots

![Dataset explorer in Streamlit](reports/screenshots/explorer.png)

![Evaluation dashboard in Streamlit](reports/screenshots/evaluation.png)

## Limits and next experiments

- DTD primary categories are broad and subjective. A relevant label can cover different colours and motifs, and visually similar images can have different labels. Transformed-source retrieval tests known edit invariance. Fine-grained human judgments would support a separate perceptual benchmark.
- The perceptual duplicate screen can miss crops, mirrors or substantial edits. It uses conservative thresholds to avoid dropping distinct repetitive patterns. The split is held out from parameter selection, with DINOv2 pretraining overlap unknown.
- Gabor and HSV are global summaries. Gabor is sensitive to changes in scale and viewing angle, and HSV largely ignores geometry. The DINOv2 crop can also discard peripheral patterns in wide images. Local feature matching and multi-scale descriptors are possible next experiments.
- Indexed files are assumed immutable. Rebuild into a new storage directory if originals are intentionally replaced at the same paths. SQLite and FAISS are intended for one local library and ordinary desktop concurrency.
