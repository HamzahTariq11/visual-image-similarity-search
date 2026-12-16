from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps
import streamlit as st

from cbir.features import DEFAULT_WEIGHTS, GROUPS, weights_for
from cbir.images import InvalidImage, read_image
from cbir.library import Library
from cbir.settings import ROOT, load_settings


st.set_page_config(page_title="Image Similarity Search", page_icon="🔍", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1340px; padding-top: 2.7rem; padding-bottom: 4rem;}
[data-testid="stImage"] img {border-radius: 9px;}
[data-testid="stFileUploaderDropzone"] {border: 1px dashed #aabbd0;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #dce5ef;
  padding: .85rem 1.1rem; border-radius: 10px;}
@media (max-width: 680px) {
 [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
 [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width: 145px;}
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def open_library(settings):
    return Library(settings)


@st.cache_data(max_entries=384, show_spinner=False)
def thumbnail(path: str, modified: int, width=480, height=320):
    fitted = ImageOps.contain(read_image(Path(path)).image, (width, height))
    canvas = Image.new("RGB", (width, height), "#eaf0f6")
    canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    return canvas


def display_image(record, width=480, height=320):
    try:
        st.image(thumbnail(str(record.path), record.path.stat().st_mtime_ns, width, height),
                 width="stretch")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.caption("Image file unavailable")


def select_source(record):
    st.session_state["existing"] = record.id
    st.session_state["source"] = "Dataset image"
    st.session_state["page"] = "Image search"


def search_page(library, snapshot):
    controls, results = st.columns([1, 2.6], gap="large")
    query = None
    exclude_id = None
    extraction = 0.0
    with controls:
        st.subheader("Query image")
        source = st.radio("Image source", ["Upload an image", "Dataset image"], horizontal=True,
                          key="source", label_visibility="collapsed")
        if source == "Upload an image":
            uploaded = st.file_uploader("Choose a query image", type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"],
                                        key="query_upload", label_visibility="collapsed")
            if uploaded:
                content = uploaded.getvalue()
                fingerprint = sha256(content).hexdigest()
                cached = st.session_state.get("query_cache")
                try:
                    if cached is None or cached[0] != fingerprint or cached[1] != library.settings.feature_version:
                        with st.spinner("Extracting image features…"):
                            started = perf_counter()
                            decoded = read_image(content)
                            query = library.extractor.extract([decoded.image])[0]
                            extraction = perf_counter() - started
                            preview = ImageOps.contain(decoded.image, (288, 216))
                            cached = (fingerprint, library.settings.feature_version, query, preview, extraction)
                            st.session_state["query_cache"] = cached
                    _, _, query, preview, extraction = cached
                    st.image(preview)
                except InvalidImage as error:
                    st.error(str(error))
                except (RuntimeError, OSError) as error:
                    st.error(f"Feature extraction failed. {error}")
        else:
            existing = st.session_state.get("existing")
            positions = snapshot.ids.searchsorted(existing) if existing is not None else len(snapshot.ids)
            if positions < len(snapshot.ids) and snapshot.ids[positions] == existing:
                record = snapshot.records[positions]
                display_image(record)
                st.caption(f"{record.filename} · {record.category}")
                query = snapshot.features[positions]
                exclude_id = record.id
            else:
                st.info("Choose an image in the Dataset explorer.")

        st.divider()
        mode = st.selectbox("Search mode", ("Hybrid", "DINOv2 only", "Texture only", "Colour only"))
        top = st.slider("Number of results", 1, 30, 9, 1)
        modes = {"DINOv2 only": (1, 0, 0), "Texture only": (0, 1, 0), "Colour only": (0, 0, 1)}
        if mode == "Hybrid":
            with st.expander("Feature weights", expanded=True):
                raw = tuple(st.slider(name, 0, 100, round(default * 100), key=f"weight_{name}")
                            for name, default in zip(GROUPS, DEFAULT_WEIGHTS))
                weights = weights_for(raw) if any(raw) else None
                if weights:
                    st.caption("Effective weights · " + " / ".join(f"{w:.1%}" for w in weights))
                else:
                    st.warning("Set at least one weight above zero.")
        else:
            weights = modes[mode]

    with results:
        st.subheader("Similar images")
        if not snapshot.records:
            st.info("The library is empty. Build the DTD index or add images in Dataset explorer.")
        elif query is None:
            st.info("Upload an image or choose one from the dataset to see its closest matches.")
        elif weights:
            started = perf_counter()
            try:
                hits = library.search(query, top, weights, exclude_id)
            except ValueError as error:
                st.warning(str(error))
                return
            elapsed = (perf_counter() - started) * 1000
            detail = f"{len(hits)} matches · Retrieval {elapsed:.1f} ms"
            detail += f" · Feature extraction {extraction * 1000:.1f} ms" if extraction else " · Cached query features"
            st.caption(detail)
            for offset in range(0, len(hits), 3):
                for column, hit in zip(st.columns(3, gap="medium"), hits[offset:offset+3]):
                    with column:
                        with st.container(border=True):
                            display_image(hit.image)
                            st.text(f"{hit.image.category} · {hit.score:.3f}")
                            st.caption(" · ".join(f"{name} {score:.3f}" for name, score in
                                                 zip(GROUPS, hit.groups, strict=True)))


def explore(library, snapshot):
    records = snapshot.records
    categories = Counter(record.category for record in records)
    sources = Counter(record.source for record in records)
    for col, label, value in zip(st.columns(3), ("Indexed images", "Categories", "Sources"),
                                 (len(records), len(categories), len(sources))):
        col.metric(label, f"{value:,}")
    with st.expander("Add images"):
        with st.form("add_images", clear_on_submit=True):
            uploads = st.file_uploader("Image files", accept_multiple_files=True,
                                       type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"])
            upload_category = st.text_input("Category", max_chars=80)
            confirmed = st.form_submit_button("Add to index", type="primary")
        if confirmed and uploads:
            messages = []
            with st.spinner("Adding images to the index…"):
                for file in uploads:
                    try:
                        image_id, inserted = library.add(file.getvalue(), file.name, upload_category)
                        messages.append(f"{file.name} · {'indexed' if inserted else 'already indexed'} · ID {image_id}")
                    except (RuntimeError, OSError, ValueError) as error:
                        messages.append(f"{file.name} · {error}")
            st.session_state["add_messages"] = messages
            st.rerun()
        for message in st.session_state.pop("add_messages", []):
            st.text(message)
    filter_area, pages = st.columns([3, 1])
    with filter_area:
        category = st.selectbox("Category", [None, *sorted(categories)],
                                format_func=lambda name: "All categories" if name is None
                                else f"{name} ({categories[name]})")
    visible = [record for record in records if category is None or record.category == category]
    size = 12
    with pages:
        page = st.number_input("Page", 1, max(1, (len(visible) + size - 1) // size),
                               value=1, step=1, key=f"page_{category}")
    current = visible[(page - 1) * size:page * size]
    if not current:
        st.info("Add images or index the DTD dataset to populate the explorer.")
    for offset in range(0, len(current), 4):
        for column, record in zip(st.columns(4), current[offset:offset+4]):
            with column:
                with st.container(border=True):
                    display_image(record)
                    st.text(record.category)
                    st.caption(record.filename)
                    st.button("Find similar", key=f"search_{record.id}", on_click=select_source, args=(record,))


def dashboard():
    path = ROOT / "reports" / "evaluation_results.json"
    if not path.is_file():
        st.info("Run the evaluation to populate this view.")
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    protocol = st.selectbox("Relevance protocol", ["Held-out categories", "Transformed source images",
                                                 "Validation weight sweep"])
    key = {"Held-out categories": "category_test", "Transformed source images": "transformed_test",
           "Validation weight sweep": "validation"}[protocol]
    results = report[key]
    config = max(results, key=lambda name: results[name]["map"])
    winner = results[config]
    for col, label, value in zip(st.columns(3), ("Highest mAP", "Queries", "Gallery images"),
                                (f"{winner['map']:.3f}", winner["query_count"], winner["gallery_count"])):
        col.metric(label, value)
    st.caption(config)
    st.dataframe(
        [{"Configuration": name, "Precision@10": values["precision_at_k"],
          "Recall@10": values["recall_at_k"], "mAP": values["map"], "MRR": values["mrr"],
          "Full ranking (ms)": values["retrieval_mean_ms"],
          "Extraction (ms)": values.get("feature_mean_ms", values.get("feature_mean_ms_batched"))}
         for name, values in results.items()], hide_index=True, width="stretch",
        column_config={name: st.column_config.NumberColumn(format="%.3f") for name in (
            "Precision@10", "Recall@10", "mAP", "MRR", "Full ranking (ms)", "Extraction (ms)",
        )},
    )
    if key == "transformed_test":
        st.caption("Extraction time is per image within a batch.")
    chart = ROOT / "reports" / "charts" / ("validation_weights.png" if key == "validation" else "ablation.png")
    if chart.is_file():
        st.image(str(chart), width="stretch")
    experiments = report.get("descriptor_experiments")
    if experiments:
        with st.expander("Descriptor experiments"):
            st.dataframe(
                [{"Variant": name, "Baseline mAP": value["baseline"]["map"],
                  "Variant mAP": value["alternative"]["map"], "Queries": value["baseline"]["query_count"]}
                 for name, value in experiments.items()],
                hide_index=True, width="stretch",
                column_config={name: st.column_config.NumberColumn(format="%.3f")
                               for name in ("Baseline mAP", "Variant mAP")},
            )


try:
    library = open_library(load_settings())
    snapshot = library.snapshot()
except (OSError, RuntimeError, ValueError) as error:
    st.error(str(error))
    st.stop()

st.title("Image Similarity Search")
page = st.radio("Application view", ["Image search", "Dataset explorer", "Evaluation"],
                horizontal=True, key="page", label_visibility="collapsed")
st.divider()
if page == "Image search":
    search_page(library, snapshot)
elif page == "Dataset explorer":
    explore(library, snapshot)
else:
    dashboard()
