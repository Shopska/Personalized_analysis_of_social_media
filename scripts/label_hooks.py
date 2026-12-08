"""Label the hook of every video (plan step 6, group ``hooks``) and draw the review sample.

    python scripts/label_hooks.py                 # zero-shot model from config (GPU!)
    python scripts/label_hooks.py --backend rules # keyword baseline, no model download
    python scripts/label_hooks.py --limit 2000    # quick try on the first videos

Writes ``new_groups.hooks.labels_path`` (a cache: videos already labelled with the same
model are skipped), the stratified review sample (``review_n`` rows, empty
``human_label`` column) and an export of ``review_export_n`` rows for manual checking.
Only videos of creators kept by ``data.min_videos_per_creator`` are labelled.
Run from the project root.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from creator_analytics import hooks  # noqa: E402
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.data import filter_creators, load_raw_table  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--backend", choices=["zero_shot", "rules"], default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="label only the first N videos")
    p.add_argument("--export-n", type=int, default=None, help="rows to export (30-50)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    hc = cfg["new_groups"]["hooks"]
    backend = args.backend or hc.get("backend", "zero_shot")
    cats = hc.get("categories", hooks.CATEGORIES)

    videos = load_raw_table(cfg["paths"]["raw_dir"], "videos")
    videos = filter_creators(
        videos, cfg["data"]["author_column"], cfg["data"]["min_videos_per_creator"]
    )
    videos = videos[["video_id", "transcript", "sticker_text"]].drop_duplicates("video_id")
    if args.limit:
        videos = videos.head(args.limit)
    kwargs = {}
    if backend == "zero_shot":
        kwargs = {
            "model": args.model or hc.get("model", hooks.DEFAULT_MODEL),
            "batch_size": args.batch_size or hc.get("batch_size", 64),
        }
    print(f"Labelling {len(videos):,} videos with backend={backend} {kwargs}")
    t0 = time.time()
    labels = hooks.label_hooks(
        videos,
        backend=backend,
        categories=cats,
        n_words=hc.get("n_words", 15),
        cache_path=hc["labels_path"],
        **kwargs,
    )
    print(f"Done in {time.time() - t0:.0f}s -> {hc['labels_path']} ({len(labels):,} rows)")

    with_text = labels["hook_category"].ne(hooks.NONE)
    print(f"Videos with hook text: {with_text.mean():.1%}")
    print(labels["hook_category"].value_counts(normalize=True).round(3).to_string())
    print(
        f"Uncertain labels (needs_review) among videos with text: "
        f"{labels.loc[with_text, 'needs_review'].mean():.1%}"
    )

    sample = hooks.review_sample(
        labels, n=hc.get("review_n", 250), seed=cfg["seed"], categories=cats
    )
    Path(hc["review_sample_path"]).parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(hc["review_sample_path"], index=False)
    export_n = args.export_n or hc.get("review_export_n", 40)
    export = hooks.export_for_review(
        sample, hc["review_export_path"], n=export_n, seed=cfg["seed"], categories=cats
    )
    print(
        f"Review sample: {len(sample)} rows, {int(sample['needs_review'].sum())} uncertain "
        f"-> {hc['review_sample_path']}\nExport for manual check: {len(export)} rows "
        f"({int(export['needs_review'].sum())} uncertain) -> {hc['review_export_path']}"
    )
    pd.set_option("display.max_colwidth", 80)
    print(export[["hook_category", "hook_confidence", "hook_text"]].head(8).to_string())


if __name__ == "__main__":
    main()
