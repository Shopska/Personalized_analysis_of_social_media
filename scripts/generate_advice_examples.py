"""Pre-generate LLM advice for 30–50 creators → ``results/advice_examples.json``.

Run once (Colab or locally) with an API key; the demo and the defense then only READ
this file: no key, no internet, no rate limit during the presentation.

    python scripts/generate_advice_examples.py                    # provider from config
    python scripts/generate_advice_examples.py --provider groq    # one-off override
    python scripts/generate_advice_examples.py --resume           # continue after a quota stop
    python scripts/generate_advice_examples.py --dry-run          # show the JSON prompt only
    python scripts/generate_advice_examples.py --provider templates   # offline placeholder

Which creators: only those with facts that passed the checks (reliable personal slopes of
step-8 groups and/or SHAP gaps/strengths), most facts and largest effects first, plus a
few creators with no reliable advice, so the demo also shows the honest "no advice" text.

Every LLM sentence goes through ``recommend.check_item`` (numbers = the fact's numbers,
no features outside the fact, right direction, experiment wording, no "гарантує");
a sentence that fails is replaced by its template, and the reason is stored in the file.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import recommend as rec  # noqa: E402
from creator_analytics.config import load_config  # noqa: E402
from creator_analytics.llm import LLMSettings, get_client, load_api_keys  # noqa: E402


def select_creators(inputs: dict, n: int, n_no_advice: int) -> tuple[list[str], list[str]]:
    """Creators with the most / strongest checked facts, and a few with none."""
    rel = inputs.get("reliability")
    ids: set[str] = set()
    if rel is not None:
        ids |= set(rel["author_id"].astype(str))
    sv = inputs.get("shap_values")
    if sv is not None:
        ids |= set(sv["author_id"].astype(str))
    scored, empty = [], []
    for aid in sorted(ids):
        facts = rec.collect_facts(aid, inputs)
        if facts:
            kinds = {rec.fact_kind(f) for f in facts}
            scored.append(
                (
                    len(facts),
                    len(kinds),
                    max(f.effect_pct for f in facts),
                    sum(f.effect_pct for f in facts),
                    aid,
                )
            )
        else:
            empty.append(aid)
    scored.sort(reverse=True)
    chosen = [s[-1] for s in scored[:n]]
    step = max(1, len(empty) // max(1, n_no_advice))
    return chosen, empty[::step][:n_no_advice]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--provider", default=None, help="gemini | groq | anthropic | templates")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--n", type=int, default=None, help="creators with advice (default from config)"
    )
    ap.add_argument("--n-no-advice", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=None, help="seconds between LLM calls")
    ap.add_argument("--resume", action="store_true", help="keep creators already done by the LLM")
    ap.add_argument(
        "--dry-run", action="store_true", help="print the prompt for 1 creator and exit"
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    ex_cfg = (cfg.get("llm") or {}).get("examples") or {}
    results_dir = Path(args.results_dir or ROOT / "results")
    out = Path(args.out or results_dir / rec.EXAMPLES_FILE)
    n = args.n or int(ex_cfg.get("n_creators", 40))
    n_none = args.n_no_advice if args.n_no_advice is not None else int(ex_cfg.get("n_no_advice", 5))
    pause = args.sleep if args.sleep is not None else float(ex_cfg.get("sleep_s", 4.0))

    inputs = rec.load_advice_inputs(results_dir)
    if inputs.get("reliability") is None and inputs.get("shap_values") is None:
        print(f"No per_creator_reliability*.csv / shap_final_test.parquet in {results_dir}.")
        return 1
    chosen, no_advice = select_creators(inputs, n, n_none)
    print(
        f"facts from: {inputs.get('reliability_file')}, SHAP: "
        + ("yes" if inputs.get("shap_values") is not None else "NO (run NB17 first for SHAP facts)")
    )
    print(f"selected {len(chosen)} creators with advice + {len(no_advice)} without")

    if args.dry_run:
        facts = rec.collect_facts(chosen[0], inputs)
        print(
            "\n--- SYSTEM ---\n"
            + rec.SYSTEM_PROMPT
            + "\n\n--- USER ---\nФакти:\n"
            + rec.facts_json(facts)
        )
        return 0

    load_api_keys(ROOT / ".env")
    settings = LLMSettings.from_config(cfg, args.provider)
    client = get_client(settings)
    if client is None and settings.provider != "templates":
        keys = {
            "gemini": "GEMINI_API_KEY",
            "groq": "GROQ_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        print(
            f"\nNo API key for provider '{settings.provider}'. Set {keys[settings.provider]} "
            "(Colab: Secrets panel, or .env locally), or use --provider templates."
        )
        return 2
    names = [c.name for c in getattr(client, "clients", [client])] if client else ["templates"]
    print("provider:", " → fallback ".join(names))

    done: dict[str, dict] = {}
    if args.resume and out.exists():
        old = rec.load_advice_examples(out) or {"by_author": {}}
        # keep LLM answers; a "none" only for creators that still have no facts
        done = {
            a: c
            for a, c in old["by_author"].items()
            if c["source"] in ("llm", "mixed") or (c["source"] == "none" and a in no_advice)
        }
        # facts changed since (new NB17 results / code) → generate again
        done = {
            a: c
            for a, c in done.items()
            if [i["fact"]["feature_code"] for i in c["items"] if i.get("fact")]
            == [f.feature for f in rec.collect_facts(a, inputs)]
        }
        print(f"resume: {len(done)} creators kept from {out.name}")

    meta = {
        "provider": settings.provider,
        "model": (
            " → ".join(c.name for c in getattr(client, "clients", [client]))
            if client
            else "templates"
        ),
        "facts_file": inputs.get("reliability_file"),
        "shap_facts": inputs.get("shap_values") is not None,
        "allowed_groups": sorted(inputs.get("allowed_variants") or []),
        "prompt_sha1": hashlib.sha1(rec.SYSTEM_PROMPT.encode()).hexdigest()[:10],
        "selection": f"top {n} by number/size of checked facts + {len(no_advice)} with none",
    }

    advices: list[rec.Advice] = []
    kept_dicts: list[dict] = []
    fails_in_row = 0
    reasons: collections.Counter = collections.Counter()
    t0 = time.time()
    for k, aid in enumerate(chosen + no_advice, 1):
        if aid in done:
            kept_dicts.append(done[aid])
            continue
        a = rec.build_advice(aid, inputs, use_llm=client is not None, client=client)
        advices.append(a)
        for p in a.problems:
            for x in p:
                reasons[x.split(":")[0]] += 1
        print(
            f"[{k:>2}/{len(chosen) + len(no_advice)}] {aid}: {a.source:9s} "
            f"{a.item_sources.count('llm')}/{len(a.facts)} LLM  {a.model}  {a.note[:160]}"
        )
        fails_in_row = fails_in_row + 1 if a.note.startswith("LLM skipped") else 0
        _save(out, advices, kept_dicts, meta)
        if fails_in_row >= 3:
            print(
                "\n3 LLM calls in a row failed (quota / key / network). Progress saved; "
                "fix the cause or wait, then rerun with --resume."
            )
            break
        if client is not None and a.facts:
            time.sleep(pause)

    doc = _save(out, advices, kept_dicts, meta)
    m = doc["meta"]
    print(
        f"\nsaved {out.name}: {m['n_creators']} creators, "
        f"{m['items_from_llm']}/{m['items_total']} items from the LLM, "
        f"by source {m['creators_by_source']} "
        f"({time.time() - t0:.0f}s)"
    )
    if reasons:
        print("LLM items replaced by templates, reasons:", dict(reasons.most_common()))
    return 0


def _save(out: Path, advices: list, kept: list[dict], meta: dict) -> dict:
    doc = rec.examples_document(advices, meta)
    if kept:  # creators kept from an earlier run (--resume)
        doc["creators"] = kept + doc["creators"]
        all_c = doc["creators"]
        cnt = collections.Counter(c["source"] for c in all_c)
        items = [i for c in all_c for i in c["items"] if i.get("fact")]
        doc["meta"].update(
            n_creators=len(all_c),
            creators_by_source=dict(cnt),
            items_total=len(items),
            items_from_llm=sum(i["source"] == "llm" for i in items),
            items_from_templates=sum(i["source"] != "llm" for i in items),
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return doc


if __name__ == "__main__":
    raise SystemExit(main())
