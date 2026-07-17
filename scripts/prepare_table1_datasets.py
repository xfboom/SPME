from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from scripts.aaai_utils import root_path, save_json
DATASETS = ("gsm8k", "bbh_reasoning", "lsat_ar")

GSM8K_URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}
BBH_URL = "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{config}.json"
LSAT_AR_URL = "https://raw.githubusercontent.com/ruixiangcui/AGIEval/main/data/v1/lsat-ar.jsonl"


def _sample_id(dataset: str, split: str, source: str, row_idx: int) -> str:
    source = source.replace("/", "_").replace("-", "_")
    return f"{dataset}_{source}_{split}_{row_idx:06d}"


def normalize_gsm8k(item: dict, *, split: str, row_idx: int) -> dict | None:
    question = str(item.get("question", "")).strip()
    raw_answer = str(item.get("answer", "")).strip()
    answer = raw_answer.rsplit("####", 1)[-1].strip()
    if not question or not answer:
        return None
    sid = _sample_id("gsm8k", split, "main", row_idx)
    return {
        "id": sid,
        "sample_id": sid,
        "original_id": sid,
        "question": question,
        "answer": answer,
        "raw_answer": raw_answer,
        "source_dataset": "openai/gsm8k",
        "source_config": "main",
        "source_split": split,
        "source_row_idx": row_idx,
    }


def normalize_bbh(
    item: dict,
    *,
    split: str,
    row_idx: int,
    config: str,
) -> dict | None:
    question = str(item.get("inputs", item.get("input", ""))).strip()
    targets = item.get("targets", item.get("target", []))
    if isinstance(targets, list):
        answer = str(targets[0]).strip() if targets else ""
    else:
        answer = str(targets).strip()
    if not question or not answer:
        return None
    sid = _sample_id("bbh_reasoning", split, config, row_idx)
    return {
        "id": sid,
        "sample_id": sid,
        "original_id": sid,
        "question": question,
        "answer": answer,
        "source_dataset": "lukaemon/bbh",
        "source_config": config,
        "source_split": split,
        "source_row_idx": row_idx,
    }


def normalize_lsat_ar(item: dict, *, split: str, row_idx: int) -> dict | None:
    context = str(item.get("context", item.get("passage", ""))).strip()
    stem = str(item.get("question", "")).strip()
    choices = item.get("answers", item.get("choices", item.get("options", [])))
    if isinstance(choices, dict):
        choices = choices.get("text", [])
    choices = list(choices or [])
    label = item.get("label")
    if isinstance(label, str) and len(label.strip()) == 1 and label.strip().upper() in "ABCDEF":
        label_idx = ord(label.strip().upper()) - ord("A")
    else:
        try:
            label_idx = int(label)
        except (TypeError, ValueError):
            label_idx = -1
    if label_idx < 0 or label_idx >= len(choices) or not stem:
        return None
    option_lines = []
    for idx, choice in enumerate(choices):
        text = str(choice).strip()
        prefix = f"({chr(65 + idx)})"
        option_lines.append(text if text.startswith(prefix) else f"{prefix} {text}")
    question = "\n\n".join(part for part in [context, stem, "Options:\n" + "\n".join(option_lines)] if part)
    answer = f"({chr(65 + label_idx)})"
    sid = _sample_id("lsat_ar", split, "default", row_idx)
    return {
        "id": sid,
        "sample_id": sid,
        "original_id": sid,
        "question": question,
        "answer": answer,
        "source_dataset": "ruixiangcui/AGIEval",
        "source_config": "lsat-ar",
        "source_split": split,
        "source_row_idx": row_idx,
    }


def _download_text(url: str, *, timeout: int, retries: int) -> str:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "APPE-Table1-reproduction/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt < retries:
                delay = min(2.0 * (attempt + 1), 10.0)
                print(f"[Table1 data] download failed; retry in {delay:.1f}s: {url}", flush=True)
                time.sleep(delay)
    raise RuntimeError(f"Failed to download Table 1 source: {url}") from last_error


def _download_records(url: str, *, timeout: int, retries: int) -> list[dict]:
    text = _download_text(url, timeout=timeout, retries=retries)
    if url.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("examples"), list):
        return payload["examples"]
    raise ValueError(f"Unsupported JSON structure from {url}")


def prepare_dataset(
    name: str,
    *,
    output_root: str | Path = "data/table1",
    train_limit: int = 0,
    test_limit: int = 0,
    timeout: int = 60,
    retries: int = 5,
) -> Path:
    if name not in DATASETS:
        raise ValueError(f"Unknown Table 1 dataset: {name}")
    out_dir = root_path(output_root) / name
    source_records: list[dict[str, Any]] = []

    if name == "gsm8k":
        raw_train = _download_records(GSM8K_URLS["train"], timeout=timeout, retries=retries)
        raw_test = _download_records(GSM8K_URLS["test"], timeout=timeout, retries=retries)
        train = [normalize_gsm8k(row, split="train", row_idx=idx) for idx, row in enumerate(raw_train)]
        test = [normalize_gsm8k(row, split="test", row_idx=idx) for idx, row in enumerate(raw_test)]
        train = [row for row in train if row is not None]
        test = [row for row in test if row is not None]
        if train_limit > 0:
            train = train[:train_limit]
        if test_limit > 0:
            test = test[:test_limit]
        source_records.extend(
            [
                {"url": GSM8K_URLS["train"], "source_split": "train", "available": len(raw_train), "written": len(train)},
                {"url": GSM8K_URLS["test"], "source_split": "test", "available": len(raw_test), "written": len(test)},
            ]
        )
    elif name == "bbh_reasoning":
        # The public BBH release has a single test split. We combine the three
        # paper task families (all three Logical Deduction sizes), shuffle with
        # a fixed data-construction seed, and reserve a clean held-out pool
        # before APPE performs its seed-specific internal splitting.
        pool = []
        bbh_configs = (
            "boolean_expressions",
            "causal_judgement",
            "logical_deduction_three_objects",
            "logical_deduction_five_objects",
            "logical_deduction_seven_objects",
        )
        for config in bbh_configs:
            url = BBH_URL.format(config=config)
            raw = _download_records(url, timeout=timeout, retries=retries)
            normalized = [
                normalize_bbh(row, split="source_test", row_idx=idx, config=config) for idx, row in enumerate(raw)
            ]
            normalized = [row for row in normalized if row is not None]
            pool.extend(normalized)
            source_records.append({"url": url, "source_split": "test", "available": len(raw), "written": len(normalized)})
        random.Random(2024).shuffle(pool)
        heldout_size = test_limit if test_limit > 0 else min(200, max(1, len(pool) // 5))
        test = pool[:heldout_size]
        train = pool[heldout_size:]
        if train_limit > 0:
            train = train[:train_limit]
    else:
        raw = _download_records(LSAT_AR_URL, timeout=timeout, retries=retries)
        pool = [normalize_lsat_ar(row, split="source", row_idx=idx) for idx, row in enumerate(raw)]
        pool = [row for row in pool if row is not None]
        random.Random(2024).shuffle(pool)
        heldout_size = test_limit if test_limit > 0 else min(60, max(1, len(pool) - 1))
        test = pool[:heldout_size]
        train = pool[heldout_size:]
        if train_limit > 0:
            train = train[:train_limit]
        source_records.append({"url": LSAT_AR_URL, "source_split": "single", "available": len(raw), "written": len(pool)})

    if not train or not test:
        raise RuntimeError(f"Downloaded empty train/test data for {name}: train={len(train)}, test={len(test)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "train.json", train)
    save_json(out_dir / "test.json", test)
    save_json(
        out_dir / "manifest.json",
        {
            "table": 1,
            "dataset": name,
            "train_written": len(train),
            "test_written": len(test),
            "sources": source_records,
            "notes": (
                "GSM8K preserves its source train/test split. BBH and AGIEval LSAT-AR each have a single public "
                "evaluation pool, so they are deterministically shuffled with seed 2024 and partitioned before "
                "APPE creates its seed-specific internal splits."
            ),
        },
    )
    print(f"[Table1 data] {name}: train={len(train)} test={len(test)} -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize the three datasets used by paper Table 1.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output-root", default="data/table1")
    parser.add_argument("--train-limit", type=int, default=0, help="0 downloads all available rows.")
    parser.add_argument("--test-limit", type=int, default=0, help="0 downloads all available rows.")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    for name in args.datasets:
        prepare_dataset(
            name,
            output_root=args.output_root,
            train_limit=args.train_limit,
            test_limit=args.test_limit,
            timeout=args.timeout,
            retries=args.retries,
        )


if __name__ == "__main__":
    main()
