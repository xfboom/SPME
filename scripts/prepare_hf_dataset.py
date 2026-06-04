from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from scripts.aaai_utils import root_path, save_json


HF_DATASET_SERVER = "https://datasets-server.huggingface.co"


PRESETS = {
    "gsm8k": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "train_split": "train",
        "test_split": "test",
        "question_column": "question",
        "answer_column": "answer",
        "answer_marker": "####",
        "output_dir": "data/gsm8k",
        "train_limit": 1000,
        "test_limit": 400,
    }
}


def _retry_delay(exc: Exception, attempt: int) -> float:
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(5.0, float(retry_after))
            except ValueError:
                pass
        return min(30.0 * (attempt + 1), 120.0)
    return min(2.0 * (attempt + 1), 8.0)


def _request_json(endpoint: str, params: dict[str, Any], *, timeout: int, retries: int) -> dict:
    url = f"{HF_DATASET_SERVER}/{endpoint}?{urllib.parse.urlencode(params)}"
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "S-MAPE-final-experiment/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < retries:
                delay = _retry_delay(exc, attempt)
                print(f"[HF data] request failed ({type(exc).__name__}); retry in {delay:.1f}s", flush=True)
                time.sleep(delay)
                continue
    raise RuntimeError(f"Failed to fetch Hugging Face Dataset Viewer endpoint: {url}") from last_error


def _extract_final_answer(raw_answer: Any, marker: str | None) -> str:
    answer = str(raw_answer).strip()
    if marker and marker in answer:
        answer = answer.split(marker)[-1].strip()
    return answer


def _normalize_row(
    *,
    item: dict,
    row_idx: int,
    split: str,
    dataset_label: str,
    question_column: str,
    answer_column: str,
    answer_marker: str | None,
) -> dict | None:
    question = str(item.get(question_column, "")).strip()
    raw_answer = item.get(answer_column, "")
    answer = _extract_final_answer(raw_answer, answer_marker)
    if not question or not answer:
        return None
    sample_id = f"{dataset_label}_{split}_{row_idx:06d}"
    return {
        "id": sample_id,
        "sample_id": sample_id,
        "original_id": sample_id,
        "question": question,
        "answer": answer,
        "raw_answer": str(raw_answer).strip(),
        "source_dataset": dataset_label,
        "source_split": split,
        "source_row_idx": row_idx,
    }


def _fetch_split(
    *,
    dataset: str,
    config: str,
    split: str,
    limit: int,
    page_size: int,
    timeout: int,
    retries: int,
    request_sleep: float,
    dataset_label: str,
    question_column: str,
    answer_column: str,
    answer_marker: str | None,
) -> tuple[list[dict], int | None]:
    rows: list[dict] = []
    offset = 0
    total: int | None = None
    while True:
        length = page_size
        if limit > 0:
            remaining = limit - len(rows)
            if remaining <= 0:
                break
            length = min(length, remaining)

        payload = _request_json(
            "rows",
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            },
            timeout=timeout,
            retries=retries,
        )
        total = payload.get("num_rows_total", total)
        page_rows = payload.get("rows", [])
        if not page_rows:
            break

        for wrapped in page_rows:
            row_idx = int(wrapped.get("row_idx", offset))
            item = wrapped.get("row", {})
            normalized = _normalize_row(
                item=item,
                row_idx=row_idx,
                split=split,
                dataset_label=dataset_label,
                question_column=question_column,
                answer_column=answer_column,
                answer_marker=answer_marker,
            )
            if normalized is not None:
                rows.append(normalized)

        offset += len(page_rows)
        if request_sleep > 0:
            time.sleep(request_sleep)
        if total is not None and offset >= int(total):
            break

    return rows, total


def prepare_hf_dataset(args: argparse.Namespace) -> None:
    preset = PRESETS.get(args.preset, {})
    dataset = args.dataset or preset.get("dataset")
    config = args.config or preset.get("config")
    if not dataset or not config:
        raise ValueError("Provide --dataset and --config, or use a known --preset.")

    train_split = args.train_split or preset.get("train_split", "train")
    test_split = args.test_split or preset.get("test_split", "test")
    question_column = args.question_column or preset.get("question_column", "question")
    answer_column = args.answer_column or preset.get("answer_column", "answer")
    answer_marker = args.answer_marker if args.answer_marker is not None else preset.get("answer_marker")
    output_dir = root_path(args.output_dir or preset.get("output_dir", "data/hf_dataset"))
    dataset_label = args.dataset_label or dataset.replace("/", "_")
    train_limit = args.train_limit if args.train_limit is not None else int(preset.get("train_limit", 0))
    test_limit = args.test_limit if args.test_limit is not None else int(preset.get("test_limit", 0))

    print(f"[HF data] dataset={dataset} config={config}", flush=True)
    print(f"[HF data] train_split={train_split} test_split={test_split}", flush=True)
    print(f"[HF data] limits train={train_limit or 'all'} test={test_limit or 'all'}", flush=True)

    train_rows, train_total = _fetch_split(
        dataset=dataset,
        config=config,
        split=train_split,
        limit=train_limit,
        page_size=args.page_size,
        timeout=args.timeout,
        retries=args.retries,
        request_sleep=args.request_sleep,
        dataset_label=dataset_label,
        question_column=question_column,
        answer_column=answer_column,
        answer_marker=answer_marker,
    )
    test_rows, test_total = _fetch_split(
        dataset=dataset,
        config=config,
        split=test_split,
        limit=test_limit,
        page_size=args.page_size,
        timeout=args.timeout,
        retries=args.retries,
        request_sleep=args.request_sleep,
        dataset_label=dataset_label,
        question_column=question_column,
        answer_column=answer_column,
        answer_marker=answer_marker,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "train.json", train_rows)
    save_json(output_dir / "test.json", test_rows)
    save_json(
        output_dir / "manifest.json",
        {
            "dataset": dataset,
            "config": config,
            "train_split": train_split,
            "test_split": test_split,
            "question_column": question_column,
            "answer_column": answer_column,
            "answer_marker": answer_marker,
            "train_total_reported": train_total,
            "test_total_reported": test_total,
            "train_written": len(train_rows),
            "test_written": len(test_rows),
            "source": "Hugging Face Dataset Viewer API",
        },
    )
    print(f"[HF data] wrote train={len(train_rows)} test={len(test_rows)} to {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare final APPE datasets from Hugging Face Dataset Viewer.")
    parser.add_argument("--preset", default="gsm8k", choices=sorted(PRESETS))
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--train-split", default=None)
    parser.add_argument("--test-split", default=None)
    parser.add_argument("--question-column", default=None)
    parser.add_argument("--answer-column", default=None)
    parser.add_argument("--answer-marker", default=None)
    parser.add_argument("--dataset-label", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-limit", type=int, default=None, help="Omit for preset default; 0 means all available rows.")
    parser.add_argument("--test-limit", type=int, default=None, help="Omit for preset default; 0 means all available rows.")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--request-sleep", type=float, default=0.25)
    args = parser.parse_args()
    if args.page_size < 1 or args.page_size > 100:
        raise ValueError("--page-size must be between 1 and 100 for Dataset Viewer row endpoints.")
    prepare_hf_dataset(args)


if __name__ == "__main__":
    main()
