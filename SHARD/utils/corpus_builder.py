"""Build profiling corpus from CodeSearchNet (Python) + Wikitext (text).

WHEN TO USE:
    - Phase0: need corpus to profile SAE activation rates
    - Called by run_phase0.py (or standalone)
    - Before running profile_sae_rates.py

HOW IT WORKS:
    1. Downloads CodeSearchNet Python functions (train split)
    2. Downloads Wikitext-103 raw text (train split)
    3. Reservoir-samples N examples from each (no need to load all data)
    4. Tokenizes with model's tokenizer, keeps only examples with length < max_length
    5. Writes JSONL: {"text": ..., "domain": "python"|"text", "token_ids": [...]}

WHY THIS EXISTS:
    - Need diverse text to compute "text" feature rates (contrast with Python)
    - CodeSearchNet provides real Python functions
    - Wikitext provides natural language text
    - Sampling avoids OOM on large datasets

TYPICAL USAGE:
    python SHARD/corpus_builder.py --model Qwen/Qwen3.5-2B --n-python 400 --n-text 400 --max-length 256

OUTPUT:
    - SHARD/data/python.jsonl (Python corpus)
    - SHARD/data/text.jsonl (text corpus)
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm


def iter_code_search_net_python(split: str):
    # GitHub-derived Python code (functions) from CodeSearchNet.
    ds = load_dataset("code_search_net", "python", split=split)
    # Common fields: func_code_string, docstring, language, etc.
    for row in ds:
        text = row.get("func_code_string") or row.get("code") or ""
        if not isinstance(text, str):
            continue
        yield text


def iter_wikitext(split: str):
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
    for row in ds:
        text = row.get("text") or ""
        if not isinstance(text, str):
            continue
        yield text


def sample_texts(source_iter, *, n: int, min_chars: int, seed: int):
    rng = random.Random(seed)

    # Reservoir sample without loading everything.
    sample: list[str] = []
    seen = 0
    for text in source_iter:
        text = text.strip()
        if len(text) < min_chars:
            continue
        seen += 1
        if len(sample) < n:
            sample.append(text)
        else:
            j = rng.randint(0, seen - 1)
            if j < n:
                sample[j] = text
    return sample


def write_jsonl(
    path: Path,
    *,
    domain: str,
    texts: list[str],
    tokenizer,
    max_length: int,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(tqdm(texts, desc=f"tokenizing:{domain}")):
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                return_attention_mask=False,
                add_special_tokens=True,
            )
            rec = {
                "id": i,
                "domain": domain,
                "text": text,
                "input_ids": enc["input_ids"],
            }
            f.write(json.dumps(rec) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--n-python", type=int, default=200)
    p.add_argument("--n-text", type=int, default=200)
    p.add_argument("--min-chars", type=int, default=200)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("SHARD/data"))
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    python_texts = sample_texts(
        iter_code_search_net_python("train"),
        n=args.n_python,
        min_chars=args.min_chars,
        seed=args.seed,
    )
    other_texts = sample_texts(
        iter_wikitext("train"),
        n=args.n_text,
        min_chars=args.min_chars,
        seed=args.seed + 1,
    )

    write_jsonl(
        args.out_dir / "python.jsonl",
        domain="python",
        texts=python_texts,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    write_jsonl(
        args.out_dir / "text.jsonl",
        domain="text",
        texts=other_texts,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    print(f"Wrote {len(python_texts)} python samples -> {args.out_dir / 'python.jsonl'}")
    print(f"Wrote {len(other_texts)} text samples   -> {args.out_dir / 'text.jsonl'}")


if __name__ == "__main__":
    main()
