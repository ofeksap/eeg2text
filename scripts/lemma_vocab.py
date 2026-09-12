#!/usr/bin/env python3
"""Train-only NOUN/VERB/ADJ lemma vocabulary from word-locked ZuCo caches."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

from dataset import SampleKey, split_sample_keys

KEEP_POS = frozenset({"NOUN", "VERB", "ADJ"})
MIN_SENTENCE_FLOOR = 2
TARGET_V = 50
DEFAULT_SPLIT = "held_out_subjects"
PUNCT_STRIP = ".,;:!?\"'`()[]{}"


def index_cache(cache_dir: Path) -> list[tuple[Path, str, int]]:
    records: list[tuple[Path, str, int]] = []
    for path in sorted(cache_dir.glob("*.npz")):
        if path.name.startswith(".") or ".tmp." in path.name:
            continue
        subject_id, _, sent = path.stem.partition("_")
        if not sent.isdigit():
            continue
        records.append((path, subject_id.upper(), int(sent)))
    if not records:
        raise SystemExit(f"No .npz files in {cache_dir}")
    return records


def load_word_texts(path: Path) -> list[str]:
    with np.load(path, allow_pickle=False) as payload:
        if "word_texts" not in payload.files:
            raise SystemExit(
                f"{path.name} has no word_texts. Run attach_word_texts.py first."
            )
        raw = payload["word_texts"]
    return [str(item) for item in raw.tolist()]


def load_spacy(model_name: str = "en_core_web_sm"):
    try:
        import spacy
        from spacy.tokens import Doc
    except ImportError as exc:
        raise SystemExit(
            "spaCy is required. Install with: pip install spacy && "
            "python -m spacy download en_core_web_sm"
        ) from exc
    try:
        nlp = spacy.load(model_name, disable=["parser", "ner"])
    except OSError as exc:
        raise SystemExit(
            f"Missing spaCy model {model_name!r}. "
            f"Run: python -m spacy download {model_name}"
        ) from exc
    return nlp, Doc


def normalize_surface(word: str) -> str:
    return word.strip().strip(PUNCT_STRIP)


def annotate_words(nlp, Doc, words: list[str]):
    """POS + lemma on ZuCo tokenization (do not retokenize)."""
    cleaned = [normalize_surface(word) or " " for word in words]
    doc = Doc(nlp.vocab, words=cleaned)
    for pipe_name in nlp.pipe_names:
        doc = nlp.get_pipe(pipe_name)(doc)
    return doc


def lemma_and_pos(token) -> tuple[str, str]:
    lemma = (token.lemma_ or token.text).strip().lower().strip(PUNCT_STRIP)
    return lemma, str(token.pos_)


def content_lemmas_for_texts(nlp, Doc, texts: list[str]) -> list[tuple[str, str] | None]:
    """Per-word (lemma, pos) if NOUN/VERB/ADJ, else None."""
    if not texts:
        return []
    doc = annotate_words(nlp, Doc, texts)
    out: list[tuple[str, str] | None] = []
    for token in doc:
        lemma, pos = lemma_and_pos(token)
        if pos in KEEP_POS and lemma and any(ch.isalpha() for ch in lemma):
            out.append((lemma, pos))
        else:
            out.append(None)
    return out


def split_records(
    records: list[tuple[Path, str, int]],
    *,
    split: str = DEFAULT_SPLIT,
    val_fraction: float,
    test_fraction: float,
    split_seed: int,
) -> dict[str, list[tuple[Path, str, int]]]:
    keys = [SampleKey(subject_id, sent) for _, subject_id, sent in records]
    train_keys, val_keys, test_keys = split_sample_keys(
        keys,
        split=split,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=split_seed,
    )
    train_set, val_set, test_set = set(train_keys), set(val_keys), set(test_keys)

    def subset(key_set: set[SampleKey]) -> list[tuple[Path, str, int]]:
        return [row for row in records if SampleKey(row[1], row[2]) in key_set]

    return {
        "train": subset(train_set),
        "val": subset(val_set),
        "test": subset(test_set),
    }


def split_subjects(rows: list[tuple[Path, str, int]]) -> list[str]:
    return sorted({subject_id for _, subject_id, _ in rows})


def count_train_lemmas(
    nlp,
    Doc,
    records: list[tuple[Path, str, int]],
) -> list[dict]:
    """Count lemmas by unique sentences / subjects, not EEG epoch multiplicity."""
    n_epochs: Counter[str] = Counter()
    sentences: dict[str, set[int]] = defaultdict(set)
    subjects: dict[str, set[str]] = defaultdict(set)
    slots: dict[str, set[tuple[int, int]]] = defaultdict(set)
    lemma_pos: dict[str, Counter[str]] = defaultdict(Counter)
    for path, subject_id, sent in tqdm(records, desc="count train lemmas"):
        texts = load_word_texts(path)
        for word_i, item in enumerate(content_lemmas_for_texts(nlp, Doc, texts)):
            if item is None:
                continue
            lemma, pos = item
            n_epochs[lemma] += 1
            sentences[lemma].add(int(sent))
            subjects[lemma].add(subject_id)
            slots[lemma].add((int(sent), int(word_i)))
            lemma_pos[lemma][pos] += 1
    stats: list[dict] = []
    for lemma in n_epochs:
        stats.append(
            {
                "lemma": lemma,
                "n_epochs": int(n_epochs[lemma]),
                "n_sentences": len(sentences[lemma]),
                "n_subjects": len(subjects[lemma]),
                "n_slots": len(slots[lemma]),
                "pos": dict(lemma_pos[lemma]),
            }
        )
    return stats


def select_vocab(
    lemma_stats: list[dict],
    *,
    target_v: int = TARGET_V,
    min_sentence_floor: int = MIN_SENTENCE_FLOOR,
) -> list[dict]:
    """Rank: unique sentences, then unique subjects, then unique (sent, word) slots."""
    if not lemma_stats:
        raise SystemExit("No NOUN/VERB/ADJ lemmas in train split.")
    ranked = sorted(
        lemma_stats,
        key=lambda row: (
            -int(row["n_sentences"]),
            -int(row["n_subjects"]),
            -int(row["n_slots"]),
            str(row["lemma"]),
        ),
    )
    eligible = [row for row in ranked if int(row["n_sentences"]) >= min_sentence_floor]
    if not eligible:
        raise SystemExit(
            f"No lemmas with ≥{min_sentence_floor} unique train sentences."
        )
    kept = eligible[:target_v]
    return kept


def split_oov_stats(
    nlp,
    Doc,
    records: list[tuple[Path, str, int]],
    vocab: set[str],
) -> dict[str, int | float]:
    n_words = n_content = n_in_vocab = 0
    for path, _, _ in records:
        texts = load_word_texts(path)
        n_words += len(texts)
        for item in content_lemmas_for_texts(nlp, Doc, texts):
            if item is None:
                continue
            n_content += 1
            if item[0] in vocab:
                n_in_vocab += 1
    n_oov = n_content - n_in_vocab
    return {
        "n_word_epochs": n_words,
        "n_content_nvadj": n_content,
        "n_in_vocab": n_in_vocab,
        "n_oov_content": n_oov,
        "oov_rate_among_content": (n_oov / n_content) if n_content else 0.0,
        "kept_rate_among_all_words": (n_in_vocab / n_words) if n_words else 0.0,
    }


def load_vocab(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "lemmas" not in payload:
        raise SystemExit(f"Invalid lemma vocab file: {path}")
    return payload


def lemma_to_id(vocab: dict) -> dict[str, int]:
    return {lemma: i for i, lemma in enumerate(vocab["lemmas"])}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a train-only V≈50 NOUN/VERB/ADJ lemma vocabulary "
        "ranked by unique sentence occurrences, then unique subjects.",
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--target-v", type=int, default=TARGET_V)
    parser.add_argument(
        "--min-sentence-floor",
        type=int,
        default=MIN_SENTENCE_FLOOR,
        help="Drop lemmas seen in fewer unique train sentences than this "
        "(ZuCo NR is ~349 sentences; 20 is too high for V=50).",
    )
    parser.add_argument(
        "--min-count-floor",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        choices=["within_subject", "mixed_subject", "loso", "held_out_subjects"],
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--spacy-model", type=str, default="en_core_web_sm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    min_sentence_floor = (
        args.min_count_floor
        if args.min_count_floor is not None
        else args.min_sentence_floor
    )
    nlp, Doc = load_spacy(args.spacy_model)
    records = index_cache(args.cache_dir)
    splits = split_records(
        records,
        split=args.split,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
    )
    split_subject_ids = {name: split_subjects(rows) for name, rows in splits.items()}
    print(
        f"Cache {args.cache_dir} | split={args.split} | "
        f"train={len(splits['train'])} val={len(splits['val'])} "
        f"test={len(splits['test'])}"
    )
    print(
        f"  subjects train={split_subject_ids['train']} "
        f"val={split_subject_ids['val']} test={split_subject_ids['test']}"
    )
    lemma_stats = count_train_lemmas(nlp, Doc, splits["train"])
    kept = select_vocab(
        lemma_stats,
        target_v=args.target_v,
        min_sentence_floor=min_sentence_floor,
    )
    lemmas = [row["lemma"] for row in kept]
    vocab_set = set(lemmas)
    split_stats = {
        name: split_oov_stats(nlp, Doc, rows, vocab_set)
        for name, rows in splits.items()
    }
    payload = {
        "lemmas": lemmas,
        "n_classes": len(lemmas),
        "target_v": args.target_v,
        "min_sentence_floor": min_sentence_floor,
        "ranking": "n_unique_sentences, then n_unique_subjects, then n_unique_slots",
        "train_stats": {
            row["lemma"]: {
                "n_sentences": row["n_sentences"],
                "n_subjects": row["n_subjects"],
                "n_slots": row["n_slots"],
                "n_epochs": row["n_epochs"],
            }
            for row in kept
        },
        "pos_mix": {row["lemma"]: row["pos"] for row in kept},
        "keep_pos": sorted(KEEP_POS),
        "split": {
            "name": args.split,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "seed": args.split_seed,
            "n_recordings": {name: len(rows) for name, rows in splits.items()},
            "subjects": split_subject_ids,
        },
        "oov": split_stats,
        "spacy_model": args.spacy_model,
        "cache_dir": str(args.cache_dir.resolve()),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    last = kept[-1] if kept else None
    first = kept[0] if kept else None
    print(
        f"V={len(lemmas)} "
        f"top={first['lemma'] if first else '-'} "
        f"({first['n_sentences'] if first else 0} sents / "
        f"{first['n_subjects'] if first else 0} subj) "
        f"floor50={last['lemma'] if last else '-'} "
        f"({last['n_sentences'] if last else 0} sents / "
        f"{last['n_subjects'] if last else 0} subj) "
        f"wrote {args.output_json}"
    )
    for name, stats in split_stats.items():
        print(
            f"  {name}: in-vocab={stats['n_in_vocab']} / "
            f"content={stats['n_content_nvadj']} / words={stats['n_word_epochs']}"
        )


if __name__ == "__main__":
    main()
