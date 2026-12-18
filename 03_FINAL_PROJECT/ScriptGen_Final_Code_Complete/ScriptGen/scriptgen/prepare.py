"""Rebuild ScriptGen data from the extracted Cornell corpus. Never load stored pickles."""
import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

from . import data as d


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(root, file, columns):
    with (root / file).open(encoding="latin-1") as src:
        for line in src:
            fields = line.rstrip("\r\n").split(" +++$+++ ", columns - 1)
            if len(fields) != columns:
                raise ValueError(f"Unexpected columns in {file}")
            yield fields


def metadata(gender, position):
    """Only fields that can be supplied independently before writing the scene."""
    sex = {"m": "male", "f": "female"}.get(gender.lower(), "unknown")
    role = "unknown"
    if position.isdigit():
        role = "main" if int(position) <= 3 else "side"
    return d.make_profile(sex, role)


def partition(movie_ids):
    movies = list(dict.fromkeys(movie_ids))
    np.random.default_rng(42).shuffle(movies)
    n = len(movies)
    return {m: "train" if i < int(.8*n) else "val" if i < int(.9*n) else "test"
            for i, m in enumerate(movies)}


def corpus(root, stats):
    genres, cast, lines = {}, {}, {}
    for m, _, _, _, _, raw in rows(root, "movie_titles_metadata.txt", 6):
        tags = ast.literal_eval(raw)
        kept = list(dict.fromkeys(tag for tag in tags if tag in d.MAIN_GENRES))
        genres[m] = kept or ["other" if tags else "unknown"]
    for c, name, m, _, sex, pos in rows(root, "movie_characters_metadata.txt", 6):
        cast[m, c] = (d.normalize_text(name) or "unknown", metadata(sex, pos))
    for lid, c, m, _, raw in rows(root, "movie_lines.txt", 5):
        clean = " ".join(d.normalize_text(raw).split()[:30])
        if clean:
            lines[lid] = (m, c, clean)
        stats["raw_lines"] += 1
    convs = []
    for index, (a, b, m, raw) in enumerate(rows(root, "movie_conversations.txt", 4)):
        ids = ast.literal_eval(raw)
        stats["raw_conversations"] += 1
        if ((m, a) not in cast or (m, b) not in cast or a == b or len(ids) < 2
                or len(set(ids)) < len(ids) or m not in genres or any(
                    i not in lines or lines[i][0] != m or lines[i][1] not in (a, b)
                    for i in ids)):
            stats["invalid_conversations"] += 1
            continue
        convs.append((m, index, a, b, ids))
    splits = partition(row[0] for row in convs)
    seen = set()
    # Protect training membership from changes to held-out text. Deduplicate at
    # the context + response level, ignoring speaker names and punctuation.
    for split in ("train", "val", "test"):
        for movie, index, a, b, ids in convs:
            if splits[movie] != split:
                continue
            name1, p1 = cast[movie, a]
            name2, p2 = cast[movie, b]
            dialogue = [(cast[movie, lines[i][1]][0], lines[i][2]) for i in ids]
            for t in range(1, len(ids)):
                start = max(0, t - d.CONTEXT_TURNS)
                context = dialogue[start:t]
                speaker, target = dialogue[t]
                key = tuple(" ".join(re.findall(r"\w+", text))
                            for _, text in dialogue[start:t+1])
                digest = hashlib.sha256(json.dumps(key).encode()).digest()
                if digest in seen:
                    stats["duplicate_" + split] += 1
                    continue
                seen.add(digest)
                stats["samples_" + split] += 1
                yield dict(split=split, conv_id=index, movie_id=movie, genres=genres[movie],
                           char1_name=name1, char1_profile=p1, char2_name=name2, char2_profile=p2,
                           context=context, n_context=len(context), target_speaker=speaker,
                           target=target, context_ids=ids[start:t], target_id=ids[t])


def arguments(row):
    return tuple(row[k] for k in ("genres", "char1_name", "char1_profile", "char2_name",
                                  "char2_profile", "context", "target_speaker"))


def fitting_text(samples):
    for row in samples:
        if row["split"] == "train":
            yield d.flat_source_text(*arguments(row))
            yield d.target_text(row["target"])


def prepare(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    samples = list(corpus(raw, stats))
    movies = {s: sorted({r["movie_id"] for r in samples if r["split"] == s})
              for s in ("train", "val", "test")}
    if not all(movies.values()):
        raise ValueError("Empty split. Check corpus and input encoding.")
    print(stats, flush=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=10000, special_tokens=d.SPECIAL_TOKENS,
                                  min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(fitting_text(samples), trainer=trainer)
    tok.save(str(out / "tokenizer.json"))
    ids = d.special_ids(tok)

    @lru_cache(maxsize=8192)
    def encode(text):
        return tok.encode(text).ids

    with (out / "samples.jsonl").open("w", encoding="utf8", newline="\n") as dest:
        for row in samples:
            args = arguments(row)
            row["src_ids"] = d.encode_flat(tok, *args)
            row["hdr_ids"] = encode(d.header_text(*args[:5], args[-1]))[:d.MAX_HDR_LEN]
            row["turn_ids"] = [encode(d.turn_text(*turn))[:d.MAX_TURN_LEN] for turn in args[5]]
            row["tgt_ids"] = d.trunc_tgt(encode(d.target_text(row["target"])), ids["<eos>"])
            if ids["<next>"] not in row["src_ids"] or ids["<next>"] not in row["hdr_ids"]:
                raise ValueError("Missing speaker marker")
            dest.write(json.dumps(row, separators=(",", ":")) + "\n")
            for k in ("src_ids", "hdr_ids", "turn_ids", "tgt_ids"):
                del row[k]
    manifest = dict(stats=stats, movies=movies, seed=42, vocab_size=tok.get_vocab_size(),
                    profile="metadata only", tokenizer_fit="train",
                    hashes={p: sha(out/p) for p in ("samples.jsonl", "tokenizer.json")},
                    raw_hashes={p.name: sha(p) for p in raw.glob("movie_*.txt")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(manifest["hashes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/cornell movie-dialogs corpus"))
    parser.add_argument("--out", type=Path, default=Path("data/clean_v2"))
    args = parser.parse_args()
    prepare(args.raw, args.out)
