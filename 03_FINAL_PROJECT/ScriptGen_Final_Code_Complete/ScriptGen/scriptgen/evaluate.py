"""Paired v2 evaluation. Use validation for model selection. Reserve test for the frozen pair."""
import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from .metrics import history_metrics, text_metrics

VARIANTS = ("full", "no_genre", "no_profile", "last_only", "shuffle")
KINDS = ("baseline", "hierarchical")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def perturb(row, variant, seed):
    """Return a new raw input, leaving the unperturbed example untouched."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    temp = dict(row)
    if variant == "no_genre":
        temp["genres"] = []
    if variant == "no_profile":
        temp["char1_profile"] = temp["char2_profile"] = ""
    if variant == "last_only":
        temp["context"] = row["context"][-1:]
    if variant == "shuffle":
        turns = list(row["context"])
        random.Random(f"{seed}:{row['movie_id']}:{row['conv_id']}:{row['target_id']}").shuffle(turns)
        temp["context"] = turns
    return temp


def encode(row, kind, tokenizer):
    from .data import encode_flat, encode_hier
    from .prepare import arguments
    args = arguments(row)
    inputs = (encode_flat(tokenizer, *args),) if kind == "baseline" else encode_hier(tokenizer, *args)
    return (*inputs, row["tgt_ids"])


def aggregate(records):
    """Each pair stores total NLL and number of scored tokens."""
    pairs = list(records)
    total = sum(n for _, n in pairs)
    loss = math.fsum(x for x, _ in pairs) / total
    if not math.isfinite(loss):
        raise ValueError("Non-finite NLL")
    return dict(samples=len(pairs), tokens=total, nll=loss, ppl=math.exp(loss))


def paired_interval(a, b, seed, draws=2000):
    """Resample movies jointly and recompute the corpus PPL difference."""
    movies = sorted(a)
    if set(a) != set(b) or any(a[m][1] != b[m][1] for m in movies):
        raise ValueError("Mismatched target groups")
    if len(movies) < 2:
        return None
    rng = random.Random(seed)
    diffs = []
    for _ in range(draws):
        sample = rng.choices(movies, k=len(movies))
        tokens = sum(a[m][1] for m in sample)
        ppl = [math.exp(math.fsum(system[m][0] for m in sample) / tokens) for system in (a, b)]
        diffs.append(ppl[1] - ppl[0])
    diffs.sort()
    return dict(movies=len(movies), draws=draws, low=diffs[int(draws*.025)],
                high=diffs[math.ceil(draws*.975)-1])


def run(args):
    import torch
    from tokenizers import Tokenizer
    from .data import make_collate_flat, make_collate_hier
    from .generate import generate_batch
    from .model import count_parameters, load_model
    from .prepare import sha
    from .human import make_forms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = Path("data/clean_v2")
    manifest = read(folder / "manifest.json")
    for filename in ("tokenizer.json", "samples.jsonl"):
        if sha(folder / filename) != manifest["hashes"][filename]:
            raise ValueError(f"Modified {filename}")
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    pad = tok.token_to_id("<pad>")
    output = Path("results/v2") / args.split
    if args.split == "test" and (output / "summary.json").exists():
        raise FileExistsError("Existing test summary. Archive the experiment before independent replication.")
    output.mkdir(parents=True, exist_ok=True)
    with (folder / "samples.jsonl").open(encoding="utf8") as source:
        rows = [r for r in map(json.loads, source) if r["split"] == args.split]
    if not rows:
        raise ValueError("Empty split")
    prompts = random.Random(args.seed).sample(rows, min(args.samples, len(rows)))
    examples = [dict(movie_id=r["movie_id"], conv_id=r["conv_id"], target_id=r["target_id"],
                     genres=r["genres"], context=r["context"], target_speaker=r["target_speaker"],
                     reference=r["target"]) for r in prompts]
    summary = dict(args=vars(args), device=device, torch=str(torch.__version__), hashes=manifest["hashes"],
                   generation=dict(samples=len(prompts), top_k=40, temperature=.8, reranking=False))
    movies = {}
    for kind in KINDS:
        run_dir = Path("runs") / kind
        config = read(run_dir / "config.json")
        if config["hashes"] != manifest["hashes"]:
            raise ValueError("Training and evaluation data differ")
        path = run_dir / "best.pt"
        model = load_model(kind, str(path), tok.get_vocab_size(), pad, device)
        system = summary[kind] = dict(parameters=count_parameters(model), checkpoint_sha256=sha(path),
                                    interventions={}, generation={})
        collate = (make_collate_flat if kind == "baseline" else make_collate_hier)(pad)

        def batches(data, variant):
            for i in range(0, len(data), args.batch):
                chunk = data[i:i + args.batch]
                inputs = [encode(perturb(r, variant, args.seed), kind, tok) for r in chunk]
                yield chunk, [x.to(device) for x in collate(inputs)]

        with torch.inference_mode():
            for variant in VARIANTS:
                pairs, by_length, by_movie = [], defaultdict(list), defaultdict(list)
                for chunk, batch in batches(rows, variant):
                    *source, decoder, labels = batch
                    logits = model(*source, decoder)
                    scores = torch.nn.functional.cross_entropy(
                        logits.float().transpose(1, 2), labels, ignore_index=pad, reduction="none")
                    losses = scores.double().sum(1).tolist()
                    counts = labels.ne(pad).sum(1).tolist()
                    for row, loss, n in zip(chunk, losses, counts, strict=True):
                        pairs.append((loss, n))
                        by_length[len(row["context"])].append((loss, n))
                        by_movie[row["movie_id"]].append((loss, n))
                    del logits, scores
                system["interventions"][variant] = aggregate(pairs)
                if variant == "full":
                    system["by_history"] = {k: aggregate(v) for k, v in by_length.items()}
                    movies[kind] = {m: (math.fsum(x for x, _ in v), sum(n for _, n in v))
                                    for m, v in by_movie.items()}
                print(kind, variant, aggregate(pairs), flush=True)
            for mode in ("greedy", "top_k"):
                generator = torch.Generator(device=device).manual_seed(args.seed)
                hyps = []
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                for _, batch in batches(prompts, "full"):
                    hyps.extend(generate_batch(model, tuple(batch[:-2]), tok, greedy=mode == "greedy",
                                              generator=generator, top_k=40, temperature=.8))
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                system["generation"][mode] = dict(
                    text_metrics([r["target"] for r in prompts], hyps),
                    **history_metrics(prompts, hyps), batch_ms_per_reply=1000 * elapsed / len(hyps))
                for ex, hyp in zip(examples, hyps, strict=True):
                    ex[f"{kind}_{mode}"] = hyp
        del model
    summary["hier_minus_flat_ppl_ci95"] = paired_interval(*[movies[k] for k in KINDS], args.seed)
    save(output / "movie_nll_tokens.json", movies)
    save(output / "examples.json", examples)
    make_forms(examples, output / "human", args.seed)
    save(output / "summary.json", summary)
    print(output / "summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--locked", action="store_true", help="Confirm frozen test configuration")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--samples", type=int, default=1000, help="Paired generations. NLL uses all rows.")
    p.add_argument("--seed", type=int, default=42)
    options = p.parse_args()
    if options.split == "test" and not options.locked:
        p.error("Freeze model and decoding choices first, then use --locked")
    if min(options.batch, options.samples) < 1:
        p.error("Batch and sample counts must be positive")
    run(options)

