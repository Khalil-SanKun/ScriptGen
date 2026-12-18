"""Train one model from scratch or resume its last completed epoch."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import make_collate_flat, make_collate_hier
from .model import BaselineTransformer, HierarchicalTransformer, count_parameters
from .prepare import sha


def load_data(data, kind, batch, limit):
    """Verify frozen data, loading only tensors' source IDs for train/validation."""
    manifest = json.loads((data / "manifest.json").read_text())
    for name in ("samples.jsonl", "tokenizer.json"):
        if sha(data / name) != manifest["hashes"][name]:
            raise ValueError(f"Data changed: {name}")
    flat = kind == "baseline"
    keys = ("src_ids", "tgt_ids") if flat else ("hdr_ids", "turn_ids", "tgt_ids")
    sets = {"train": [], "val": []}
    with (data / "samples.jsonl").open(encoding="utf8") as f:
        for line in f:
            if line.startswith('{"split":"test"'):
                break  # prepare writes split blocks in train, val, test order
            row = json.loads(line)
            split = row["split"]
            if split in sets and (not limit or len(sets[split]) < limit):
                sets[split].append(tuple(row[key] for key in keys))
    collate = (make_collate_flat if flat else make_collate_hier)(0)
    for key, rows in sets.items():
        expected = manifest["stats"]["samples_" + key]
        if len(rows) != (min(limit, expected) if limit else expected):
            raise ValueError(f"Incomplete split: {key}")
    loaders = {key: DataLoader(rows, batch_size=batch, shuffle=(key == "train"),
                               collate_fn=collate, pin_memory=torch.cuda.is_available())
               for key, rows in sets.items()}
    return manifest, loaders


def run_epoch(model, loader, device, optimizer=None, scheduler=None, scaler=None, smoothing=0.0):
    """Return token-weighted objective. Validation is always unsmoothed."""
    training = optimizer is not None
    model.train(training)
    total, tokens, skipped = 0.0, 0, 0
    amp = device == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(loader, 1):
            *inputs, labels = [x.to(device, non_blocking=True) for x in batch]
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=dtype, enabled=amp):
                logits = model(*inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1), ignore_index=0,
                                       label_smoothing=smoothing if training else 0.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite objective at batch {i}")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                               error_if_nonfinite=not scaler.is_enabled())
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
                else:
                    skipped += 1
            n = int(labels.ne(0).sum())
            total += loss.item() * n
            tokens += n
            if i in (1, 10, 50) or i % 100 == 0 or i == len(loader):
                print(f"{'train' if training else 'val'} {i}/{len(loader)} "
                      f"objective={total/tokens:.5f} elapsed={time.perf_counter()-start:.1f}s",
                      flush=True)
    if training and skipped == len(loader):
        raise FloatingPointError("No successful optimization steps")
    return total / tokens, tokens, skipped


def save_atomic(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Avoid an inference fast path that can mix half inputs with float weights.
    torch.backends.mha.set_fastpath_enabled(False)
    run = args.runs / args.kind
    run.mkdir(exist_ok=True, parents=True)
    last = run / "last.pt"
    if not args.resume and (last.exists() or (run / "best.pt").exists()):
        raise FileExistsError("Use --resume or a different --runs directory")
    if args.limit and args.runs.resolve() == Path("runs").resolve():
        raise ValueError("Use --runs smoke_runs to isolate limited-data checks")
    manifest, loaders = load_data(args.data, args.kind, args.batch, args.limit)
    cls = BaselineTransformer if args.kind == "baseline" else HierarchicalTransformer
    model = cls(manifest["vocab_size"], pad_id=0).to(device)
    config = {k: v for k, v in vars(args).items()
              if k not in ("data", "runs", "resume", "epochs", "patience")}
    config.update(hashes=manifest["hashes"], parameters=count_parameters(model),
                  vocab_size=manifest["vocab_size"], device=device, torch=str(torch.__version__))
    print(config, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: min((step + 1) / args.warmup, (args.warmup / (step + 1)) ** .5))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and not torch.cuda.is_bf16_supported())
    best = anchor = math.inf
    stale = 0
    history = []
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Data, runtime or optimization configuration changed since checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        random.setstate(state["random"])
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        best, anchor, stale, history = (state[k] for k in ("best", "anchor", "stale", "history"))
        if not (run / "best.pt").exists() or sha(run / "best.pt") != state["best_sha"]:
            if history[-1]["val_nll"] != best:
                raise ValueError("Previous best weights missing or inconsistent")
            save_atomic(model.state_dict(), run / "best.pt")
        del state
    (run / "config.json").write_text(json.dumps(dict(config, epochs=args.epochs,
                                                     patience=args.patience), indent=2))
    for epoch in range(len(history) + 1, args.epochs + 1):
        if stale >= args.patience:
            break
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tic = time.perf_counter()
        train, n, skipped = run_epoch(model, loaders["train"], device, opt, scheduler, scaler,
                                      args.smoothing)
        val, m, _ = run_epoch(model, loaders["val"], device)
        improved = val < best
        best = min(val, best)
        if anchor - val >= args.delta:
            anchor, stale = val, 0
        else:
            stale += 1
        record = dict(epoch=epoch, train_objective=train, val_nll=val, val_ppl=math.exp(val),
                      train_tokens=n, val_tokens=m, lr=scheduler.get_last_lr()[0],
                      skipped_steps=skipped, seconds=time.perf_counter() - tic,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                      stale=stale)
        history.append(record)
        print(record, flush=True)
        if improved:
            save_atomic(model.state_dict(), run / "best.next")
        digest = sha(run / ("best.next" if improved else "best.pt"))
        save_atomic(dict(config=config, model=model.state_dict(), optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                         random=random.getstate(), rng=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                         best=best, best_sha=digest, anchor=anchor, stale=stale, history=history), last)
        if improved:
            (run / "best.next").replace(run / "best.pt")
        with (run / "history.csv").open("w", newline="") as f:
            log = csv.DictWriter(f, fieldnames=list(record))
            log.writeheader()
            log.writerows(history)
    print("Stopped by", "patience" if stale >= args.patience else "epoch budget",
          "best validation NLL", best)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["baseline", "hierarchical"])
    p.add_argument("--data", type=Path, default=Path("data/clean_v2"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="Smoke tests only, examples per split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--delta", type=float, default=.002)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--lr", type=float, default=.0005)
    p.add_argument("--smoothing", type=float, default=.1)
    a = p.parse_args()
    if min(a.epochs, a.batch, a.patience, a.delta, a.warmup, a.lr) <= 0 or a.limit < 0:
        p.error("Training parameters must be positive and limit nonnegative")
    main(a)

