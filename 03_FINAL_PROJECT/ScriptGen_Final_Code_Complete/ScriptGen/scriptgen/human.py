"""Prepare blinded response pairs and summarize independently completed CSV forms."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

AXES = ("coherence", "fluency", "naturalness", "character", "relevance")
VISIBLE = ("id", "genres", "context", "next speaker", "reply A", "reply B")
SCORES = tuple(f"{side} {axis}" for side in "AB" for axis in AXES)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sanitize(value):
    """Protect free text against spreadsheet formula evaluation."""
    return "'" + value if value.lstrip().startswith(("=", "@", "-", "+")) else value


def digest(row):
    return hashlib.sha256(json.dumps([row[k] for k in VISIBLE]).encode()).hexdigest()


def make_forms(examples, folder, seed=42):
    """Fixed blinded form for all raters, counterbalanced A/B assignment."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    count = min(len(examples), 30)
    if not count:
        raise ValueError("No prompts")
    choices = [i % 2 for i in range(count)]
    rng.shuffle(choices)
    rows, key = [], []
    for i, index in enumerate(rng.sample(range(len(examples)), count)):
        ex = examples[index]
        a, b = ("hierarchical", "baseline") if choices[i] else ("baseline", "hierarchical")
        row = dict(zip(VISIBLE, map(sanitize, [
            f"P{i+1:02}", ", ".join(ex["genres"]),
            " | ".join(f"{s}: {line}" for s, line in ex["context"]), ex["target_speaker"],
            ex[f"{a}_top_k"], ex[f"{b}_top_k"]]), strict=True))
        rows.append(dict(row, **dict.fromkeys(SCORES, ""), preference=""))
        key.append(dict(id=row["id"], A=a, B=b, item=index, checksum=digest(row)))
    write(folder / "blind.csv", rows)
    write(folder / "private_key.csv", key)


def legacy(folder, output):
    """Reblind the existing pilot, retaining only the two exported hypotheses."""
    keys = {row["id"]: row for row in load(folder / "human_eval_key.csv")}
    examples = []
    for row in load(folder / "human_eval_sheet.csv"):
        replies = {keys[row["id"]][s] + "_top_k": row["reply " + s] for s in "AB"}
        examples.append(dict(genres=[row["genres"]], target_speaker=row["next speaker"],
                             context=[line.split(": ", 1) for line in row["context"].split(" | ")],
                             **replies))
    make_forms(examples, output)


def agreement(votes):
    """Fleiss' kappa for complete, nominal preference labels (including ties)."""
    n = len(votes[0])
    if n < 2:
        return None
    observed = mean(sum(k*(k-1) for k in Counter(v).values()) / (n*(n-1)) for v in votes)
    counts = Counter(x for v in votes for x in v)
    expected = sum((k / (n*len(votes)))**2 for k in counts.values())
    return dict(pair_agreement=observed,
                fleiss_kappa=(observed-expected)/(1-expected) if expected < 1 else None)


def analyze(key_path, paths):
    keys = {r["id"]: r for r in load(key_path)}
    if not keys or not paths or len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Require a key and distinct completed forms")
    ratings, preferences = defaultdict(list), defaultdict(list)
    for path in paths:
        rows = load(path)
        if len(rows) != len(keys) or {r["id"] for r in rows} != set(keys):
            raise ValueError(f"Missing or duplicated items in {path}")
        for row in rows:
            key = keys[row["id"]]
            if key["checksum"] != digest(row):
                raise ValueError("Prompt or responses modified, or wrong key")
            for column in SCORES:
                side, axis = column.split()
                raw = row[column].strip().upper()
                if raw == "NA" and axis == "character":
                    continue
                if raw not in ("1", "2", "3", "4", "5"):
                    raise ValueError(f"Expected a 1-5 rating in {path}, {row['id']}, {column}")
                ratings[key[side], axis].append(int(raw))
            label = row["preference"].strip().upper()
            if label not in ("A", "B", "TIE"):
                raise ValueError("Preference must be A, B or Tie")
            preferences[row["id"]].append("tie" if label == "TIE" else key[label])
    scores = {}
    for name in ("baseline", "hierarchical"):
        scores[name] = {}
        for axis in AXES:
            values = ratings[name, axis]
            scores[name][axis] = dict(n=len(values), mean=mean(values) if values else None,
                                      histogram=dict(Counter(values)))
    votes = list(preferences.values())
    return dict(raters=len(paths), pairs=len(keys), ratings=scores,
                preferences=dict(Counter(x for v in votes for x in v)), agreement=agreement(votes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path)
    parser.add_argument("forms", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.key, args.forms), indent=2))

