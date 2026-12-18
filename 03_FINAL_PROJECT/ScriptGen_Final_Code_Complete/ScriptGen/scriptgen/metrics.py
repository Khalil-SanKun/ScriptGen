"""Corpus scores. Text-only computations need the Python standard library."""
import math
import re
from collections import Counter
from statistics import mean

_WORD_RE = re.compile(r"[a-z0-9']+|[^\sa-z0-9']")


def words(text):
    """Lowercase, retaining punctuation as separate tokens for legacy parity."""
    return _WORD_RE.findall(text.lower())


def perplexity(model, loader, pad_id, device, amp=False):
    """Unsmooth summed NLL across non-padding tokens, including EOS."""
    import torch
    total_nll, total_tok = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            *enc, dec_in, labels = [b.to(device) for b in batch]
            with torch.autocast("cuda", enabled=amp and str(device).startswith("cuda")):
                logits = model(*enc, dec_in)
            total_nll += torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), labels.flatten(), ignore_index=pad_id,
                reduction="sum").item()
            total_tok += labels.ne(pad_id).sum().item()
    if not total_tok or not math.isfinite(total_nll):
        raise ValueError("Empty or non-finite evaluation")
    loss = total_nll / total_tok
    return loss, math.exp(loss)


def grams(tokens, n):
    return Counter(zip(*(tokens[i:] for i in range(n))))


def distinct_n(texts, n):
    """No n-grams span response boundaries."""
    counts = Counter()
    for text in texts:
        counts.update(grams(words(text), n))
    return len(counts) / max(1, sum(counts.values()))


def bleu(refs, hyps, n=4):
    """Single-reference corpus BLEU. NLTK method 1, epsilon 0.1, uniform weights."""
    if n < 1:
        raise ValueError("Order must be positive")
    clipped, totals = [0] * n, [0] * n
    nr = nh = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = words(ref), words(hyp)
        nr += len(r)
        nh += len(h)
        for i in range(n):
            candidate = grams(h, i + 1)
            clipped[i] += sum((candidate & grams(r, i + 1)).values())
            totals[i] += max(1, len(h) - i)
    if not clipped[0]:
        return 0.0
    log_precision = mean(math.log((c or 0.1) / t) for c, t in zip(clipped, totals))
    return math.exp(min(0, 1 - nr / nh) + log_precision)


def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(refs, hyps):
    scores = []
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = words(ref), words(hyp)
        scores.append(2 * _lcs(r, h) / max(1, len(r) + len(h)))
    return mean(scores) if scores else 0.0


def text_metrics(refs, hyps):
    """BLEU/ROUGE in points, diversity and within-line repetition in fractions."""
    tokens = [words(h) for h in hyps]
    return {"BLEU-2": 100 * bleu(refs, hyps, 2),
            "BLEU-4": 100 * bleu(refs, hyps, 4),
            "ROUGE-L": 100 * rouge_l(refs, hyps),
            "Distinct-1": distinct_n(hyps, 1), "Distinct-2": distinct_n(hyps, 2),
            "Avg. length": mean(map(len, tokens)),
            "repeated_bigram_line_fraction": mean(
                len(grams(w, 2)) < max(0, len(w) - 1) for w in tokens)}


def history_metrics(rows, hyps):
    """Lexical proxies from preceding turns only. No fitted corpus or future lines."""
    def counts(text):
        return Counter(t for t in words(text) if t[0].isalnum())

    def cosine(a, b):
        norm = math.sqrt(sum(i*i for i in a.values()) * sum(i*i for i in b.values()))
        return sum(a[w] * b[w] for w in a) / norm if norm else 0.0

    speaker, context = [], []
    for row, hyp in zip(rows, hyps, strict=True):
        own, other = Counter(), Counter()
        for name, text in row["context"]:
            (own if name == row["target_speaker"] else other).update(counts(text))
        response = counts(hyp)
        context.append(cosine(response, own + other))
        if own and other and row["char1_name"] != row["char2_name"]:
            d = cosine(response, own) - cosine(response, other)
            speaker.append(1 if d > 1e-12 else 0 if d < -1e-12 else 0.5)
    return {"speaker_history_win": mean(speaker) if speaker else None,
            "speaker_eligible": len(speaker), "context_cosine": mean(context)}

