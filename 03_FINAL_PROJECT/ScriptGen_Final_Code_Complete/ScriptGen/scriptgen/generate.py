"""Decoding: batched greedy / top-k sampling, and multi-turn scene generation for the demo."""
import torch

from .data import (SPECIAL_TOKENS, MAX_TGT_LEN, CONTEXT_TURNS, encode_flat, encode_hier,
                   pad_list, pad_turns, normalize_text, target_text, trunc_tgt)


@torch.no_grad()
def generate_batch(model, enc_inputs, tokenizer, max_len=MAX_TGT_LEN, greedy=False,
                   temperature=0.8, top_k=40, repetition_penalty=1.0, generator=None,
                   min_len=0, return_scores=False, top_p=1.0):
    """Generate one line per sample.

    enc_inputs : tuple passed to model.encode, e.g. (src,) or (hdr, turns, turn_mask), already on device
    returns    : list of decoded strings
    """
    if not 0 < top_p <= 1 or top_k < 1 or repetition_penalty <= 0 or temperature <= 0:
        raise ValueError("Invalid sampling configuration")
    model.eval()
    bos, eos, pad = (tokenizer.token_to_id(t) for t in ('<bos>', '<eos>', '<pad>'))
    banned = [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS if t != '<eos>']

    memory, memory_pad = model.encode(*enc_inputs)
    B = memory.size(0)
    dev = memory.device
    ys = torch.full((B, 1), bos, dtype=torch.long, device=dev)
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    logp_sum = torch.zeros(B, device=dev)
    n_tok = torch.zeros(B, device=dev)

    for step in range(max_len - 1):
        raw = model.decode(ys, memory, memory_pad)[:, -1, :].float()
        logits = raw.clone()
        if step < min_len:                                      # no too-short lines
            logits[:, eos] = float('-inf')
        logits[:, banned] = float('-inf')                      # never generate structure tokens
        if repetition_penalty != 1.0:                           # CTRL-style penalty on already used tokens
            prev = torch.gather(logits, 1, ys)
            prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
            logits.scatter_(1, ys, prev)
            logits[:, banned] = float('-inf')
        if greedy:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            k = min(top_k, logits.size(-1))
            v, ix = torch.topk(logits / max(temperature, 1e-5), k)
            probs = torch.softmax(v, -1)
            if top_p < 1:
                probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0)
            nxt = ix.gather(-1, torch.multinomial(probs, 1, generator=generator))
        lp = torch.log_softmax(raw, -1).gather(1, nxt).squeeze(1)   # model's own confidence
        alive = ~finished
        logp_sum += lp * alive
        n_tok += alive.float()
        nxt[finished] = pad
        ys = torch.cat([ys, nxt], dim=1)
        finished |= nxt.squeeze(1).eq(eos)
        if finished.all():
            break

    texts = []
    for row in ys[:, 1:].tolist():
        ids = []
        for t in row:
            if t in (eos, pad):
                break
            ids.append(t)
        texts.append(tokenizer.decode(ids, skip_special_tokens=True).strip())
    if return_scores:
        return texts, (logp_sum / n_tok.clamp(min=1)).tolist()
    return texts


def _repeat_inputs(inputs, n):
    return tuple(x.repeat(n, *([1] * (x.dim() - 1))) for x in inputs)


GENERIC = {"i don't know.", "i don't know", "what do you mean?", "what?", "why?", "why not?",
           "what do you think?", "yes.", "no.", "i know.", "okay.", "what are you talking about?",
           "what do you want?", "i'm sorry.", "what's the matter?", "i don't understand."}


MALE_SELF = ('boy', 'man', 'guy', 'son', 'husband', 'father', 'brother', 'gentleman', 'king')
FEMALE_SELF = ('girl', 'woman', 'lady', 'daughter', 'wife', 'mother', 'sister', 'queen')


def _content(line):
    return {x.strip('.,?!\'"') for x in line.split()} - {'i', 'you', 'the', 'a', 'to', 'it', 'is', 'do',
                                                         "i'm", "don't", 'and', 'that', 'what', 'of'}


def _line_penalty(line, history, topic=(), gender='unknown', speaker='', other=''):
    """Penalty for lines that look bad in a scene: generic, copies, loops, too short.
    Bonus for longer lines and for words from the plot / character keywords."""
    w = line.split()
    pen = 0.0
    if line.strip() in GENERIC:
        pen += 1.5
    pen -= 0.04 * min(len(w), 15)                         # prefer fuller lines
    hits = set(x.strip('.,?!') for x in w) & set(topic)
    pen -= 0.25 * min(len(hits), 1)                      # on topic, but no keyword stuffing
    low = ' ' + line.lower().replace(',', ' ').replace('.', ' ') + ' '
    wrong = MALE_SELF if gender == 'female' else FEMALE_SELF if gender == 'male' else ()
    if any(f" i'm a {x} " in low or f" i am a {x} " in low or f" be a {x} " in low
           or f" good {x} " in low or f" a {x} like me " in low for x in wrong):
        pen += 3.0                                        # speaker's gender contradicted
    if speaker and f' {speaker.split()[0]} ' in low:     # characters don't say their own name
        pen += 1.0
    c = _content(line)
    for _, prev in history[-3:]:                          # no echo / loops on the last lines
        pc = _content(prev)
        if c and pc and len(c & pc) / len(c | pc) > 0.45:
            pen += 1.2
    recent = ' '.join(t for _, t in history[-4:])
    for x in hits:                                        # same keyword again and again
        if recent.count(x) >= 2:
            pen += 0.8
    if len(w) < 3:
        pen += 1.0
    if any(line == t for _, t in history):
        pen += 3.0
    if w and len(set(w)) / len(w) < 0.6:                  # repeated words inside the line
        pen += 1.0
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    if len(tri) != len(set(tri)):
        pen += 1.0
    return pen


@torch.no_grad()
def score_lines(model, inputs, tokenizer, texts):
    """Average log p(line | inputs) for each candidate line (teacher forcing)."""
    pad, eos = tokenizer.token_to_id('<pad>'), tokenizer.token_to_id('<eos>')
    ids = [trunc_tgt(tokenizer.encode(target_text(t)).ids, eos) for t in texts]
    y = pad_list(ids, pad).to(inputs[0].device)
    memory, memory_pad = model.encode(*_repeat_inputs(inputs, len(texts)))
    logits = model.decode(y[:, :-1], memory, memory_pad).float()
    lp = torch.log_softmax(logits, -1).gather(2, y[:, 1:].unsqueeze(-1)).squeeze(-1)
    mask = y[:, 1:].ne(pad).float()
    return ((lp * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist()


def best_of_n(model, inputs, tokenizer, history, n_candidates=8, topic=(), neutral_inputs=None,
              mmi_weight=0.5, gender='unknown', speaker='', other='', **decoding):
    """Sample n candidates and rerank them with MMI (Li et al., 2016):
    score = log p(line | this scene) - w * log p(line | neutral scene) - penalties.
    Generic lines ("i don't know") are likely in ANY scene, so the second term pushes them down."""
    if n_candidates <= 1:
        return generate_batch(model, inputs, tokenizer, **decoding)[0]
    texts, _ = generate_batch(model, _repeat_inputs(inputs, n_candidates), tokenizer,
                              return_scores=True, **decoding)
    texts = [t for t in dict.fromkeys(texts) if t] or ['...']
    s_ctx = score_lines(model, inputs, tokenizer, texts)
    s_neu = (score_lines(model, neutral_inputs, tokenizer, texts) if neutral_inputs is not None
             else [0.0] * len(texts))
    scored = [(t, a - mmi_weight * b - _line_penalty(t, history, topic, gender, speaker, other))
              for t, a, b in zip(texts, s_ctx, s_neu)]
    return max(scored, key=lambda x: x[1])[0]


def build_inputs(kind, tokenizer, genres, char1, profile1, char2, profile2, context, next_speaker, device):
    """Encode one example in the format of the chosen model (kind = 'baseline' | 'hierarchical')."""
    pad = tokenizer.token_to_id('<pad>')
    if kind == 'baseline':
        src = encode_flat(tokenizer, genres, char1, profile1, char2, profile2, context, next_speaker)
        return (pad_list([src], pad).to(device),)
    hdr, turns = encode_hier(tokenizer, genres, char1, profile1, char2, profile2, context, next_speaker)
    t, m = pad_turns([turns], pad)
    return pad_list([hdr], pad).to(device), t.to(device), m.to(device)


def generate_scene(model, kind, tokenizer, genres, char1, profile1, char2, profile2,
                   opening, n_turns=6, device='cpu', n_candidates=8, topic_text='', **decoding):
    """Generate a multi-turn scene.

    opening : list of (speaker, text) written by the user (at least one line)
    Speakers alternate; each new line is added to the history (last CONTEXT_TURNS turns are used).
    Returns the full list of (speaker, text) including the opening lines.
    """
    char1, char2 = normalize_text(char1), normalize_text(char2)
    genres = [normalize_text(g) for g in genres] or ['unknown']
    history = [(normalize_text(s), normalize_text(t)) for s, t in opening if normalize_text(t)]
    if not history:
        raise ValueError("The scene needs at least one opening line.")
    stop = {'the', 'a', 'an', 'and', 'or', 'of', 'to', 'in', 'on', 'is', 'are', 'about', 'his', 'her',
            'male', 'female', 'unknown', 'lead', 'side', 'talks', 'with', 'for', 'at', 'up'}
    topic = {x for x in normalize_text(' '.join([topic_text, profile1, profile2])).replace(',', ' ')
             .replace('.', ' ').split() if len(x) > 3 and x not in stop}
    for _ in range(n_turns):
        last = history[-1][0]
        nxt = char2 if last == char1 else char1
        inputs = build_inputs(kind, tokenizer, genres, char1, profile1, char2, profile2,
                              history[-CONTEXT_TURNS:], nxt, device)
        decoding.setdefault('min_len', 4)
        neutral = build_inputs(kind, tokenizer, ['unknown'], char1, 'unknown', char2, 'unknown',
                               [(last, '...')], nxt, device)
        prof = profile1 if nxt == char1 else profile2
        line = best_of_n(model, inputs, tokenizer, history, n_candidates, topic, neutral,
                         gender=prof.split(',')[0].strip().lower(), speaker=nxt,
                         other=last, **decoding) or '...'
        history.append((nxt, line))
    return history
