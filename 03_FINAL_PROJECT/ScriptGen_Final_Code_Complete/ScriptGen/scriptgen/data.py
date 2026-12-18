"""Text formatting, encoding and PyTorch data pipelines shared by training, evaluation and the demo app.

The exact same functions are used to build model inputs during training (notebooks)
and at inference time (Streamlit app), so the demo sees inputs in the training format.
"""
import re
import html

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

# ----------------------------------------------------------------------------- constants
SPECIAL_TOKENS = ['<pad>', '<unk>', '<bos>', '<eos>',
                  '<genres>', '<char>', '<ctx>', '<turn>', '<next>']

MAIN_GENRES = ['drama', 'thriller', 'comedy', 'action', 'romance', 'crime',
               'sci-fi', 'adventure', 'mystery', 'horror', 'fantasy']

CONTEXT_TURNS = 5      # previous turns given to the model
MAX_SRC_LEN = 192      # flat source (baseline)
MAX_TGT_LEN = 48       # target line incl. <bos>/<eos>
MAX_TURN_LEN = 48      # one turn (hierarchical model)
MAX_HDR_LEN = 64       # header (hierarchical model)

_SPECIAL_RE = re.compile(r' (<(?:pad|unk|bos|eos|genres|char|ctx|turn|next)>)')


def special_ids(tokenizer):
    """Dictionary {token: id} for all special tokens."""
    return {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}


def prep(text):
    """Remove the space in front of special tokens (avoids an empty 'Ġ' token before each one)."""
    return _SPECIAL_RE.sub(r'\1', text)


# ----------------------------------------------------------------------------- user text
def normalize_text(text):
    """Same normalisation as the training data: no tags, single spaces, lowercase, ASCII only."""
    text = html.unescape(str(text))
    text = re.sub(r'<[^>]+>', ' ', text)
    text = text.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    text = text.replace('—', ' -- ').replace('–', ' - ').replace('…', '...')
    text = text.encode('ascii', 'ignore').decode()
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()


def make_profile(gender='unknown', role='unknown', keywords=()):
    """Character profile in the training format: 'female, main, talks about: a, b, c'."""
    gender = normalize_text(gender) or 'unknown'
    role = normalize_text(role) or 'unknown'
    if isinstance(keywords, str):
        keywords = [k for k in re.split(r'[,;/]', keywords)]
    kws = [normalize_text(k) for k in keywords if normalize_text(k)][:3]
    profile = f"{gender}, {role}"
    if kws:
        profile += ", talks about: " + ", ".join(kws)
    return profile


# ----------------------------------------------------------------------------- formatting
def flat_source_text(genres, char1, profile1, char2, profile2, context, next_speaker):
    """Flat input of the baseline (identical to Section 4.4 of notebook 1).

    context: list of (speaker, text), oldest first.
    """
    parts = ['<genres>', ' '.join(genres),
             '<char>', f"{char1} : {profile1}",
             '<char>', f"{char2} : {profile2}",
             '<ctx>']
    for spk, txt in context:
        parts += ['<turn>', f"{spk} : {txt}"]
    parts += ['<next>', f"{next_speaker} :"]
    return prep(' '.join(parts))


def header_text(genres, char1, profile1, char2, profile2, next_speaker):
    """Header of the hierarchical model. The next speaker comes FIRST so it can never be
    removed when the header is truncated to MAX_HDR_LEN tokens."""
    return prep(f"<next> {next_speaker} : <genres> {' '.join(genres)} "
                f"<char> {char1} : {profile1} <char> {char2} : {profile2}")


def turn_text(speaker, text):
    return prep(f"<turn> {speaker} : {text}")


def target_text(text):
    return prep(f"<bos> {text} <eos>")


# ----------------------------------------------------------------------------- truncation
def trunc_src(ids, ctx_id, max_len=MAX_SRC_LEN):
    """Keep the header (up to <ctx>) and the most recent context tokens."""
    if len(ids) <= max_len:
        return ids
    if max_len < 2:
        raise ValueError("Need room for context marker and speaker")
    p = ids.index(ctx_id) + 1
    if p >= max_len:
        # Reserve space for recent turns and the final next-speaker query.
        p = min(MAX_HDR_LEN, max_len // 2)
        ids = ids[:p-1] + ids[ids.index(ctx_id):]
    header, rest = ids[:p], ids[p:]
    return header + rest[-(max_len - len(header)):]


def trunc_tgt(ids, eos_id, max_len=MAX_TGT_LEN):
    if len(ids) <= max_len:
        return ids
    return ids[:max_len - 1] + [eos_id]


# ----------------------------------------------------------------------------- encoding
def encode_flat(tokenizer, genres, char1, profile1, char2, profile2, context, next_speaker):
    ids = tokenizer.encode(flat_source_text(genres, char1, profile1, char2, profile2,
                                            context[-CONTEXT_TURNS:], next_speaker)).ids
    return trunc_src(ids, tokenizer.token_to_id('<ctx>'))


def encode_hier(tokenizer, genres, char1, profile1, char2, profile2, context, next_speaker):
    hdr = tokenizer.encode(header_text(genres, char1, profile1, char2, profile2, next_speaker)).ids
    turns = [tokenizer.encode(turn_text(s, t)).ids[:MAX_TURN_LEN] for s, t in context[-CONTEXT_TURNS:]]
    return hdr[:MAX_HDR_LEN], turns


def encode_headers_batch(tokenizer, df):
    """Re-encode hierarchical headers for a DataFrame of samples (next speaker first)."""
    texts = [header_text(s.genres, s.char1_name, s.char1_profile, s.char2_name,
                         s.char2_profile, s.target_speaker) for s in df.itertuples()]
    return [e.ids[:MAX_HDR_LEN] for e in tokenizer.encode_batch(texts)]


# ----------------------------------------------------------------------------- datasets
class FlatDataset(Dataset):
    def __init__(self, df):
        self.src = df.src_ids.tolist()
        self.tgt = df.tgt_ids.tolist()

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


class HierDataset(Dataset):
    def __init__(self, df):
        self.hdr = df.hdr_ids.tolist()
        self.turn = df.turn_ids.tolist()
        self.tgt = df.tgt_ids.tolist()

    def __len__(self):
        return len(self.tgt)

    def __getitem__(self, i):
        return self.hdr[i], self.turn[i], self.tgt[i]


def pad_list(seqs, pad_id):
    return pad_sequence([torch.tensor(s, dtype=torch.long) for s in seqs],
                        batch_first=True, padding_value=pad_id)


def make_collate_flat(pad_id):
    def collate(batch):
        src = pad_list([s for s, _ in batch], pad_id)
        tgt = pad_list([t for _, t in batch], pad_id)
        return src, tgt[:, :-1], tgt[:, 1:]        # source, decoder input, labels
    return collate


def pad_turns(turn_lists, pad_id):
    """List (batch) of lists of turns -> turns [B, T, L] and turn_mask [B, T]."""
    B = len(turn_lists)
    T = max(1, max(len(ts) for ts in turn_lists))
    L = max(1, max((len(x) for ts in turn_lists for x in ts), default=1))
    turns = torch.full((B, T, L), pad_id, dtype=torch.long)
    turn_mask = torch.zeros(B, T, dtype=torch.bool)
    for i, ts in enumerate(turn_lists):
        for j, t in enumerate(ts):
            turns[i, j, :len(t)] = torch.tensor(t, dtype=torch.long)
            turn_mask[i, j] = True
    return turns, turn_mask


def make_collate_hier(pad_id):
    def collate(batch):
        hdr = pad_list([h for h, _, _ in batch], pad_id)
        turns, turn_mask = pad_turns([ts for _, ts, _ in batch], pad_id)
        tgt = pad_list([t for _, _, t in batch], pad_id)
        return hdr, turns, turn_mask, tgt[:, :-1], tgt[:, 1:]
    return collate
