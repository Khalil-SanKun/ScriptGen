"""Model architectures, both trained from scratch.

BaselineTransformer      flat encoder-decoder: the whole context is one token sequence.
HierarchicalTransformer  proposed model:
    1. token-level encoder  : encodes the header and EACH dialogue turn separately
    2. turn-level encoder   : one vector per turn (masked mean pooling) + turn position,
                              then self-attention ACROSS turns -> dialogue-flow representation
    3. decoder              : generates the next line, cross-attending to a hierarchical memory
                              [header tokens | turn vectors | turn tokens enriched with their turn vector]

Both models expose the same interface used by training, evaluation and generation:
    memory, memory_pad = model.encode(*inputs)
    logits = model.decode(tgt, memory, memory_pad)
"""
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


def causal_mask(T, device):
    """True above the diagonal = position j > i is hidden from position i."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)


def _init_tied_embedding(emb, d_model, pad_id):
    # With weight tying the default N(0, 1) init gives huge initial logits (loss ~25 instead of ln V ~ 9.2)
    nn.init.normal_(emb.weight, mean=0.0, std=d_model ** -0.5)
    with torch.no_grad():
        emb.weight[pad_id].zero_()


# ============================================================================ baseline
class BaselineTransformer(nn.Module):
    """Standard Transformer encoder-decoder on the flat source sequence (notebook 1, Section 7)."""

    def __init__(self, vocab_size, pad_id=0, d_model=256, n_heads=4, n_enc=3, n_dec=3,
                 d_ff=1024, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, dropout=dropout)
        self.transformer = nn.Transformer(d_model=d_model, nhead=n_heads,
                                          num_encoder_layers=n_enc, num_decoder_layers=n_dec,
                                          dim_feedforward=d_ff, dropout=dropout, batch_first=True)
        self.out = nn.Linear(d_model, vocab_size)
        self.out.weight = self.emb.weight                     # weight tying
        _init_tied_embedding(self.emb, d_model, pad_id)

    def embed(self, ids):
        return self.pos(self.emb(ids) * math.sqrt(self.d_model))

    def encode(self, src):
        src_pad = src.eq(self.pad_id)
        return self.transformer.encoder(self.embed(src), src_key_padding_mask=src_pad), src_pad

    def decode(self, tgt, memory, memory_pad):
        h = self.transformer.decoder(self.embed(tgt), memory,
                                     tgt_mask=causal_mask(tgt.size(1), tgt.device),
                                     tgt_key_padding_mask=tgt.eq(self.pad_id),
                                     memory_key_padding_mask=memory_pad)
        return self.out(h)

    def forward(self, src, tgt):
        memory, memory_pad = self.encode(src)
        return self.decode(tgt, memory, memory_pad)


# ============================================================================ proposed model
class HierarchicalTransformer(nn.Module):
    """Hierarchical encoder-decoder Transformer for context-aware dialogue generation.

    Inputs
        hdr       [B, Lh]     header: <next> speaker : <genres> ... <char> ... <char> ...
        turns     [B, T, L]   previous turns, each '<turn> speaker : text' (padded)
        turn_mask [B, T]      True for real turns, False for padding turns
        tgt       [B, Lt]     decoder input (<bos> ...)
    """

    def __init__(self, vocab_size, pad_id=0, d_model=256, n_heads=4, n_tok=2, n_ctx=2, n_dec=3,
                 d_ff=1024, dropout=0.1, max_turns=8):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, dropout=dropout)

        def enc_layer():
            return nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)

        # 1) token-level encoder, shared by the header and every turn
        self.token_encoder = nn.TransformerEncoder(enc_layer(), n_tok, norm=nn.LayerNorm(d_model),
                                                   enable_nested_tensor=False)
        # 2) turn-level (dialogue context) encoder over the sequence of turn vectors
        self.turn_position = nn.Embedding(max_turns, d_model)
        self.context_encoder = nn.TransformerEncoder(enc_layer(), n_ctx, norm=nn.LayerNorm(d_model),
                                                     enable_nested_tensor=False)
        # segment embedding: 0 = header token, 1 = turn vector, 2 = turn token
        self.segment = nn.Embedding(3, d_model)
        # 3) autoregressive decoder
        dec_layer = nn.TransformerDecoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, n_dec, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, vocab_size)
        self.out.weight = self.emb.weight                     # weight tying
        _init_tied_embedding(self.emb, d_model, pad_id)

    def embed(self, ids):
        return self.pos(self.emb(ids) * math.sqrt(self.d_model))

    def encode(self, hdr, turns, turn_mask, return_parts=False):
        B, T, L = turns.shape
        dev = turns.device

        # --- header (scene conditioning: next speaker, genres, character profiles)
        hdr_pad = hdr.eq(self.pad_id)
        h_hdr = self.token_encoder(self.embed(hdr), src_key_padding_mask=hdr_pad)

        # --- level 1: encode each REAL turn on its own (padding turns are never encoded)
        real = turns[turn_mask]                               # [N, L], N = number of real turns
        real_pad = real.eq(self.pad_id)
        h_tok = self.token_encoder(self.embed(real), src_key_padding_mask=real_pad)   # [N, L, d]
        keep = (~real_pad).unsqueeze(-1).to(h_tok.dtype)
        turn_vec = (h_tok * keep).sum(1) / keep.sum(1).clamp(min=1.0)                # masked mean [N, d]

        # --- level 2: dialogue context across turns
        tv = h_tok.new_zeros(B, T, self.d_model)
        tv[turn_mask] = turn_vec
        tv = tv + self.turn_position(torch.arange(T, device=dev)).unsqueeze(0).to(tv.dtype)
        ctx = self.context_encoder(tv, src_key_padding_mask=~turn_mask)              # [B, T, d]

        # --- hierarchical memory for the decoder
        tok_mem = h_tok.new_zeros(B, T, L, self.d_model)
        tok_mem[turn_mask] = h_tok
        tok_mem = tok_mem + ctx.unsqueeze(2).to(tok_mem.dtype)   # each token knows its place in the dialogue
        tok_pad = torch.ones(B, T, L, dtype=torch.bool, device=dev)
        tok_pad[turn_mask] = real_pad

        seg = self.segment.weight
        memory = torch.cat([h_hdr + seg[0],
                            ctx + seg[1],
                            tok_mem.reshape(B, T * L, self.d_model) + seg[2]], dim=1)
        memory_pad = torch.cat([hdr_pad, ~turn_mask, tok_pad.reshape(B, T * L)], dim=1)
        if return_parts:
            return memory, memory_pad, {'turn_vectors': turn_vec, 'context': ctx}
        return memory, memory_pad

    def decode(self, tgt, memory, memory_pad):
        h = self.decoder(self.embed(tgt), memory,
                         tgt_mask=causal_mask(tgt.size(1), tgt.device),
                         tgt_key_padding_mask=tgt.eq(self.pad_id),
                         memory_key_padding_mask=memory_pad)
        return self.out(h)

    def forward(self, hdr, turns, turn_mask, tgt):
        memory, memory_pad = self.encode(hdr, turns, turn_mask)
        return self.decode(tgt, memory, memory_pad)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def load_model(kind, checkpoint_path, vocab_size, pad_id=0, device='cpu'):
    """kind: 'baseline' or 'hierarchical'."""
    if kind not in ("baseline", "hierarchical"):
        raise ValueError(kind)
    cls = BaselineTransformer if kind == 'baseline' else HierarchicalTransformer
    model = cls(vocab_size, pad_id=pad_id)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()
