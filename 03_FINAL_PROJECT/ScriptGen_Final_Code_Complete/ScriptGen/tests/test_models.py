"""Unit tests for ScriptGen (run with:  pytest -q tests/).

They use a tiny tokenizer trained on a few sentences, so they run in seconds on a CPU
and do not need the dataset or the trained checkpoints.
"""
import os
import sys

import math
from functools import lru_cache
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scriptgen.data import (SPECIAL_TOKENS, prep, header_text, flat_source_text, make_profile,
                            normalize_text, encode_flat, encode_hier, pad_turns, pad_list,
                            make_collate_flat, make_collate_hier, trunc_src, trunc_tgt)
from scriptgen.model import BaselineTransformer, HierarchicalTransformer, count_parameters
from scriptgen.generate import generate_batch, generate_scene, build_inputs
from scriptgen.metrics import distinct_n, rouge_l, bleu, words


@lru_cache()
def tokenizer_fixture():
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    t = Tokenizer(models.BPE(unk_token='<unk>'))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=SPECIAL_TOKENS, min_frequency=1,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    corpus = ["where were you last night?", "working, like always.", "you don't work nights.",
              "i'm not a thief.", "then who are you?", "the ship is broken, captain."] * 20
    t.train_from_iterator(corpus, trainer=trainer)
    return t


PROFILE = make_profile('female', 'main', 'ship, engine, captain')
ARGS = dict(genres=['sci-fi'], char1='ripley', profile1=PROFILE,
            char2='bishop', profile2=make_profile('male', 'side', []))


# --------------------------------------------------------------------------- formatting
def test_special_token_ids():
    tok = tokenizer_fixture()
    assert [tok.token_to_id(t) for t in SPECIAL_TOKENS] == list(range(9))


def test_prep_removes_space_before_special_tokens():
    assert prep("hello <eos>") == "hello<eos>"
    assert prep("<bos> hi") == "<bos> hi"


def test_profile_format():
    assert make_profile('Female', 'Main', 'Ship, Engine') == "female, main, talks about: ship, engine"
    assert make_profile('male', 'side', []) == "male, side"


def test_normalize_text():
    assert normalize_text("  Hello—  WORLD  ") == "hello -- world"


def test_header_starts_with_next_speaker():
    h = header_text(['comedy'], 'a', 'male, main', 'b', 'female, side', 'b')
    assert h.startswith('<next> b :')


def test_flat_source_matches_training_format():
    s = flat_source_text(['comedy', 'romance'], 'bianca', 'p1', 'cameron', 'p2',
                         [('bianca', 'hi.')], 'cameron')
    assert s == "<genres> comedy romance<char> bianca : p1<char> cameron : p2<ctx><turn> bianca : hi.<next> cameron :"


def test_truncation_keeps_header_and_eos():
    ctx_id, eos_id = 6, 3
    ids = [4, 10, 11, ctx_id] + list(range(100, 400))
    out = trunc_src(ids, ctx_id, max_len=50)
    assert len(out) == 50 and out[:4] == [4, 10, 11, ctx_id] and out[-1] == 399
    t = trunc_tgt([2] + [9] * 100 + [3], eos_id, max_len=48)
    assert len(t) == 48 and t[-1] == eos_id


# --------------------------------------------------------------------------- models
def _hier_batch(tok, B=3):
    pad = tok.token_to_id('<pad>')
    hdrs, turns = [], []
    for n in [1, 3, 5][:B]:
        ctx = [('ripley', 'where were you last night?'), ('bishop', 'working, like always.')] * 3
        h, ts = encode_hier(tok, context=ctx[:n], next_speaker='ripley', **ARGS)
        hdrs.append(h); turns.append(ts)
    t, m = pad_turns(turns, pad)
    tgt = pad_list([tok.encode(prep("<bos> then who are you? <eos>")).ids] * B, pad)
    return pad_list(hdrs, pad), t, m, tgt


def test_baseline_shapes_and_backward():
    tok = tokenizer_fixture()
    model = BaselineTransformer(tok.get_vocab_size(), d_model=32, n_heads=2, n_enc=1, n_dec=1, d_ff=64)
    src = pad_list([encode_flat(tok, context=[('ripley', 'hi')], next_speaker='bishop', **ARGS)] * 2, 0)
    tgt = pad_list([[2, 50, 60, 3]] * 2, 0)
    logits = model(src, tgt[:, :-1])
    assert logits.shape == (2, 3, tok.get_vocab_size())
    logits.sum().backward()


def test_hierarchical_shapes_no_nan_and_backward():
    tok = tokenizer_fixture()
    model = HierarchicalTransformer(tok.get_vocab_size(), d_model=32, n_heads=2, n_tok=1, n_ctx=1,
                                    n_dec=1, d_ff=64)
    hdr, turns, mask, tgt = _hier_batch(tok)
    assert mask.sum(1).tolist() == [1, 3, 5]
    logits = model(hdr, turns, mask, tgt[:, :-1])
    assert logits.shape == (3, tgt.size(1) - 1, tok.get_vocab_size())
    assert torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                                             ignore_index=0)
    loss.backward()
    assert model.context_encoder.layers[0].self_attn.in_proj_weight.grad is not None


def test_hierarchical_ignores_padding_turns():
    tok = tokenizer_fixture()
    """Adding empty padding turns / padding tokens must not change the prediction."""
    torch.manual_seed(0)
    model = HierarchicalTransformer(tok.get_vocab_size(), d_model=32, n_heads=2, n_tok=1, n_ctx=1,
                                    n_dec=1, d_ff=64).eval()
    hdr, turns, mask, tgt = _hier_batch(tok)
    with torch.no_grad():
        full = model(hdr, turns, mask, tgt[:, :-1])
        single = model(hdr[:1], turns[:1, :1, :], mask[:1, :1], tgt[:1, :-1])   # sample 0 has 1 turn
    trimmed_hdr_len = int(hdr[0].ne(0).sum())
    with torch.no_grad():
        single2 = model(hdr[:1, :trimmed_hdr_len], turns[:1, :1, :int(turns[0, 0].ne(0).sum())],
                        mask[:1, :1], tgt[:1, :-1])
    assert torch.allclose(full[0], single[0], atol=1e-4)
    assert torch.allclose(full[0], single2[0], atol=1e-4)


def test_parameter_counts_are_comparable():
    tok = tokenizer_fixture()
    b = count_parameters(BaselineTransformer(10000))
    h = count_parameters(HierarchicalTransformer(10000))
    assert 0.8 < h / b < 1.3


# --------------------------------------------------------------------------- generation
def test_generate_batch_and_scene():
    tok = tokenizer_fixture()
    torch.manual_seed(0)
    for kind, cls in [('baseline', BaselineTransformer), ('hierarchical', HierarchicalTransformer)]:
        model = cls(tok.get_vocab_size(), d_model=32, n_heads=2, d_ff=64)
        inputs = build_inputs(kind, tok, context=[('ripley', 'hello')], next_speaker='bishop',
                              device='cpu', **ARGS)
        out = generate_batch(model, inputs, tok, max_len=10)
        assert len(out) == 1 and isinstance(out[0], str)
        out_g = generate_batch(model, inputs, tok, max_len=10, greedy=True, repetition_penalty=1.3)
        assert isinstance(out_g[0], str)
        scene = generate_scene(model, kind, tok, ['sci-fi'], 'Ripley', PROFILE, 'Bishop', 'male, side',
                               opening=[('Ripley', 'Where were you last night?')], n_turns=4, max_len=8)
        assert len(scene) == 5
        assert [s for s, _ in scene] == ['ripley', 'bishop', 'ripley', 'bishop', 'ripley']


def test_collate_functions():
    tok = tokenizer_fixture()
    cf = make_collate_flat(0)
    src, dec_in, labels = cf([([5, 6, 7], [2, 9, 3]), ([5, 6], [2, 9, 9, 3])])
    assert src.shape == (2, 3) and dec_in.shape == (2, 3) and labels[1].tolist() == [9, 9, 3]
    ch = make_collate_hier(0)
    hdr, turns, mask, dec_in, labels = ch([([8, 1], [[7, 1, 2]], [2, 9, 3]),
                                          ([8, 1, 1], [[7, 1], [7, 2, 2, 2]], [2, 3])])
    assert turns.shape == (2, 2, 4) and mask.tolist() == [[True, False], [True, True]]


# --------------------------------------------------------------------------- metrics
def test_metrics():
    assert words("I don't know.") == ['i', "don't", 'know', '.']
    assert distinct_n(["a b a b"], 1) == 0.5
    assert rouge_l(["the cat sat"], ["the cat sat"]) > 0.999999
    assert rouge_l(["the cat sat"], ["dog"]) == 0.0
    assert bleu(["the cat sat on the mat"], ["the cat sat on the mat"]) > 0.999999
