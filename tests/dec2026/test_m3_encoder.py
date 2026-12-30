"""MOD-002 tests. Hand-computed pooling and chunk coverage use the unchanged historical functions; a tiny random
DeBERTa checks freezing/eval determinism/caching; the real original checkpoint is loaded for compatibility."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pytest
import torch
from dec2026 import m3_encoder as m3
from dec2026.bundle01_common import BundleError, historical_import, read_matrix_cache

historical_import()
from encoder001_model import make_batch, pool_essays, pool_essays_via_chunk_means  # noqa: E402
from encoder001_tokenization import CLS, PAD, SEP, chunk_sizes  # noqa: E402


def test_hand_computed_weighted_pooling_excludes_specials_and_padding():
    big = 100.0
    h = torch.full((3, 4, 2), big, dtype=torch.float64)          # specials/padding carry a large poison value
    h[0, 1], h[0, 2] = torch.tensor([1., 2.]), torch.tensor([3., 4.])   # essay 0, chunk 0: [CLS] a b [SEP]
    h[1, 1] = torch.tensor([10., 20.])                                  # essay 0, chunk 1: [CLS] c [SEP] PAD
    h[2, 1], h[2, 2] = torch.tensor([-1., 5.]), torch.tensor([7., 1.])  # essay 1: [CLS] d e [SEP]
    mask = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]])
    idx = torch.tensor([0, 0, 1])
    v = pool_essays(h, mask, idx, 2)
    expected = torch.tensor([[14 / 3, 26 / 3], [3., 3.]], dtype=torch.float64)   # token mean, not mean of chunk means
    assert torch.allclose(v, expected, atol=1e-12)
    assert torch.allclose(pool_essays_via_chunk_means(h, mask, idx, 2), expected, atol=1e-12)
    assert not torch.allclose(v[0], torch.tensor([6., 11.], dtype=torch.float64))   # unweighted chunk mean differs


def test_make_batch_masks_and_full_multi_chunk_coverage():
    ids = [list(range(5, 5 + 1021)), list(range(10, 17))]
    b = make_batch(ids)
    assert chunk_sizes(1021) == [341, 340, 340] and b.input_ids.shape[0] == 4
    for c in range(b.input_ids.shape[0]):
        row, con, att = b.input_ids[c], b.content_mask[c].bool(), b.attention_mask[c].bool()
        n = int(att.sum())
        assert row[0] == CLS and row[n - 1] == SEP and (row[n:] == PAD).all()
        assert not con[0] and not con[n - 1] and not con[n:].any()
    for e, essay in enumerate(ids):
        sel = b.essay_index == e
        content = b.input_ids[sel][b.content_mask[sel].bool()].tolist()
        assert content == essay                                   # every token once, order preserved, nothing truncated


# ---------------------------------------------------------------- tiny model
class FakeTok:
    """Deterministic stand-in tokenizer for the tiny model (ids within its 200-entry vocabulary)."""
    def encode_content(self, text):
        return [4 + (ord(c) % 190) for c in text] or [4]


def tiny_encoder(dropout=0.1):
    from transformers import DebertaV2Config, DebertaV2Model
    torch.manual_seed(0)
    cfg = DebertaV2Config(vocab_size=200, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                          intermediate_size=64, max_position_embeddings=600, relative_attention=True, position_buckets=16,
                          pos_att_type=['p2c', 'c2p'], position_biased_input=False, type_vocab_size=0,
                          hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout)
    return DebertaV2Model(cfg)


TEXTS = ['short text', 'x' * 1200, 'another essay of moderate length ' * 5, 'q']


def test_freeze_eval_determinism_and_no_parameter_change():
    enc = m3.freeze_encoder(tiny_encoder())
    assert not enc.training and not any(p.requires_grad for p in enc.parameters())
    fp = m3.parameter_fingerprint(enc)
    a, stats = m3.embed(enc, FakeTok(), TEXTS, 'cpu', micro_batch=2)
    b, _ = m3.embed(enc, FakeTok(), TEXTS, 'cpu', micro_batch=2)
    assert np.array_equal(a, b) and a.shape == (4, 32) and a.dtype == np.float32
    assert m3.parameter_fingerprint(enc) == fp
    assert [s['chunks'] for s in stats] == [1, 3, 1, 1] and stats[1]['tokens'] == 1200
    enc.train()                                     # dropout active -> nondeterministic; proves eval mode matters
    c, _ = m3.embed(enc, FakeTok(), TEXTS[:1], 'cpu')
    d, _ = m3.embed(enc, FakeTok(), TEXTS[:1], 'cpu')
    assert not np.array_equal(c, d)


def test_batched_vs_individual_within_tolerance():
    enc = m3.freeze_encoder(tiny_encoder())
    batched, _ = m3.embed(enc, FakeTok(), TEXTS, 'cpu', micro_batch=4)
    single = np.vstack([m3.embed(enc, FakeTok(), [t], 'cpu')[0] for t in TEXTS])
    assert np.abs(batched - single).max() < 1e-5


def test_checkpoint_identity_rejects_other_directories(tmp_path):
    for bad in (ROOT / 'results/encoder001_runs/lr2e-5_seed1', tmp_path):
        with pytest.raises(BundleError):
            m3.verify_checkpoint(bad)
    ident = m3.verify_checkpoint()
    assert ident['revision'] == '8ccc9b6f36199bec6961081d44eb72fb3f7353f3' and all(ident['checks'].values())


def test_resumable_shards_cap_and_cache_mismatch(tmp_path):
    enc, tok = m3.freeze_encoder(tiny_encoder()), FakeTok()
    ids, texts = ['a', 'b', 'c', 'd', 'e'], TEXTS + ['five']
    r1 = m3.run_extraction(ids, texts, tmp_path / 'x', 'cpu', 'train', max_essays=2, max_seconds=60, shard_size=2,
                           enc=enc, tok=tok)
    assert not r1['complete'] and r1['new_essays'] == 2
    r2 = m3.run_extraction(ids, texts, tmp_path / 'x', 'cpu', 'train', max_essays=10, max_seconds=60, shard_size=2,
                           enc=enc, tok=tok)
    assert r2['complete'] and r2['shards'][0]['status'] == 'verified_existing' and r2['new_essays'] == 3
    full = m3.load_shards(tmp_path / 'x', ids, texts, 'cpu', 'train')
    direct, _ = m3.embed(enc, tok, texts, 'cpu', micro_batch=8)
    assert np.abs(full - direct).max() < 1e-5
    with pytest.raises(BundleError):                                     # different device identity
        m3.load_shards(tmp_path / 'x', ids, texts, 'mps', 'train')
    with pytest.raises(BundleError):                                     # changed essay text
        m3.load_shards(tmp_path / 'x', ids, texts[:-1] + ['FIVE'], 'cpu', 'train')
    with pytest.raises(BundleError):                                     # different plan in the same directory
        m3.run_extraction(ids[::-1], texts[::-1], tmp_path / 'x', 'cpu', 'train', 10, 60, 2, enc=enc, tok=tok)
    with pytest.raises(BundleError):
        m3.run_extraction(['a', 'a'], texts[:2], tmp_path / 'y', 'cpu', 'train', 10, 60, enc=enc, tok=tok)


def test_cli_refuses_unbounded_or_validation_without_authorisation():
    with pytest.raises(SystemExit):
        m3.main(['extract', '--split', 'validation', '--device', 'cpu', '--max-essays', '5', '--max-seconds', '5', '--out', 'x'])
    with pytest.raises(SystemExit):
        m3.main(['extract', '--split', 'train', '--device', 'cpu', '--max-essays', '5000', '--max-seconds', '5', '--out', 'x'])
    with pytest.raises(SystemExit):
        m3.main(['extract', '--split', 'train', '--device', 'cpu', '--max-essays', '5', '--out', 'x'])   # no time cap


# ---------------------------------------------------------------- real original checkpoint (not a mock)
@pytest.fixture(scope='module')
def real():
    enc, info = m3.load_frozen_encoder('cpu')
    return enc, info, m3.tokenizer()


def test_real_checkpoint_weights_are_the_original_pretrained_tensors(real):
    enc, info, _ = real
    assert info['missing_keys'] == [] and info['mismatched_keys'] == []
    assert all(k.startswith(('lm_predictions.', 'mask_predictions.')) for k in info['unexpected_keys'])
    sd = torch.load(m3.MODEL_DIR / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    loaded = enc.state_dict()
    for k, v in loaded.items():                      # every encoder tensor equals the pinned checkpoint tensor
        assert torch.equal(v, sd['deberta.' + k].to(v.dtype)), k
    unused = sorted(k[len('deberta.'):] for k in sd if k.startswith('deberta.') and k[len('deberta.'):] not in loaded)
    assert unused == ['embeddings.position_embeddings.weight']    # v3 uses relative positions (position_biased_input=False)
    assert enc.config.position_biased_input is False
    assert not enc.training and not any(p.requires_grad for p in enc.parameters())


def test_real_checkpoint_multi_chunk_embedding(real):
    enc, _, tok = real
    long_text = ' '.join(f'Sentence number {i} explains why students benefit from clear feedback.' for i in range(120))
    texts = ['A short essay about phones in class.', long_text]
    fp = m3.parameter_fingerprint(enc)
    a, stats = m3.embed(enc, tok, texts, 'cpu')
    b, _ = m3.embed(enc, tok, texts, 'cpu')
    assert a.shape == (2, 768) and np.isfinite(a).all() and np.array_equal(a, b)
    assert stats[1]['chunks'] >= 3 and stats[1]['tokens'] == len(tok.encode_content(long_text))
    single = m3.embed(enc, tok, texts[1:], 'cpu')[0]
    assert np.abs(a[1:] - single).max() < 1e-4
    assert m3.parameter_fingerprint(enc) == fp
