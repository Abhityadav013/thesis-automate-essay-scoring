"""MOD-001 tests. Known answers use hand-built spaCy Docs (controlled POS/lemma/sentences), so expectations are
independent of the statistical model; the integration tests use the real pinned en_core_web_sm."""
import json
import math
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
import pytest
from spacy.tokens import Doc
import spacy
from dec2026 import m1_features as m1
from dec2026.bundle01_common import BundleError, fit_linear

A2_ORDER = ['log1p_word_count', 'log1p_character_count', 'log1p_sentence_count', 'log1p_paragraph_count',
            'mean_word_length', 'mean_sentence_word_count', 'sd_sentence_word_count', 'type_token_ratio', 'mattr_50',
            'hapax_token_proportion', 'noun_proportion', 'verb_proportion', 'adjective_proportion', 'adverb_proportion',
            'pronoun_proportion', 'subordinating_conjunction_proportion', 'comma_rate', 'apostrophe_rate',
            'sentence_ending_punctuation_rate', 'mean_adjacent_sentence_content_lemma_jaccard']


VOCAB = spacy.blank('en').vocab      # English lexical attributes (is_alpha); no statistical annotation


def Vocab():
    return VOCAB


def doc(words, spaces, pos, lemmas, starts):
    return Doc(VOCAB, words=words, spaces=spaces, pos=pos, lemmas=lemmas, sent_starts=starts)


def F(x):
    return dict(zip(A2_ORDER, x))


def test_schema_is_a2_order_and_config_is_complete():
    assert m1.FEATURE_NAMES == A2_ORDER
    cfg = m1.load_config()
    assert cfg['pipeline']['library_version'] == '3.8.18' and cfg['pipeline']['model_version'] == '3.8.0'
    assert cfg['ridge']['alpha_grid'] == [0.1, 1, 10, 100]


def test_known_answers_simple_two_sentences():
    text = 'The cat sat. The cat ran, quickly!'
    d = doc('The cat sat . The cat ran , quickly !'.split(), [1, 1, 0, 1, 1, 1, 0, 1, 0, 0],
            ['DET', 'NOUN', 'VERB', 'PUNCT', 'DET', 'NOUN', 'VERB', 'PUNCT', 'ADV', 'PUNCT'],
            ['the', 'cat', 'sit', '.', 'the', 'cat', 'run', ',', 'quickly', '!'], [1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    f = F(m1.compute_features(d, text))
    exp = {'log1p_word_count': math.log1p(7), 'log1p_character_count': math.log1p(34),
           'log1p_sentence_count': math.log1p(2), 'log1p_paragraph_count': math.log1p(1),
           'mean_word_length': 25 / 7, 'mean_sentence_word_count': 3.5, 'sd_sentence_word_count': 0.5,
           'type_token_ratio': 5 / 7, 'mattr_50': 5 / 7, 'hapax_token_proportion': 3 / 7, 'noun_proportion': 2 / 7,
           'verb_proportion': 2 / 7, 'adjective_proportion': 0, 'adverb_proportion': 1 / 7, 'pronoun_proportion': 0,
           'subordinating_conjunction_proportion': 0, 'comma_rate': 1 / 7, 'apostrophe_rate': 0,
           'sentence_ending_punctuation_rate': 2 / 7, 'mean_adjacent_sentence_content_lemma_jaccard': 0.25}
    for k, v in exp.items():
        assert math.isclose(f[k], v, abs_tol=1e-12), k


def test_known_answers_apostrophes_paragraphs_ellipsis_and_lemma_fallback():
    text = "I can’t go because Bob's ill...\r\n  \r\nWhy?"
    assert len(text) == 41
    words = ['I', 'ca', 'n’t', 'go', 'because', 'Bob', "'s", 'ill', '...', '\r\n  \r\n', 'Why', '?']
    spaces = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    pos = ['PRON', 'AUX', 'PART', 'VERB', 'SCONJ', 'PROPN', 'AUX', 'ADJ', 'PUNCT', 'SPACE', 'ADV', 'PUNCT']
    lemmas = ['I', 'can', 'not', 'go', 'because', '', 'be', 'ill', '...', '', 'why', '?']
    d = doc(words, spaces, pos, lemmas, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0])
    log = Counter()
    f = F(m1.compute_features(d, text, log))
    assert log['empty_lemma_fallback'] == 1                     # 'Bob' -> 'bob'
    exp = {'log1p_word_count': math.log1p(7), 'log1p_character_count': math.log1p(41),
           'log1p_sentence_count': math.log1p(2), 'log1p_paragraph_count': math.log1p(2),
           'mean_word_length': 3.0, 'mean_sentence_word_count': 3.5, 'sd_sentence_word_count': 2.5,
           'type_token_ratio': 1.0, 'hapax_token_proportion': 1.0, 'noun_proportion': 1 / 7, 'verb_proportion': 2 / 7,
           'adjective_proportion': 1 / 7, 'adverb_proportion': 1 / 7, 'pronoun_proportion': 1 / 7,
           'subordinating_conjunction_proportion': 1 / 7, 'comma_rate': 0, 'apostrophe_rate': 2 / 7,
           'sentence_ending_punctuation_rate': 4 / 7, 'mean_adjacent_sentence_content_lemma_jaccard': 0.0}
    for k, v in exp.items():
        assert math.isclose(f[k], v, abs_tol=1e-12), k


def test_jaccard_empty_union_and_three_sentences():
    text = 'Dogs run. It is. Dogs run fast.'
    d = doc(['Dogs', 'run', '.', 'It', 'is', '.', 'Dogs', 'run', 'fast', '.'], [1, 0, 1, 1, 0, 1, 1, 1, 0, 0],
            ['NOUN', 'VERB', 'PUNCT', 'PRON', 'AUX', 'PUNCT', 'NOUN', 'VERB', 'ADV', 'PUNCT'],
            ['dog', 'run', '.', 'it', 'be', '.', 'dog', 'run', 'fast', '.'], [1, 0, 0, 1, 0, 0, 1, 0, 0, 0])
    # pairs: {dog,run}|{} -> 0 ; {}|{dog,run,fast} -> 0 ; mean 0. Lemma case is lowered.
    assert F(m1.compute_features(d, text))['mean_adjacent_sentence_content_lemma_jaccard'] == 0.0
    d2 = doc(['Dogs', 'run', '.', 'DOGS', 'Run', 'fast', '.'], [1, 0, 1, 1, 1, 0, 0],
             ['NOUN', 'VERB', 'PUNCT', 'NOUN', 'VERB', 'ADV', 'PUNCT'], ['Dog', 'run', '.', 'DOG', 'Run', 'fast', '.'],
             [1, 0, 0, 1, 0, 0, 0])
    assert math.isclose(F(m1.compute_features(d2, 'Dogs run. DOGS Run fast.'))
                        ['mean_adjacent_sentence_content_lemma_jaccard'], 2 / 3)


@pytest.mark.parametrize('forms,expected', [
    ([], 0.0), (['a'], 1.0), (['a', 'a', 'b'], 2 / 3),
    (['a', 'b'] * 30, 2 / 50), ([str(i) for i in range(50)] + ['1'], 99 / 100)])
def test_mattr_known_answers(forms, expected):
    assert math.isclose(m1.mattr(forms), expected)


def test_mattr_matches_brute_force():
    rng = np.random.default_rng(1)
    forms = [str(x) for x in rng.integers(0, 30, 173)]
    brute = np.mean([len(set(forms[i:i + 50])) / 50 for i in range(len(forms) - 49)])
    assert math.isclose(m1.mattr(forms), brute, rel_tol=1e-12)


@pytest.mark.parametrize('text,n', [('', 0), ('   \n\n \t', 0), ('a', 1), ('a\nb', 1), ('a\n\nb', 2), ('a\n \t\nb', 2),
                                    ('a\r\n\r\nb', 2), ('a\r\rb', 2), ('a\n\n\n\nb\n\n', 2), ('\n\na\n\n', 1)])
def test_paragraph_counting(text, n):
    assert m1.count_paragraphs(text) == n


def test_empty_and_unparsed_docs():
    f = m1.compute_features(Doc(Vocab(), words=[]), '')
    assert np.array_equal(f, np.zeros(20))
    with pytest.raises(BundleError):           # missing POS/sentence annotation must fail, not silently use blanks
        m1.compute_features(Doc(Vocab(), words=['Hi', '.'], spaces=[0, 0]), 'Hi.')
    with pytest.raises(TypeError):
        m1.compute_features(Doc(Vocab(), words=[]), None)
    with pytest.raises(BundleError):
        m1.compute_features(Doc(Vocab(), words=['x'], spaces=[0]), 'y')
    with pytest.raises(TypeError):
        m1.extract(['ok', float('nan')], nlp=None)


# ---------------------------------------------------------------- real pinned NLP integration
@pytest.fixture(scope='module')
def nlp():
    # Public release: the pinned spaCy model is installed separately (README); skip, rather than fail, without it.
    import importlib.util
    if importlib.util.find_spec('en_core_web_sm') is None:
        pytest.skip('spaCy model en_core_web_sm 3.8.0 is not installed')
    return m1.load_pipeline()


def test_pipeline_versions_and_components(nlp):
    assert nlp.meta['version'] == '3.8.0' and nlp.meta['name'] == 'core_web_sm'
    assert {'tagger', 'parser', 'lemmatizer', 'attribute_ruler'} <= set(nlp.pipe_names)
    bad = m1.load_config()
    bad['pipeline']['model_version'] = '3.7.1'
    with pytest.raises(BundleError):
        m1.load_pipeline(bad)


def test_real_pipeline_extraction_finite_deterministic_and_string_counts(nlp):
    X, info = m1.extract(m1.SMOKE_TEXTS, nlp)
    assert X.shape == (5, 20) and np.isfinite(X).all()
    X2, _ = m1.extract(m1.SMOKE_TEXTS, nlp)
    assert np.array_equal(X, X2)
    assert np.array_equal(X[1], np.zeros(20))                             # empty text
    assert X[2, 1] == math.log1p(len(m1.SMOKE_TEXTS[2])) and X[2, 0] == 0  # whitespace-only keeps its length
    t = m1.SMOKE_TEXTS[0]
    n = sum(1 for tok in nlp(t) if tok.is_alpha)
    f = F(X[0])
    assert math.isclose(f['comma_rate'], t.count(',') / n)
    assert math.isclose(f['apostrophe_rate'], (t.count("'") + t.count('’')) / n)
    assert math.isclose(f['sentence_ending_punctuation_rate'], (t.count('.') + t.count('?') + t.count('!')) / n)
    assert f['log1p_paragraph_count'] == math.log1p(2)
    assert X[3, 0] == math.log1p(1) and F(X[3])['sentence_ending_punctuation_rate'] == 1.0


def test_real_features_ridge_roundtrip(nlp, tmp_path):
    texts = [m1.SMOKE_TEXTS[0] * k for k in (1, 2, 3)] + ['Short one.', 'Another quite different sentence here, yes.']
    X, _ = m1.extract(texts, nlp)
    m = fit_linear(X, [2, 3, 4, 1, 2], 1.0, m1.FEATURE_NAMES, 'train', list('abcde'), meta={'synthetic_test': True})
    sha = m.save(tmp_path / 'm1.json')
    back = type(m).load(tmp_path / 'm1.json', sha)
    d = back.decompose(X)
    assert np.array_equal(back.predict(X), m.predict(X))
    np.testing.assert_allclose(d['raw_intercept'] + d['raw_contributions'].sum(1), m.predict(X), atol=1e-9)
    assert json.loads((tmp_path / 'm1.json').read_text())['feature_names'] == A2_ORDER
