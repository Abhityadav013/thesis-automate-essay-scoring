"""M1: the 20 approved handcrafted features (spec v1.0 + A2) extracted with the pinned spaCy pipeline.

``compute_features(doc, text)`` is a pure function of a parsed Doc and the ORIGINAL text, so known-answer tests can
use hand-built Docs (controlled POS/lemma/sentence annotation) while the integration test uses the real pinned model.
Features are proxies, not validated rubric measures. No spelling correction, grammar service or feature selection.

CLI (bounded; full development extraction is gated on MOD-001 acceptance / RUN-001):
  python -m dec2026.m1_features smoke
  python -m dec2026.m1_features extract --split train --max-essays 50 --out DIR/stem
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .bundle01_common import (ROOT, BundleError, check_unique_ids, load_persuade_development, sha256_file,
                              spec_hashes, write_matrix_cache)

CONFIG_PATH = ROOT / 'configs/dec2026/m1_features.json'
NOUN, VERB = {'NOUN', 'PROPN'}, {'VERB', 'AUX'}
CONTENT_POS = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV'}
APOSTROPHES = ("'", '’')
SENTENCE_END = ('.', '?', '!')
PARAGRAPH_SPLIT = re.compile(r'\n[^\S\n]*\n')
UNCAPPED_LIMIT = 200          # essays per bounded extraction without an authorised run id


def load_config(path=CONFIG_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    names = [f['name'] for f in sorted(cfg['features'], key=lambda f: f['order'])]
    if len(names) != 20 or len(set(names)) != 20 or [f['order'] for f in cfg['features']] != list(range(1, 21)):
        raise BundleError('M1 config must define exactly 20 ordered, uniquely named features')
    return cfg


FEATURE_NAMES = [f['name'] for f in load_config()['features']]


def load_pipeline(cfg=None):
    """Load the pinned spaCy model; fail if versions or required trained components differ."""
    cfg = cfg or load_config()
    import spacy
    p = cfg['pipeline']
    if spacy.__version__ != p['library_version']:
        raise BundleError(f'spaCy {spacy.__version__} != pinned {p["library_version"]}')
    nlp = spacy.load(p['model'])
    if nlp.meta.get('version') != p['model_version'] or nlp.meta.get('name') != p['model'].split('_', 1)[1]:
        raise BundleError(f'model {nlp.meta.get("name")} {nlp.meta.get("version")} != pinned {p["model"]} {p["model_version"]}')
    missing = [c for c in p['required_components'] if c not in nlp.pipe_names]
    if missing:
        raise BundleError(f'missing required pipeline components {missing}; blank substitutes are not allowed')
    return nlp


def count_paragraphs(text: str) -> int:
    norm = text.replace('\r\n', '\n').replace('\r', '\n')
    return sum(1 for block in PARAGRAPH_SPLIT.split(norm) if block.strip())


def mattr(forms: list[str], window: int = 50) -> float:
    n = len(forms)
    if n == 0:
        return 0.0
    if n < window:
        return len(set(forms)) / n
    counts = Counter(forms[:window])
    total = len(counts)
    for i in range(window, n):
        out, inn = forms[i - window], forms[i]
        counts[out] -= 1
        if counts[out] == 0:
            del counts[out]
        counts[inn] += 1
        total += len(counts)
    return total / (window * (n - window + 1))


def compute_features(doc, text: str, log: Counter | None = None) -> np.ndarray:
    """20 features in A2 order from a parsed Doc of ``text``. ``log`` collects the empty-lemma fallback count."""
    if not isinstance(text, str):
        raise TypeError('essay text must be a str')
    if doc.text != text:
        raise BundleError('Doc text differs from the original essay text')
    if len(doc) and not (doc.has_annotation('POS') and doc.has_annotation('SENT_START')):
        raise BundleError('Doc lacks POS or sentence annotation (required trained components missing)')
    words = [t for t in doc if t.is_alpha]
    N = len(words)
    forms = [t.lower_ for t in words]
    sents = [[t for t in s if t.is_alpha] for s in doc.sents]
    sents = [s for s in sents if s]
    S = len(sents)
    lens = np.array([len(s) for s in sents], dtype=float)
    freq = Counter(forms)
    pos = Counter(t.pos_ for t in words)
    div = (lambda a: a / N) if N else (lambda a: 0.0)

    lemma_sets = []
    for s in sents:
        lemmas = set()
        for t in s:
            if t.pos_ in CONTENT_POS:
                lem = t.lemma_.lower()
                if not lem:
                    lem = t.lower_
                    if log is not None:
                        log['empty_lemma_fallback'] += 1
                lemmas.add(lem)
        lemma_sets.append(lemmas)
    pairs = [len(a & b) / len(a | b) if (a | b) else 0.0 for a, b in zip(lemma_sets, lemma_sets[1:])]

    x = np.array([
        math.log1p(N),
        math.log1p(len(text)),
        math.log1p(S),
        math.log1p(count_paragraphs(text)),
        float(np.mean([len(t.text) for t in words])) if N else 0.0,
        float(lens.mean()) if S else 0.0,
        float(lens.std(ddof=0)) if S > 1 else 0.0,
        div(len(freq)),
        mattr(forms),
        div(sum(1 for c in freq.values() if c == 1)),
        div(pos['NOUN'] + pos['PROPN']),
        div(pos['VERB'] + pos['AUX']),
        div(pos['ADJ']),
        div(pos['ADV']),
        div(pos['PRON']),
        div(pos['SCONJ']),
        div(text.count(',')),
        div(sum(text.count(a) for a in APOSTROPHES)),
        div(sum(text.count(c) for c in SENTENCE_END)),
        float(np.mean(pairs)) if pairs else 0.0,
    ], dtype=np.float64)
    if x.shape != (20,) or not np.isfinite(x).all():
        raise BundleError('non-finite or mis-shaped M1 feature vector')
    return x


def extract(texts, nlp=None, batch_size: int = 32):
    """Feature matrix [n, 20] for complete original texts, in input order, plus extraction log/timing."""
    for t in texts:
        if not isinstance(t, str):
            raise TypeError('every essay text must be a str (missing values are not converted)')
    nlp = nlp or load_pipeline()
    too_long = [i for i, t in enumerate(texts) if len(t) >= nlp.max_length]
    if too_long:
        raise BundleError(f'{len(too_long)} text(s) exceed spaCy max_length; refusing to truncate')
    log = Counter()
    t0 = time.perf_counter()
    rows = [compute_features(doc, text, log) for doc, text in zip(nlp.pipe(texts, batch_size=batch_size, n_process=1), texts)]
    X = np.vstack(rows) if rows else np.zeros((0, 20))
    return X, {'seconds': time.perf_counter() - t0, 'n': len(texts), 'empty_lemma_fallback': log['empty_lemma_fallback']}


def cache_identity(nlp) -> dict:
    """Everything that must match for a cached M1 matrix to be reused."""
    return {'model': 'M1', 'config_sha256': sha256_file(CONFIG_PATH),
            'code_sha256': {p: sha256_file(ROOT / p) for p in ('src/dec2026/m1_features.py', 'src/dec2026/bundle01_common.py')},
            'spacy_version': __import__('spacy').__version__, 'spacy_model': f'{nlp.meta["name"]}-{nlp.meta["version"]}',
            'columns': FEATURE_NAMES, 'dtype': 'float64'}


SMOKE_TEXTS = [
    'Students should take part in community projects. They learn to plan, and they don’t waste time!\n\n'
    'However, some people disagree because schedules are busy. Is it worth it? I think it is...',
    '', '   \n\n  ', 'Yes.', 'One two three four five six seven eight nine ten eleven twelve.',
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('smoke', help='real pinned-NLP extraction on built-in synthetic texts')
    e = sub.add_parser('extract', help='bounded extraction on approved PERSUADE development essays')
    e.add_argument('--split', choices=['train', 'validation'], required=True)
    e.add_argument('--max-essays', type=int, required=True)
    e.add_argument('--authorised-run-id', default=None, help='required above the pilot cap (RUN-001 only)')
    e.add_argument('--out', required=True, help='output stem (new .npz/.json pair; never overwritten)')
    a = ap.parse_args(argv)
    nlp = load_pipeline()
    if a.cmd == 'smoke':
        X, info = extract(SMOKE_TEXTS, nlp)
        print(json.dumps({'features': FEATURE_NAMES, 'rows': X.round(6).tolist(), 'info': info}, indent=1))
        return 0
    if a.max_essays > UNCAPPED_LIMIT and not a.authorised_run_id:
        raise SystemExit(f'--max-essays above {UNCAPPED_LIMIT} requires --authorised-run-id (gated full extraction)')
    if a.split == 'validation' and not a.authorised_run_id:
        raise SystemExit('validation extraction is part of the gated development run; pass --authorised-run-id')
    df = load_persuade_development(a.split).head(a.max_essays)
    ids, texts = check_unique_ids(df['essay_id_comp']), df['full_text'].tolist()
    X, info = extract(texts, nlp)
    ident = cache_identity(nlp)
    meta = write_matrix_cache(a.out, ids, texts, X, FEATURE_NAMES,
                              {**ident, 'split': a.split, 'authorised_run_id': a.authorised_run_id})
    print(json.dumps({'rows': len(ids), 'split': a.split, 'seconds': info['seconds'], 'empty_lemma_fallback':
                      info['empty_lemma_fallback'], 'npz_sha256': meta['npz_sha256'], 'spec': spec_hashes()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
