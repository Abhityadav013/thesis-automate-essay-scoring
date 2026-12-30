"""M3: frozen ORIGINAL microsoft/deberta-v3-base essay embeddings (spec v1.0 Models) for a training-only scaler + Ridge.

Reuses the unchanged historical code: DirectTokenizer / even <=510-content-token chunking
(src/encoder001_tokenization.py) and make_batch / pool_essays (src/encoder001_model.py). The encoder is loaded only from
the hash-verified pinned pretrained checkpoint, put in eval mode with every parameter frozen, and run under
torch.inference_mode(). No fine-tuned checkpoint, truncation or target-label update is possible through this module.
Differences from M4 (fine-tuning, dropout, regularisation, head fitting) are design facts, not causal attributions.

CLI (bounded; full extraction is gated on MOD-002 acceptance / RUN-001):
  python -m dec2026.m3_encoder extract --split train --device mps --max-essays 24 --max-seconds 600 --out DIR
  python -m dec2026.m3_encoder forecast --pilot-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .bundle01_common import (ROOT, BundleError, check_unique_ids, historical_import, load_persuade_development,
                              read_matrix_cache, sha256_file, sha256_json, sha256_text, spec_hashes, write_matrix_cache)

MODEL_DIR = ROOT / 'data/models/microsoft__deberta-v3-base'
SPM_PATH = ROOT / 'data/tokenizers/microsoft__deberta-v3-base/spm.model'
WEIGHTS_PROVENANCE = ROOT / 'data/models/weights_provenance.json'
TOKENIZER_PROVENANCE = ROOT / 'data/tokenizers/downloaded_files.json'
CONFIG_PATH = ROOT / 'configs/dec2026/m3_encoder.json'
HIST_CODE = ('src/encoder001_tokenization.py', 'src/encoder001_model.py')
DIM_NAMES = [f'dim_{i:03d}' for i in range(768)]
UNCAPPED_LIMIT = 200


def load_config(path=CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_checkpoint(model_dir=MODEL_DIR) -> dict:
    """Accept only the pinned ORIGINAL pretrained checkpoint; any other directory (e.g. results/ fine-tuned runs) fails."""
    model_dir = Path(model_dir).resolve()
    if model_dir != MODEL_DIR.resolve():
        raise BundleError(f'M3 must use the original pretrained checkpoint {MODEL_DIR}, not {model_dir}')
    prov = json.loads(WEIGHTS_PROVENANCE.read_text())
    tok = json.loads(TOKENIZER_PROVENANCE.read_text())['microsoft/deberta-v3-base']
    weights, config = sha256_file(model_dir / 'pytorch_model.bin'), sha256_file(model_dir / 'config.json')
    spm = sha256_file(SPM_PATH)
    checks = {'weights_match_provenance': weights == prov['sha256'] == prov['published_lfs_sha256'],
              'config_matches_provenance': config == prov['config_json_sha256'],
              'spm_matches_provenance': spm == tok['files']['spm.model']['sha256'],
              'same_revision': prov['revision'] == tok['revision'], 'repo': prov['repo'] == 'microsoft/deberta-v3-base'}
    cfg = json.loads((model_dir / 'config.json').read_text())
    checks['architecture'] = (cfg['hidden_size'], cfg['num_hidden_layers'], cfg['vocab_size']) == (768, 12, 128100)
    if not all(checks.values()):
        raise BundleError(f'checkpoint verification failed: {checks}')
    return {'repo': prov['repo'], 'revision': prov['revision'], 'weights_sha256': weights, 'config_sha256': config,
            'spm_sha256': spm, 'checks': checks}


def load_frozen_encoder(device: str, dtype=None):
    """DebertaV2Model.from_pretrained with the historical loader's arguments, plus loading-info checks; eval + frozen."""
    import torch
    from transformers import DebertaV2Model
    verify_checkpoint()
    dtype = dtype or torch.float32
    enc, info = DebertaV2Model.from_pretrained(str(MODEL_DIR), local_files_only=True, dtype=dtype, output_loading_info=True)
    if info.get('missing_keys'):
        raise BundleError(f'encoder weights missing from checkpoint: {info["missing_keys"][:5]}')
    if info.get('mismatched_keys'):
        raise BundleError(f'shape-mismatched weights: {info["mismatched_keys"][:5]}')
    freeze_encoder(enc).to(device)
    return enc, {k: sorted(map(str, v)) for k, v in info.items() if isinstance(v, (list, set))}


def freeze_encoder(enc):
    """Eval mode (dropout inactive) and every parameter frozen; returns the same module."""
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    if enc.training or any(p.requires_grad for p in enc.parameters()):
        raise BundleError('encoder not frozen')
    return enc


def parameter_fingerprint(enc) -> str:
    h = hashlib.sha256()
    for name, p in sorted(enc.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().to('cpu').contiguous().numpy().tobytes())
    return h.hexdigest()


def tokenizer():
    historical_import()
    from encoder001_tokenization import DirectTokenizer
    return DirectTokenizer(SPM_PATH)


def embed(enc, tok, texts, device: str, micro_batch: int = 8):
    """Pooled essay vectors [n, 768] (float32) in input order, with per-essay token/chunk/unknown counts.

    Asserts complete token coverage: content positions attributed to each essay equal its full token count.
    """
    import torch
    historical_import()
    from encoder001_model import make_batch, pool_essays
    from encoder001_tokenization import count_unknown, chunk_sizes
    out, stats = [], []
    for i in range(0, len(texts), micro_batch):
        ids = [tok.encode_content(t) for t in texts[i:i + micro_batch]]
        b = make_batch(ids, device)
        cover = torch.zeros(b.n_essays, dtype=torch.long).index_add(0, b.essay_index.cpu(), b.content_mask.sum(1).cpu())
        if cover.tolist() != [len(x) for x in ids]:
            raise BundleError('content-token coverage differs from the essay token counts')
        with torch.inference_mode():
            h = enc(input_ids=b.input_ids, attention_mask=b.attention_mask).last_hidden_state
            v = pool_essays(h, b.content_mask, b.essay_index, b.n_essays)
        out.append(v.float().cpu().numpy())
        stats += [{'tokens': len(x), 'chunks': len(chunk_sizes(len(x))), 'unknown': count_unknown(x)} for x in ids]
    X = np.vstack(out) if out else np.zeros((0, 768), np.float32)
    if not np.isfinite(X).all():
        raise BundleError('non-finite embedding')
    return X, stats


def identity(device: str, split: str, plan_sha: str, shard: int, ckpt: dict) -> dict:
    import torch
    import transformers
    return {'model': 'M3', 'split': split, 'plan_sha256': plan_sha, 'shard': shard, 'device': device, 'dtype': 'float32',
            'checkpoint': {k: ckpt[k] for k in ('repo', 'revision', 'weights_sha256', 'config_sha256', 'spm_sha256')},
            'config_sha256': sha256_file(CONFIG_PATH),
            'code_sha256': {p: sha256_file(ROOT / p) for p in
                            ('src/dec2026/m3_encoder.py', 'src/dec2026/bundle01_common.py') + HIST_CODE},
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'content_budget': 510, 'pooling': 'pool_essays: content-token-weighted mean of last_hidden_state'}


def run_extraction(ids, texts, out_dir, device, split, max_essays, max_seconds, shard_size=32, micro_batch=8,
                   authorised_run_id=None, enc=None, tok=None):
    """Resumable immutable shards. Existing shards are reused only after full identity/text/bytes verification.

    Stops (cleanly, after the current shard) when ``max_essays`` new essays were embedded or ``max_seconds`` elapsed.
    """
    ids = check_unique_ids(ids)
    if len(texts) != len(ids):
        raise BundleError('ids/texts misaligned')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = {'split': split, 'ids': ids, 'text_sha256': [sha256_text(t) for t in texts], 'shard_size': shard_size,
            'authorised_run_id': authorised_run_id}
    plan_sha = sha256_json(plan)
    plan_path = out / 'plan.json'
    if plan_path.exists():
        if sha256_json(json.loads(plan_path.read_text())) != plan_sha:
            raise BundleError('existing plan.json differs; use a new output directory')
    else:
        with open(plan_path, 'x') as f:
            json.dump(plan, f)
    ckpt = verify_checkpoint()
    fp_before = None
    tok = tok or tokenizer()
    t0, new, log = time.perf_counter(), 0, []
    for k in range(math.ceil(len(ids) / shard_size)):
        sl = slice(k * shard_size, (k + 1) * shard_size)
        stem, ident = out / f'shard_{k:05d}', identity(device, split, plan_sha, k, ckpt)
        if stem.with_suffix('.json').exists():
            read_matrix_cache(stem, ident, ids[sl], texts[sl])
            log.append({'shard': k, 'status': 'verified_existing'})
            continue
        if new >= max_essays or time.perf_counter() - t0 >= max_seconds:
            log.append({'shard': k, 'status': 'not_started_cap_reached'})
            break
        if enc is None:
            enc, _ = load_frozen_encoder(device)
        if fp_before is None:
            fp_before = parameter_fingerprint(freeze_encoder(enc))
        s0 = time.perf_counter()
        X, stats = embed(enc, tok, texts[sl], device, micro_batch)
        _sync(device)
        sec = time.perf_counter() - s0
        write_matrix_cache(stem, ids[sl], texts[sl], X, [f'dim_{i:03d}' for i in range(X.shape[1])], ident)
        with open(stem.parent / f'{stem.name}_stats.json', 'x') as f:
            json.dump({'ids': ids[sl], 'seconds': sec, 'essays': stats}, f)
        new += len(stats)
        log.append({'shard': k, 'status': 'written', 'essays': len(stats), 'seconds': sec,
                    'chunks': sum(s['chunks'] for s in stats), 'tokens': sum(s['tokens'] for s in stats)})
    if enc is not None and fp_before is not None and parameter_fingerprint(enc) != fp_before:
        raise BundleError('encoder parameters changed during extraction')
    complete = all(x['status'] != 'not_started_cap_reached' for x in log) and len(log) == math.ceil(len(ids) / shard_size)
    return {'plan_sha256': plan_sha, 'shards': log, 'new_essays': new, 'complete': complete,
            'elapsed_seconds': time.perf_counter() - t0, 'parameters_unchanged': True if fp_before else None}


def load_shards(out_dir, ids, texts, device, split) -> np.ndarray:
    """Concatenate a COMPLETE, verified extraction; any missing or mismatched shard raises."""
    out = Path(out_dir)
    plan = json.loads((out / 'plan.json').read_text())
    if plan['ids'] != list(ids) or plan['split'] != split:
        raise BundleError('plan ids/split differ from the requested essays')
    plan_sha, ckpt, size = sha256_json(plan), verify_checkpoint(), plan['shard_size']
    parts = []
    for k in range(math.ceil(len(ids) / size)):
        sl = slice(k * size, (k + 1) * size)
        X, _ = read_matrix_cache(out / f'shard_{k:05d}', identity(device, split, plan_sha, k, ckpt), ids[sl], texts[sl])
        parts.append(X)
    return np.vstack(parts)


def _sync(device):
    import torch
    if device == 'mps':
        torch.mps.synchronize()
    elif device.startswith('cuda'):
        torch.cuda.synchronize()


def forecast(pilot_dir, counts=None) -> dict:
    """Extraction-time forecast from a pilot's measured seconds per chunk and TRAINING-split chunk counts only.

    Tokenises the approved PERSUADE training essays (no model, no labels) to get the chunk distribution; other
    partitions are scaled by essay count (mean training chunks per essay), so validation/test text is not read.
    """
    from encoder001_tokenization import chunk_sizes
    stats = [json.loads(p.read_text()) for p in sorted(Path(pilot_dir).glob('shard_*_stats.json'))]
    sec = sum(s['seconds'] for s in stats)
    chunks = sum(e['chunks'] for s in stats for e in s['essays'])
    if not chunks:
        raise BundleError('pilot has no measured chunks')
    tok = tokenizer()
    tr = load_persuade_development('train')
    per_essay = [len(chunk_sizes(len(tok.encode_content(t)))) for t in tr['full_text']]
    mean_chunks = float(np.mean(per_essay))
    counts = counts or {'persuade_train': len(tr), 'persuade_validation': 3120, 'persuade_test': 10402,
                        'ellipse_train': 2683, 'ellipse_validation': 691, 'ellipse_test': 2196}
    spc = sec / chunks
    est = {k: {'essays': n, 'chunks_est': (sum(per_essay) if k == 'persuade_train' else n * mean_chunks)}
           for k, n in counts.items()}
    for v in est.values():
        v['hours_est'] = v['chunks_est'] * spc / 3600
    return {'pilot_seconds': sec, 'pilot_chunks': chunks, 'seconds_per_chunk': spc,
            'train_chunks_per_essay': {'mean': mean_chunks, 'max': int(max(per_essay)),
                                       'share_multi_chunk': float(np.mean(np.array(per_essay) > 1))},
            'estimates': est, 'total_hours_est': sum(v['hours_est'] for v in est.values()),
            'caveat': 'linear in chunks from a short pilot; ELLIPSE/validation/test chunk counts assumed equal to the PERSUADE training mean (ELLIPSE essays are shorter on average, so this is conservative only if per-chunk cost is constant)'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    fc = sub.add_parser('forecast')
    fc.add_argument('--pilot-dir', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--split', choices=['train', 'validation'], required=True)
    e.add_argument('--device', required=True, help='cpu, mps or cuda (explicit; no silent fallback)')
    e.add_argument('--max-essays', type=int, required=True)
    e.add_argument('--max-seconds', type=float, required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--shard-size', type=int, default=32)
    e.add_argument('--micro-batch', type=int, default=8)
    e.add_argument('--authorised-run-id', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'forecast':
        historical_import()
        print(json.dumps(forecast(a.pilot_dir), indent=1))
        return 0
    import torch
    if a.device == 'mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS requested but unavailable')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')
    if (a.max_essays > UNCAPPED_LIMIT or a.split == 'validation') and not a.authorised_run_id:
        raise SystemExit('above the pilot cap or on validation requires --authorised-run-id (gated full extraction)')
    df = load_persuade_development(a.split)
    res = run_extraction(df['essay_id_comp'].tolist(), df['full_text'].tolist(), a.out, a.device, a.split,
                         a.max_essays, a.max_seconds, a.shard_size, a.micro_batch, a.authorised_run_id)
    print(json.dumps({**res, 'spec': spec_hashes()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
