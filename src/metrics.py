"""Corpus BLEU, CIDEr and multi-reference BERTScore."""
import json
import os
from pathlib import Path
import sys

# Prefer local .deps/ packages and .cache/hf model cache if present
_ROOT = Path(__file__).resolve().parent.parent
_DEPS = _ROOT / '.deps'
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))
if (_ROOT / '.cache' / 'hf').is_dir():
    os.environ['HF_HOME'] = str(_ROOT / '.cache' / 'hf')


''' Write JSON atomically via a temp file so interrupted writes never corrupt results. '''
def _atomic_json(data, path):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


''' Evaluate predictions.json on BLEU-1..4, CIDEr, and multi-reference BERTScore F1. '''
def score(directory, device):
    from bert_score import BERTScorer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider

    # 1. Load generated captions and their 5 human references per test image
    predictions = json.loads((directory / 'predictions.json').read_text(encoding='utf-8'))
    refs = {row['image']: row['references'] for row in predictions}
    hyps = {row['image']: [row['caption']] for row in predictions}

    # 2. Compute corpus BLEU-1..4 and COCO CIDEr (corpus + per-image)
    bleu, _ = Bleu(4).compute_score(refs, hyps, verbose=0)
    cider, cider_per_image = Cider().compute_score(refs, hyps)

    # 3. Compute multi-reference BERTScore F1 using DistilBERT (layer 5)
    scorer = BERTScorer(model_type='distilbert-base-uncased', num_layers=5,
                        device=str(device), lang='en')
    _, _, f1 = scorer.score([row['caption'] for row in predictions],
                            [row['references'] for row in predictions], batch_size=32)

    # 4. Save corpus summary (metrics.json) and per-image scores (scored_predictions.json)
    values = {f'BLEU-{i}': float(value) for i, value in enumerate(bleu, 1)}
    values.update(CIDEr=float(cider), BERTScore=float(f1.mean()),
                  bertscore_config=scorer.hash, images=len(predictions))
    for row, local_cider, local_f1 in zip(predictions, cider_per_image, f1.tolist()):
        row.update(CIDEr=float(local_cider), BERTScore=local_f1)
    _atomic_json(values, directory / 'metrics.json')
    _atomic_json(predictions, directory / 'scored_predictions.json')
    print(values, flush=True)
