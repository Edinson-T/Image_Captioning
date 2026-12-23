"""Run training and evaluate the best validation-loss checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

# Prefer local .deps/ packages and .cache/ model weights if present
_ROOT = Path(__file__).resolve().parent
_DEPS = _ROOT / '.deps'
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))
if (_ROOT / '.cache' / 'hf').is_dir():
    os.environ['HF_HOME'] = str(_ROOT / '.cache' / 'hf')
if (_ROOT / '.cache' / 'torch').is_dir():
    os.environ['TORCH_HOME'] = str(_ROOT / '.cache' / 'torch')

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data import Images, collate, load_split, vocabulary
from src.model import CaptionModel


# Five required experiments: variant -> (encoder_kind, patch_size, captions_per_image)
VARIANTS = {
    'vit16': ('vit', 16, None),          # Main model: scratch ViT 16x16, all 5 captions
    'single': ('vit', 16, 1),            # Baseline 1: scratch ViT 16x16, 1 caption per image
    'vit32': ('vit', 32, None),          # Baseline 2: scratch ViT 32x32, all 5 captions
    'efficientnet': ('efficientnet', 16, None),  # Baseline 3: frozen EfficientNetV2-S
    'clip': ('clip', 16, None),                  # Baseline 4: frozen CLIP ViT-B/32
}


''' Save checkpoint/JSON atomically via a temp file to avoid corruption on interruption. '''
def save(checkpoint, path):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def atomic_json(data, path):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


''' Build a deterministic DataLoader (persistent_workers avoids Windows spawn overhead). '''
def loader(args, records, model, vocab, captions=None, training=False, epoch=0,
           persistent=False):
    dataset = Images(args.images, records, model.transform, vocab, model.length,
                     captions, augment=training)
    generator = torch.Generator().manual_seed(args.seed + epoch)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                      num_workers=args.workers, collate_fn=collate,
                      pin_memory=args.device.type == 'cuda', generator=generator,
                      persistent_workers=persistent and args.workers > 0)


''' Run one epoch of teacher-forced cross-entropy (training if optimizer is given, else eval). '''
def loss_epoch(model, batches, device, optimizer=None, scaler=None, smoke=False):
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0., 0
    with torch.set_grad_enabled(training):
        for images, tokens, owners, _, _ in batches:
            images = images.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)
            owners = owners.to(device, non_blocking=True)
            # Teacher forcing: input = tokens[:, :-1] (<bos>...w_n), target = tokens[:, 1:] (w_1...<eos>)
            target = tokens[:, 1:]
            count = target.ne(0).sum()  # Number of non-pad target tokens
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                logits = model(images, tokens[:, :-1], owners)  # [B_cap, S-1, vocab_size]
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(),
                                       ignore_index=0, reduction='sum')
            if training:
                scaler.scale(loss / count).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.detach().item()
            total_tokens += count.item()
            if smoke:
                break
    return total_loss / total_tokens  # Mean cross-entropy per non-pad token


''' Reconstruct early-stopping best val_loss and consecutive stale epochs from history. '''
def early_stopping_state(history, min_delta):
    best = float('inf')
    stale = 0
    for row in history:
        if row['val_loss'] < best - min_delta:
            best = row['val_loss']
            stale = 0
        else:
            stale += 1
    return best, stale


''' Train a model variant with checkpoint resume, best-val selection, and early stopping. '''
def train(args, splits, directory):
    kind, patch, captions = VARIANTS[args.variant]
    train_records = splits['train']
    if captions is None and any(len(refs) < 3 for _, refs in train_records):
        raise ValueError('The training split must supply at least three captions per image')

    # 1. Build shared training-only vocabulary and initialize model + AdamW + AMP scaler
    vocab = vocabulary(train_records)
    config = dict(kind=kind, patch=patch)
    if args.smoke:
        config.update(width=48, encoder_depth=1, decoder_depth=1)
    model = CaptionModel(len(vocab), **config).to(args.device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=.05)
    scaler = torch.amp.GradScaler('cuda', enabled=args.device.type == 'cuda')

    # 2. Resume from last.pt if it exists and matches current settings
    history = []
    best = float('inf')
    latest = directory / 'last.pt'
    split_digest = hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    settings = dict(batch_size=args.batch_size, seed=args.seed, variant=args.variant,
                    lr=args.lr, split_digest=split_digest, smoke=args.smoke)
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['vocab'] != vocab or state['config'] != config or state['settings'] != settings:
            raise ValueError('Existing checkpoint settings differ. Choose a new --output.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history, best = state['history'], state['best']

    # 3. Check if early stopping was already reached in a previous run
    es_best, stale = early_stopping_state(history, args.min_delta)
    if args.patience > 0 and stale >= args.patience:
        print(f'Early stopping already satisfied at epoch {len(history)} '
              f'(best val_loss={best:.4f})', flush=True)
        return

    # 4. Main training loop with persistent DataLoader workers
    validation = loader(args, splits['val'], model, vocab, persistent=True)
    batches = loader(args, train_records, model, vocab, captions, True,
                     epoch=len(history) + 1, persistent=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.manual_seed(args.seed + epoch)
        batches.generator.manual_seed(args.seed + epoch)
        train_loss = loss_epoch(model, batches, args.device, optimizer, scaler, args.smoke)
        val_loss = loss_epoch(model, validation, args.device, smoke=args.smoke)
        if not (torch.isfinite(torch.tensor(train_loss)) and torch.isfinite(torch.tensor(val_loss))):
            raise RuntimeError('Non-finite loss')
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss)
        history.append(row)
        print(row, flush=True)

        # Track best checkpoint (strictly lowest val_loss) and early-stopping patience
        improved = val_loss < best
        best = min(best, val_loss)
        if val_loss < es_best - args.min_delta:
            es_best = val_loss
            stale = 0
        else:
            stale += 1
        checkpoint = dict(config=config, vocab=vocab, model=model.state_dict(),
                          optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                          history=history, best=best, settings=settings)
        if improved:
            save(checkpoint, directory / 'best.pt')
        save(checkpoint, latest)
        atomic_json(history, directory / 'history.json')
        if args.patience > 0 and stale >= args.patience:
            print(f'Early stopping at epoch {epoch} '
                  f'(no val_loss improvement > {args.min_delta} for {args.patience} epochs; '
                  f'best val_loss={best:.4f})', flush=True)
            break


''' Load best.pt and generate greedy captions for all held-out test images. '''
@torch.no_grad()
def predict(args, splits, directory):
    state = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
    if state['settings']['split_digest'] != hashlib.sha256(Path(args.split).read_bytes()).hexdigest():
        raise ValueError('Prediction split differs from the training split.')
    vocab = state['vocab']
    model = CaptionModel(len(vocab), **state['config']).to(args.device).eval()
    model.load_state_dict(state['model'])
    atomic_json(predict_rows(args, model, vocab, splits['test']), directory / 'predictions.json')


''' Decode token IDs back to space-joined caption strings (stripping <bos> and <eos>). '''
@torch.no_grad()
def predict_rows(args, model, vocab, records):
    model.eval()
    results = []
    for images, _, _, names, refs in loader(args, records, model, vocab):
        for sequence, name, references in zip(model.generate(images.to(args.device)), names, refs):
            end = sequence.index(2) if 2 in sequence else len(sequence)  # Stop at first <eos> (id 2)
            caption = ' '.join(vocab[i] for i in sequence[1:end])        # Skip <bos> at index 0
            results.append(dict(image=name, caption=caption, references=references))
        if args.smoke:
            break
    return results


''' CLI entry point: run train, predict, score, or all stages in sequence. '''
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train', 'predict', 'score', 'all'])
    parser.add_argument('--images', default='data/Flicker8k_Dataset')
    parser.add_argument('--split', default='data/dataset_flickr8k.json')
    parser.add_argument('--output', default='results')
    parser.add_argument('--variant', choices=VARIANTS, default='vit16')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--min-delta', type=float, default=0.0)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=27)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        parser.error('batch size and epochs must be positive')
    if args.patience < 0 or args.min_delta < 0:
        parser.error('patience and min-delta must be non-negative')
    args.device = torch.device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    directory = Path(args.output) / (f'{args.variant}-smoke' if args.smoke else args.variant)
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage != 'score':
        splits = load_split(args.split)
    if args.stage in ('train', 'all'):
        train(args, splits, directory)
    if args.stage in ('predict', 'all'):
        predict(args, splits, directory)
    if args.stage == 'score' or (args.stage == 'all' and not args.smoke):
        from src.metrics import score
        score(directory, args.device)


if __name__ == '__main__':
    main()
