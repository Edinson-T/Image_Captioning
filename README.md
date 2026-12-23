# Image Captioning on Flickr8k (ViT + Transformer Decoder from Scratch)

This project builds an **image captioning system** that takes a photograph as input and writes a natural English sentence describing what is happening in the scene.

Our main model combines a **Vision Transformer (ViT)** image encoder and an **autoregressive Transformer text decoder with cross-attention**, both implemented **completely from scratch in PyTorch** (no `nn.Transformer`, no `nn.MultiheadAttention`, and no pretrained weights for the main model). We then benchmark it against four required baselines on the official Flickr8k Karpathy split:

1. **Single-caption training** (`single`): training with only 1 caption per image instead of all 5.
2. **Coarser image patches** (`vit32`): using `32 × 32` patches instead of `16 × 16`.
3. **Frozen EfficientNetV2-S** (`efficientnet`): replacing the scratch ViT with a frozen ImageNet-pretrained CNN backbone.
4. **Frozen CLIP ViT-B/32** (`clip`): replacing the scratch ViT with a frozen CLIP vision encoder (with its text encoder discarded to save memory).

---

## Table of Contents

- [1. Dataset & Preprocessing](#1-dataset--preprocessing)
- [2. How the Model Works](#2-how-the-model-works)
- [3. Training Setup & Early Stopping](#3-training-setup--early-stopping)
- [4. Evaluation Metrics Explained](#4-evaluation-metrics-explained)
- [5. Experimental Results & Charts](#5-experimental-results--charts)
  - [Training and Validation Loss Curves](#training-and-validation-loss-curves)
  - [Test-Set Metrics Comparison](#test-set-metrics-comparison)
  - [Qualitative Examples](#qualitative-examples)
  - [Key Takeaways](#key-takeaways)
- [6. Project Structure](#6-project-structure)
- [7. How to Run](#7-how-to-run)

---

## 1. Dataset & Preprocessing

We use the **Flickr8k** dataset with the official **Karpathy split** (`dataset_flickr8k.json`). Every image comes with **5 human-written descriptions**.

| Split | Images | Captions Used | Purpose |
|---|---:|---|---|
| **Train** | 6,000 | All 5 per image (**30,000 pairs**), or 1 per image (**6,000 pairs**) for the `single` baseline | Learn model weights |
| **Validation** | 1,000 | All 5 per image | Monitor overfitting, select `best.pt`, and trigger early stopping |
| **Test** | 1,000 | All 5 per image (reference set) | Final evaluation on unseen images (never used during training) |

### Vocabulary & Tokenization
- Words are lowercased from Karpathy's tokenized sentences.
- A shared vocabulary is built **strictly from the training split** (keeping words that appear at least 3 times), resulting in **3,480 tokens**, including four special tokens:
  - `<pad>` (0): pads shorter sentences in a batch
  - `<bos>` (1): signals the start of a caption
  - `<eos>` (2): signals the end of a caption
  - `<unk>` (3): replaces rare/unseen words
- Maximum caption length is capped at **32 tokens** (including `<bos>` and `<eos>`).

### Image Transformations
- **Scratch ViT (`vit16`, `single`, `vit32`)**: resized to `224 × 224` (bicubic), converted to tensor, and normalized to `[-1, 1]` (`mean=0.5, std=0.5`).
- **Frozen EfficientNetV2-S**: uses PyTorch's official `EfficientNet_V2_S_Weights.DEFAULT.transforms()` (`384 × 384` resize/crop, bilinear interpolation, ImageNet mean/std).
- **Frozen CLIP ViT-B/32**: uses OpenAI CLIP's official `CLIPImageProcessor` transforms (`224` shortest-edge bicubic resize, `224 × 224` center crop, CLIP mean/std).
- **Direction-Safe Augmentation**: during training, images are randomly flipped horizontally with 50% probability **only if** none of the image's reference captions contain the words `"left"` or `"right"` (so flipping never makes a ground-truth description false).

---

## 2. How the Model Works

At a high level, the encoder turns an image into a list of visual feature vectors ("visual memory"), and the decoder generates the caption **one word at a time** while looking back at both the words it already wrote and the visual memory.

![Image Captioning Architecture](figures/architecture.png)

### Built Completely From Scratch (`src/model.py`)
Neither the ViT encoder nor the Transformer decoder uses `nn.Transformer`, `nn.MultiheadAttention`, or `F.scaled_dot_product_attention`. Every core building block is written directly with basic PyTorch layers (`nn.Linear`, `nn.Conv2d`, `nn.LayerNorm`, `nn.Embedding`, `nn.Dropout`, `nn.GELU`) and tensor math:

![ViT + Transformer Decoder](figures/transformer_architecture.png)

- **Vision Transformer (`VisionTransformer`)**:
  - Splits a `224 × 224` image into non-overlapping `16 × 16` patches using a single strided convolution (`14 × 14 = 196` visual tokens; `7 × 7 = 49` tokens for `vit32`).
  - Adds a learned positional embedding to each patch so the model knows where every patch sits in the image.
  - Passes all patch tokens through **3 Pre-LN Transformer blocks** (6 attention heads × 32 dims = width 192; feed-forward hidden size 768) and a final `LayerNorm`.
  - Why only 3 layers? Because Flickr8k has just 6,000 training images, and Transformers lack convolutional inductive bias—keeping the network compact (`4.65M` parameters) prevents severe overfitting.
- **Autoregressive Transformer Decoder (`CaptionModel`)**:
  - Embeds input tokens to width `192` and adds learned sequence positions.
  - Runs **3 Pre-LN Decoder blocks**, each performing:
    1. **Masked Self-Attention**: each word can only attend to itself and earlier words (a strict upper-triangular causal mask hides future tokens, and a key mask hides `<pad>` tokens).
    2. **Cross-Attention**: queries come from the text decoder, while keys and values come from the visual encoder's output tokens, letting each word focus on the relevant regions of the photo.
    3. **Position-wise Feed-Forward Network**: `192 → 768 → 192` with GELU and residual connections.
  - At test time, generation starts with `<bos>` and uses **greedy decoding** (picking the highest-scoring valid word at each step, masking `<pad>`, `<bos>`, and `<unk>`) until `<eos>` or 32 tokens.
- **Frozen Pretrained Baselines (`FrozenVision`)**:
  - **EfficientNetV2-S**: extracts the last spatial feature map (`12 × 12 = 144` tokens × `1,280` channels), freezes all `20.18M` backbone weights, locks `.eval()` mode (so BatchNorm running stats never drift), and trains a linear projection (`1280 → 192`) + the scratch 3-layer decoder (`3.37M` trainable params).
  - **CLIP ViT-B/32**: loads **only** `CLIPVisionModel` (`openai/clip-vit-base-patch32`) so the text encoder is never loaded into memory. Extracts the `49` spatial patch tokens (`768` channels, excluding the CLS token), freezes all `87.46M` backbone weights in `.eval()` mode, and trains a linear projection (`768 → 192`) + the scratch 3-layer decoder (`3.27M` trainable params).

---

## 3. Training Setup & Early Stopping

All five models share the exact same training protocol for a fair comparison:

- **Loss Function**: Token-level Cross-Entropy with teacher forcing (`<bos> w₁ ... wₙ` predicts `w₁ ... wₙ <eos>`), ignoring `<pad>` tokens and normalizing by active target tokens.
- **Efficient Multi-Caption Batching**: Each batch contains **24 images**. The visual encoder processes each image **once**, and its visual features are indexed across all of that image's captions (`24 × 5 = 120` captions per step for 5-caption models; `24` captions per step for `single`).
- **Optimizer & Regularization**: `AdamW` (`lr = 3e-4`, `weight_decay = 0.05`), gradient clipping at `1.0`, dropout `0.15`, mixed precision (`torch.autocast` + `GradScaler`) on an NVIDIA RTX 4060 Laptop GPU, random seed `27`.
- **Early Stopping & Checkpoint Selection**: Up to 30 epochs with `--patience 3` (`--min-delta 0.0`). Training automatically stops once validation loss fails to improve for 3 consecutive epochs, and evaluation always uses the checkpoint with the **lowest validation loss** (`best.pt`).

---

## 4. Evaluation Metrics Explained

Each model generates 1 caption per unseen test image (1,000 images total), which is scored against all **5 human reference captions** using 6 metrics (higher is better for all 6):

- **BLEU-1 to BLEU-4**: Measure how closely the generated words and short phrases (1-word up to 4-word n-grams) match human references, with a penalty for overly short sentences.
- **CIDEr**: Designed specifically for image captioning. It weights n-grams by TF-IDF distinctiveness across the dataset, rewarding specific scene words (like *"skier"* or *"trampoline"*) much more than generic filler words (like *"a"* or *"is"*).
- **BERTScore F1**: Uses contextual embeddings from `distilbert-base-uncased` (layer 5) to measure **meaning similarity** rather than exact wording, giving partial credit for valid paraphrases (e.g., *"snowy hill"* vs. *"mountain"*).

---

## 5. Experimental Results & Charts

### Summary Table (1,000 Test Images)

| Model Variant | Trainable / Frozen Params | Best Epoch (Stopped) | Best Val Loss | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | CIDEr | BERTScore F1 | Unique Captions (/1,000) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ViT-16 (5 captions, scratch)** | 4.65M / 0 | 14 (17) | 2.9938 | 0.4668 | 0.2833 | 0.1691 | 0.1057 | 0.2188 | 0.8211 | 503 |
| **ViT-16 (1 caption, scratch)** | 4.65M / 0 | 9 (12) | 3.5230 | 0.4312 | 0.2465 | 0.1323 | 0.0781 | 0.1327 | 0.8126 | 194 |
| **ViT-32 (5 captions, scratch)** | 5.06M / 0 | 17 (20) | 3.0036 | 0.4698 | 0.2761 | 0.1559 | 0.0929 | 0.1883 | 0.8200 | 483 |
| **Frozen EfficientNetV2-S** | 3.37M / 20.18M | 14 (17) | 2.7600 | 0.6016 | 0.4269 | 0.2916 | 0.1931 | 0.5246 | 0.8613 | 891 |
| **Frozen CLIP ViT-B/32** | 3.27M / 87.46M | 14 (17) | **2.6287** | **0.6652** | **0.4952** | **0.3549** | **0.2504** | **0.6612** | **0.8724** | **952** |

*BERTScore configuration across all five runs: `distilbert-base-uncased_L5_no-idf_version=0.3.12(hug_trans=4.57.6)`.*

---

### Training and Validation Loss Curves

![Training and Validation Loss Across All Five Models](figures/train_val_loss.png)

**What to look for in this chart:**
- **Single-caption overfitting**: The red curve (`ViT-16, 1 caption`) drops quickly on training loss, but its validation loss stalls high at **3.52** by epoch 9 and begins rising—a classic sign of memorizing only 6,000 sentences.
- **Benefit of 5 captions**: With all 5 captions (`ViT-16`, blue), validation loss keeps dropping all the way to **2.99** at epoch 14 (`-0.53` lower than single-caption training).
- **Pretrained visual features converge lower and faster**: Even though EfficientNetV2-S (teal) and CLIP (purple) are completely frozen, their rich visual representations let the same 3-layer decoder reach much lower validation losses (**2.76** and **2.63** at epoch 14).

---

### Test-Set Metrics Comparison

![Test-Set Performance on Flickr8k](figures/metrics_comparison.png)

---

### Qualitative Examples

![Sample Generated Captions on Held-Out Flickr8k Test Images](figures/qualitative_examples.png)

---

### Key Takeaways

1. **Multiple captions per image make a huge difference (`vit16` vs. `single`)**:
   - Using 5 captions instead of 1 boosts CIDEr by **+64.9%** (`0.1327 → 0.2188`), BLEU-4 by **+35.3%** (`0.0781 → 0.1057`), and increases caption diversity by **2.6×** (`194 → 503` unique test captions).
   - With only 1 caption per image, the model quickly overfits and falls back to repetitive, mismatched templates (e.g., *"a man in a blue shirt is riding a bike on a snowboard"*).
2. **Finer `16 × 16` patches outperform coarser `32 × 32` patches (`vit16` vs. `vit32`)**:
   - Keeping 196 visual tokens instead of 49 gives the decoder's cross-attention 4× finer spatial detail, lifting CIDEr from `0.1883` to `0.2188` (**+16.2%**) and BLEU-4 from `0.0929` to `0.1057` (**+13.8%**).
   - As seen in Example 2 above, `vit16` correctly spots *"a young boy in a swimming pool"*, whereas `vit32` loses fine facial/body detail and guesses *"a brown dog is running through water"*.
3. **Pretrained visual encoders dramatically outperform scratch ViTs on small datasets**:
   - Vision Transformers trained from scratch on just 6,000 images struggle to learn general visual concepts for less common scenes (like the playground slide in Example 3).
   - Plugging in frozen **EfficientNetV2-S** features more than doubles CIDEr (`0.2188 → 0.5246`), while frozen **CLIP ViT-B/32**—pretrained directly on image–text pairs—triples CIDEr (`0.2188 → 0.6612`), reaches **0.2504 BLEU-4**, and writes **952 distinct captions** across the 1,000 test images.

---

## 6. Project Structure

```text
.
├── run.py               # CLI entry point: training, early stopping, greedy decoding, and scoring
├── src/
│   ├── data.py          # Loads Karpathy Flickr8k split, builds train-only vocab, batches captions
│   ├── model.py         # From-scratch Attention, Transformer Block, ViT, Decoder, and FrozenVision
│   └── metrics.py       # Computes BLEU-1..4, CIDEr, and multi-reference BERTScore F1
├── figures/
│   ├── architecture.png              # High-level end-to-end captioning pipeline diagram
│   ├── transformer_architecture.png  # Detailed 3-block Pre-LN ViT Encoder + Decoder diagram
│   ├── train_val_loss.png            # Train & validation loss curves with early-stopping checkpoints
│   ├── metrics_comparison.png        # Test-set comparison across all 6 evaluation metrics
│   └── qualitative_examples.png      # Real test photos with ground-truth and model-generated captions
├── data/
│   ├── Flicker8k_Dataset/        # 8,000 Flickr8k JPEG images
│   └── dataset_flickr8k.json     # Karpathy split annotations
├── results/
│   ├── vit16/                    # Main model checkpoints, history, predictions, metrics
│   ├── single/                   # Baseline 1 (1 caption per image)
│   ├── vit32/                    # Baseline 2 (32×32 patch size)
│   ├── efficientnet/             # Baseline 3 (Frozen EfficientNetV2-S)
│   └── clip/                     # Baseline 4 (Frozen CLIP ViT-B/32, vision-only)
├── README.md
└── requirements.txt
```

---

## 7. How to Run

### Step 1: Install Dependencies
Use Python 3.10+ with a matching PyTorch/torchvision build (CUDA recommended; see [pytorch.org](https://pytorch.org/get-started/locally/)):

```bash
python -m pip install -r requirements.txt
```

### Step 2: Prepare the Dataset
Download the [Flickr8k images](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip) and [Karpathy's annotation archive](https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip) (extract only `dataset_flickr8k.json`), and place them as:

```text
data/
  Flicker8k_Dataset/
    1000268201_693b08cb0e.jpg
    ...
  dataset_flickr8k.json
```

*(Use `--images` and `--split` if your files are stored elsewhere.)*

### Step 3: Train, Generate Test Captions, and Score
Run the main model and all four baselines with early stopping (`--patience 3`, `--epochs 30` max):

```bash
python run.py all --variant vit16        --epochs 30 --patience 3 --workers 4
python run.py all --variant single       --epochs 30 --patience 3 --workers 4
python run.py all --variant vit32        --epochs 30 --patience 3 --workers 4
python run.py all --variant efficientnet --epochs 30 --patience 3 --workers 4
python run.py all --variant clip         --epochs 30 --patience 3 --workers 4
```

### Useful Options
- **Run a single stage**: replace `all` with `train`, `predict`, or `score`.
- **Resume training**: re-running the same command automatically resumes from `results/<variant>/last.pt`.
- **Disable early stopping**: pass `--patience 0`.
- **Quick pipeline check**: `python run.py all --smoke --epochs 2 --batch-size 4` (runs on a single batch into a separate `*-smoke` folder).
- **Outputs per variant** (`results/<variant>/`):
  - `best.pt` / `last.pt`: lowest validation-loss checkpoint and latest resumable checkpoint
  - `history.json`: per-epoch training and validation cross-entropy loss
  - `predictions.json`: greedy test captions with all 5 references
  - `metrics.json` & `scored_predictions.json`: corpus BLEU-1..4, CIDEr, BERTScore F1, and per-image scores
