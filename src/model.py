"""Vision encoders and autoregressive caption model."""
import torch
from torch import nn

''' B: batch size, 
    L: sequence length, e.g. length of text or number of patches in an image,
    W: width, 
    H: number of heads, 
    D: dimension of each head,
    S: sequence length of tokens, (In self attention, S=L)
    N: sequence length of context. '''

''' For self and cross attention. '''
class Attention(nn.Module):  
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.size = width // heads            # Dimension of each head: D=W//H
        self.query = nn.Linear(width, width)  # W_q projection matrix
        self.key = nn.Linear(width, width)    # W_k projection matrix
        self.value = nn.Linear(width, width)  # W_v projection matrix
        self.output = nn.Linear(width, width) # W_o projection matrix, final output
        self.dropout = nn.Dropout(dropout)    # Dropout on attention weights

    def split(self, x):
        ''' x has shape [B, L, W]
            After unflattening, W will be split into H and D -->[B, L, H, D]
            Then we transpose 1st and 2nd dimensions -->[B, H, L, D] for multi-head attention'''
        return x.unflatten(-1, (self.heads, self.size)).transpose(1, 2)

    ''' For self attention, tokens and context are from the same tensor. 
        for cross attention, tokens = text and context = image. '''
    def forward(self, tokens, context, mask=None):
        # 1. project Q, K, V and split into multiple heads
        q = self.split(self.query(tokens))   # [B, H, S_q, D]
        k = self.split(self.key(context))    # [B, H, S_k, D]
        v = self.split(self.value(context))  # [B, H, S_k, D]

        # 2. compute scaled dot-product attention scores 
        # Transpose the last two dims of K --> [B, H, D, S_k]
        scores = (q @ k.transpose(-1, -2)) * self.size ** -0.5

        # 3. If mask is True, set scores to -inf, so that softmax will be 0
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))


        # 4. Softmax over key positions (in float32 for numerical stability) + dropout
        weights = self.dropout(scores.float().softmax(dim=-1).to(v.dtype))  # [B, H, S_q, S_k]

        # 5. Weighted sum of V --> [B, H, S_q, D], merge heads back to [B, S_q, W], then project
        return self.output((weights @ v).transpose(1, 2).flatten(2))


''' Single Pre-LN Transformer block (used in both ViT encoder and text decoder). '''
class Block(nn.Module):
    def __init__(self, width, heads, dropout, cross=False):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attn = Attention(width, heads, dropout)
        # Only decoder blocks have cross-attention to read visual memory
        self.cross_norm = nn.LayerNorm(width) if cross else None
        self.cross_attn = Attention(width, heads, dropout) if cross else None
        self.ff_norm = nn.LayerNorm(width)
        # Position-wise FFN: W -> 4W -> W with GELU activation
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, memory=None):
        # 1. Pre-LN self-attention + residual connection
        normalized = self.self_norm(x)
        x = x + self.dropout(self.self_attn(normalized, normalized, mask))
        # 2. Pre-LN cross-attention (decoder only): Q from text, K/V from visual memory
        if self.cross_attn is not None:
            x = x + self.dropout(self.cross_attn(self.cross_norm(x), memory))
        # 3. Pre-LN feed-forward network + residual connection
        return x + self.dropout(self.ff(self.ff_norm(x)))


''' From-scratch Vision Transformer (ViT) encoder for 224x224 RGB images. '''
class VisionTransformer(nn.Module):
    def __init__(self, patch, width, heads, depth, dropout):
        super().__init__()
        # Split image into non-overlapping patch x patch tokens via strided conv
        self.patch_embed = nn.Conv2d(3, width, patch, stride=patch)
        # Learned 2D spatial position embeddings: [1, (224/patch)^2, W] (196 for 16x16, 49 for 32x32)
        self.position = nn.Parameter(torch.empty(1, (224 // patch) ** 2, width))
        nn.init.trunc_normal_(self.position, std=.02)
        # Stack `depth` encoder blocks sequentially (independent weights)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, image):
        # [B, 3, 224, 224] -> [B, W, H_p, W_p] -> [B, N_patches, W] + learned positions
        x = self.patch_embed(image).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            x = block(x)
        return self.norm(x)  # Visual memory: [B, N_patches, W]


''' Frozen pretrained vision backbones (EfficientNetV2-S or CLIP ViT-B/32). '''
class FrozenVision(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        if kind == 'efficientnet':
            from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s
            weights = EfficientNet_V2_S_Weights.DEFAULT
            self.backbone = efficientnet_v2_s(weights=weights).features  # Spatial conv features (no classifier)
            self.transform = weights.transforms()                        # Official 384x384 ImageNet preprocessing
            channels = 1280
        else:
            from transformers import CLIPVisionModel, CLIPImageProcessor
            name = 'openai/clip-vit-base-patch32'
            # Load vision encoder only (discard CLIP text encoder to save memory)
            self.backbone = CLIPVisionModel.from_pretrained(name)
            processor = CLIPImageProcessor.from_pretrained(name)
            from torchvision import transforms as T
            # Official CLIP preprocessing: resize shortest edge to 224, center crop 224x224, normalize
            self.transform = T.Compose([
                T.Resize(processor.size['shortest_edge'], T.InterpolationMode.BICUBIC),
                T.CenterCrop(processor.crop_size['height']), T.ToTensor(),
                T.Normalize(processor.image_mean, processor.image_std)])
            channels = self.backbone.config.hidden_size  # 768 for ViT-B/32
        # Freeze all backbone parameters and lock eval mode
        self.backbone.requires_grad_(False).eval()
        # Trainable linear projection to match decoder width W
        self.project = nn.Linear(channels, width)

    def train(self, mode=True):
        # Keep frozen backbone permanently in eval() (prevents BatchNorm/Dropout drift)
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def features(self, images):
        if self.kind == 'efficientnet':
            # [B, 1280, 12, 12] -> [B, 144, 1280] spatial tokens
            return self.backbone(images).flatten(2).transpose(1, 2)
        # Drop CLS token at index 0 -> [B, 49, 768] patch tokens
        return self.backbone(pixel_values=images).last_hidden_state[:, 1:]

    def forward(self, images):
        return self.project(self.features(images))  # [B, N_visual, W]


''' Full image captioning model: visual encoder + autoregressive Transformer decoder. '''
class CaptionModel(nn.Module):
    def __init__(self, vocab_size, kind='vit', patch=16, width=192, heads=6,
                 encoder_depth=3, decoder_depth=3, dropout=.15, length=32):
        super().__init__()
        self.length = length  # Max caption length (including <bos> and <eos>)
        if kind == 'vit':
            from torchvision import transforms as T
            self.encoder = VisionTransformer(patch, width, heads, encoder_depth, dropout)
            self.transform = T.Compose([T.Resize((224, 224), T.InterpolationMode.BICUBIC),
                                        T.ToTensor(), T.Normalize((.5,) * 3, (.5,) * 3)])
        else:
            self.encoder = FrozenVision(kind, width)
            self.transform = self.encoder.transform
        # Token embedding (id 0 = <pad> is kept zero) + learned sequence position embeddings
        self.embed = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position = nn.Parameter(torch.empty(1, length, width))
        nn.init.trunc_normal_(self.position, std=.02)
        # Stack `decoder_depth` decoder blocks (each with self-attn, cross-attn, and FFN)
        self.decoder = nn.ModuleList(
            Block(width, heads, dropout, cross=True) for _ in range(decoder_depth)
        )
        # Final LayerNorm + linear projection to vocabulary logits
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def decode(self, tokens, memory):
        size = tokens.size(1)  # Current caption length S
        # Causal mask (True above diagonal) blocks future tokens; also mask <pad> (id 0) keys
        future = torch.ones(size, size, dtype=torch.bool, device=tokens.device).triu(1)
        mask = future | tokens[:, None, None, :].eq(0)  # [B, 1, S, S]
        x = self.embed(tokens) + self.position[:, :size]  # [B, S, W]
        # Pass text features serially through all decoder blocks; every block reads the same visual memory
        for block in self.decoder:
            x = block(x, mask, memory)
        return self.output(x)  # Next-token logits: [B, S, vocab_size]

    # For training (teacher forcing)
    def forward(self, images, tokens, owners=None):
        memory = self.encoder(images)  # Encode each image once: [B_img, N_visual, W]
        if owners is not None:
            # Map each caption to its image's visual memory (e.g. 5 captions share 1 image pass)
            memory = memory.index_select(0, owners)
        return self.decode(tokens, memory)

    # For inference (greedy autoregressive decoding)
    @torch.no_grad()
    def generate(self, images):
        memory = self.encoder(images)
        # Start every caption with <bos> (token id 1)
        tokens = torch.full((len(images), 1), 1, dtype=torch.long, device=images.device)
        done = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        for _ in range(self.length - 1):
            logits = self.decode(tokens, memory)[:, -1]  # Logits for the last position: [B, vocab_size]
            # Forbid generating <pad> (0), <bos> (1), and <unk> (3)
            logits[:, :2] = float('-inf')
            logits[:, 3] = float('-inf')
            # Pick highest-scoring word; force <eos> (2) once a sequence has already finished
            next_token = logits.argmax(-1).masked_fill(done, 2)
            tokens = torch.cat((tokens, next_token[:, None]), dim=1)
            done = done | next_token.eq(2)
            if done.all():
                break
        return tokens.tolist()
