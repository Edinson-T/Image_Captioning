"""Vision encoders and autoregressive caption model."""
import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.size = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def split(self, x):
        return x.unflatten(-1, (self.heads, self.size)).transpose(1, 2)

    def forward(self, tokens, context, mask=None):
        q = self.split(self.query(tokens))
        k = self.split(self.key(context))
        v = self.split(self.value(context))
        scores = (q @ k.transpose(-1, -2)) * self.size ** -0.5
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        weights = self.dropout(scores.float().softmax(dim=-1).to(v.dtype))
        return self.output((weights @ v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width, heads, dropout, cross=False):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attn = Attention(width, heads, dropout)
        self.cross_norm = nn.LayerNorm(width) if cross else None
        self.cross_attn = Attention(width, heads, dropout) if cross else None
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, memory=None):
        normalized = self.self_norm(x)
        x = x + self.dropout(self.self_attn(normalized, normalized, mask))
        if self.cross_attn is not None:
            x = x + self.dropout(self.cross_attn(self.cross_norm(x), memory))
        return x + self.dropout(self.ff(self.ff_norm(x)))


class VisionTransformer(nn.Module):
    def __init__(self, patch, width, heads, depth, dropout):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, width, patch, stride=patch)
        self.position = nn.Parameter(torch.empty(1, (224 // patch) ** 2, width))
        nn.init.trunc_normal_(self.position, std=.02)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, image):
        x = self.patch_embed(image).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class FrozenVision(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        if kind == 'efficientnet':
            from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s
            weights = EfficientNet_V2_S_Weights.DEFAULT
            self.backbone = efficientnet_v2_s(weights=weights).features
            self.transform = weights.transforms()
            channels = 1280
        else:
            from transformers import CLIPVisionModel, CLIPImageProcessor
            name = 'openai/clip-vit-base-patch32'
            self.backbone = CLIPVisionModel.from_pretrained(name)
            processor = CLIPImageProcessor.from_pretrained(name)
            from torchvision import transforms as T
            self.transform = T.Compose([
                T.Resize(processor.size['shortest_edge'], T.InterpolationMode.BICUBIC),
                T.CenterCrop(processor.crop_size['height']), T.ToTensor(),
                T.Normalize(processor.image_mean, processor.image_std)])
            channels = self.backbone.config.hidden_size
        self.backbone.requires_grad_(False).eval()
        self.project = nn.Linear(channels, width)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def features(self, images):
        if self.kind == 'efficientnet':
            return self.backbone(images).flatten(2).transpose(1, 2)
        return self.backbone(pixel_values=images).last_hidden_state[:, 1:]

    def forward(self, images):
        return self.project(self.features(images))


class CaptionModel(nn.Module):
    def __init__(self, vocab_size, kind='vit', patch=16, width=192, heads=6,
                 encoder_depth=3, decoder_depth=3, dropout=.15, length=32):
        super().__init__()
        self.length = length
        if kind == 'vit':
            from torchvision import transforms as T
            self.encoder = VisionTransformer(patch, width, heads, encoder_depth, dropout)
            self.transform = T.Compose([T.Resize((224, 224), T.InterpolationMode.BICUBIC),
                                        T.ToTensor(), T.Normalize((.5,) * 3, (.5,) * 3)])
        else:
            self.encoder = FrozenVision(kind, width)
            self.transform = self.encoder.transform
        self.embed = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position = nn.Parameter(torch.empty(1, length, width))
        nn.init.trunc_normal_(self.position, std=.02)
        self.decoder = nn.ModuleList(
            Block(width, heads, dropout, cross=True) for _ in range(decoder_depth)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def decode(self, tokens, memory):
        size = tokens.size(1)
        future = torch.ones(size, size, dtype=torch.bool, device=tokens.device).triu(1)
        mask = future | tokens[:, None, None, :].eq(0)
        x = self.embed(tokens) + self.position[:, :size]
        for block in self.decoder:
            x = block(x, mask, memory)
        return self.output(x)

    def forward(self, images, tokens, owners=None):
        memory = self.encoder(images)
        if owners is not None:
            memory = memory.index_select(0, owners)
        return self.decode(tokens, memory)

    @torch.no_grad()
    def generate(self, images):
        memory = self.encoder(images)
        tokens = torch.full((len(images), 1), 1, dtype=torch.long, device=images.device)
        done = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        for _ in range(self.length - 1):
            logits = self.decode(tokens, memory)[:, -1]
            logits[:, :2] = float('-inf')
            logits[:, 3] = float('-inf')
            next_token = logits.argmax(-1).masked_fill(done, 2)
            tokens = torch.cat((tokens, next_token[:, None]), dim=1)
            done = done | next_token.eq(2)
            if done.all():
                break
        return tokens.tolist()
