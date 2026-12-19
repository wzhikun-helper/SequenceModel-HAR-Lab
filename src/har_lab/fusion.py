"""Fifth study. Forward takes (raw[B,128,9], stft[B,9,17,17]); only D returns probabilities."""
import torch
from torch import nn
from torch.nn import functional as F


class RawEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for cin, cout, k in [(9, 64, 7), (64, 128, 5), (128, 128, 3)]:
            layers.extend([nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
                           nn.BatchNorm1d(cout), nn.ReLU()])
            if k != 3:
                layers.append(nn.MaxPool1d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, raw):
        return self.net(raw.transpose(1, 2))

    @staticmethod
    def gap(z):
        return z.mean(-1)


class STFTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for cin, cout in [(9, 32), (32, 64), (64, 128)]:
            layers.extend([nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                           nn.BatchNorm2d(cout), nn.ReLU()])
            if cout != 128:
                layers.append(nn.MaxPool2d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, stft):
        return self.net(stft)

    @staticmethod
    def gap(z):
        return z.mean((-2, -1))


class RawClassifier(nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.raw, self.head = raw, nn.Linear(128, 6)

    def forward(self, raw, stft):
        return self.head(self.raw.gap(self.raw(raw)))


class STFTClassifier(nn.Module):
    def __init__(self, image):
        super().__init__()
        self.image, self.head = image, nn.Linear(128, 6)

    def forward(self, raw, stft):
        return self.head(self.image.gap(self.image(stft)))


class Pair(nn.Module):
    def __init__(self, raw, image):
        super().__init__()
        self.raw, self.image = raw, image


class ConcatFusion(Pair):
    def __init__(self, raw, image):
        super().__init__(raw, image)
        self.head = nn.Linear(256, 6)

    def forward(self, raw, stft):
        r = self.raw.gap(self.raw(raw))
        i = self.image.gap(self.image(stft))
        return self.head(torch.cat((r, i), -1))


class PostGAPGating(Pair):
    def __init__(self, raw, image):
        super().__init__(raw, image)
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())
        self.head = nn.Linear(128, 6)

    def blend(self, r, i):
        g = self.gate(torch.cat((r, i), -1))
        return g * r + (1 - g) * i

    def forward(self, raw, stft):
        return self.head(self.blend(self.raw.gap(self.raw(raw)), self.image.gap(self.image(stft))))


class PreGAPGating(PostGAPGating):
    @staticmethod
    def positions(r, i):
        return F.adaptive_avg_pool1d(r, 4).transpose(1, 2), i.mean(2).transpose(1, 2)

    def forward(self, raw, stft):
        r, i = self.positions(self.raw(raw), self.image(stft))
        return self.head(self.blend(r, i).mean(1))


class CrossAttentionFusion(Pair):
    def __init__(self, raw, image):
        super().__init__(raw, image)
        self.attn = nn.MultiheadAttention(128, 4, dropout=0, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(256, 6)

    def forward(self, raw, stft):
        q = self.raw(raw).transpose(1, 2)
        kv = self.image(stft).flatten(2).transpose(1, 2)
        z, _ = self.attn(q, kv, kv, need_weights=True, average_attn_weights=False)
        enhanced = self.norm(q + z)
        return self.head(torch.cat((enhanced.mean(1), kv.mean(1)), -1))


class DecisionFusion(nn.Module):
    """Use same-batch frozen best checkpoints. Never optimize this module."""
    def __init__(self, r, i):
        super().__init__()
        self.r, self.i = r, i
        self.requires_grad_(False)
        self.eval()

    def forward(self, raw, stft):
        if self.training:
            raise RuntimeError('D is evaluation-only')
        pr = self.r(raw, stft).softmax(-1)
        pi = self.i(raw, stft).softmax(-1)
        return (pr + pi) * 0.5


MODELS = {'C': ConcatFusion, 'Gpost': PostGAPGating, 'Gpre': PreGAPGating, 'X': CrossAttentionFusion}


def build_model(kind, seed, parents=None):
    if kind == 'D':
        if not parents or len(parents) != 2:
            raise ValueError('Supply R and I, in that order')
        return DecisionFusion(*parents)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        raw, image = RawEncoder(), STFTEncoder()
        if kind == 'R':
            return RawClassifier(raw)
        if kind == 'I':
            return STFTClassifier(image)
        return MODELS[kind](raw, image)


def counts(model):
    n = sum(p.numel() for p in model.parameters())
    fusion = sum(p.numel() for name, p in model.named_parameters()
                 if name.split('.')[0] in ('gate', 'attn', 'norm'))
    return dict(total=n, deployed=n, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                fusion_excluding_head=fusion)
