"""Independent ECG specialist prototypes; no changes to registered old models.

These are controlled research adaptations, not paper-exact reproductions.
All transforms operate on the current record and preserve the 10-second input.
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from shd.models import ModelConfig, build_model as original_build_model
from shd.models.specialist_backbones import ModernTCNECGBackbone, lead_waveform


SPECS = [
    ("N00", "resnet", "reference", "ResNet reference baseline", "Matched-epoch numerical and budget control", []),
    ("N01", "msconv", "reference", "Multi-scale convolution baseline", "Common reference for all module adaptations", []),
    ("N02", "antialias", "front_end", "Anti-aliased downsampling", "Fixed anti-aliasing low-pass filter before stem stride", ["N01"]),
    ("N03", "derivative", "front_end", "Waveform plus first-derivative input", "Add first-order slope signal while preserving raw waveform", ["N01"]),
    ("N04", "sinc", "front_end", "Learnable bandpass filter bank", "Replace unconstrained stem conv with bounded bandpass filters", ["N01"]),
    ("N05", "wavelet", "front_end", "Two-level Haar detail input", "Raw waveform concatenated with two fixed wavelet detail levels", ["N01"]),
    ("N06", "graph_uniform", "lead_graph", "Uniform lead message passing", "Simple uniform aggregation control across 12 leads", ["N01"]),
    ("N07", "graph_static", "lead_graph", "Static learnable lead graph", "Learn a globally shared inter-lead adjacency matrix", ["N06"]),
    ("N08", "graph_dynamic", "lead_graph", "Per-record correlation lead graph", "Construct normalized non-negative inter-lead graph per ECG", ["N06", "N07"]),
    ("N09", "graph_reliability", "lead_graph", "Reliability-weighted dynamic graph", "Weight lead message passing without manual quality labels", ["N08"]),
    ("N10", "fourier_context", "frequency", "Band-energy frequency context", "Complement temporal tokens with whole-record spectral energy", ["N01"]),
    ("N11", "stft", "frequency", "Single-resolution STFT convolution", "Test standalone time-frequency representation", ["N01"]),
    ("N12", "multistft", "frequency", "Dual-resolution STFT convolution", "Combine short and long STFT windows", ["N11"]),
    ("N13", "timefreq", "frequency", "Adaptive time-frequency fusion", "Record-level gated fusion of temporal and spectral branches", ["N01", "N11"]),
    ("N14", "patch_mixer", "temporal", "Patch temporal-channel MLP", "Low-cost long-range temporal mixing", ["N01"]),
    ("N15", "dual_patch", "temporal", "Dual-scale patch mixer", "Parallel short and long patches followed by temporal mixing", ["N14"]),
    ("N16", "dilated", "temporal", "Gated dilated temporal convolution", "Explicitly expand temporal receptive field across 10-second ECG", ["N01"]),
    ("N17", "period", "temporal", "Multi-period folded temporal block", "Mix intra-period and inter-period features over fixed periods", ["N01"]),
    ("N18", "mean_std", "aggregation", "Mean and standard-deviation pooling", "Replace max pooling with global distribution statistics", ["N01"]),
    ("N19", "attention_pool", "aggregation", "Learnable temporal attention pooling", "Allow global token to attend selectively over cardiac cycles", ["N01"]),
    ("N20", "topk_pool", "aggregation", "Top-k temporal multi-instance pooling", "Test contribution of strongly activating local ECG segments", ["N01"]),
    ("N21", "softmax_pool", "aggregation", "Learnable-temperature softmax pooling", "Continuously interpolate between mean and max temporal pooling", ["N01", "N20"]),
    ("N22", "graph_timefreq", "combination", "Dynamic graph plus time-frequency", "Test complementarity of lead graph and spectral features", ["N08", "N13"]),
    ("N23", "antialias_graph", "combination", "Anti-aliasing plus dynamic graph", "Combine stabilized front-end with per-record lead graph", ["N02", "N08"]),
    ("N24", "sinc_topk", "combination", "Learnable filter bank plus top-k pool", "Combine frequency-band selection and segment selection", ["N04", "N20"]),
    ("N25", "wavelet_attention", "combination", "Wavelet details plus attention pool", "Combine multi-scale wavelet details with temporal attention", ["N05", "N19"]),
]
CONDITIONS = {r[0]: dict(id=r[0], variant=r[1], family=r[2], name=r[3], hypothesis=r[4], controls=r[5]) for r in SPECS}


def _pool(tokens):
    return torch.cat((tokens.mean(1), tokens.amax(1)), dim=-1)


class SincStem(nn.Module):
    """Bounded learnable bandpass filters, independently shared across leads."""
    def __init__(self, channels, kernel=63, stride=10):
        super().__init__()
        self.low = nn.Parameter(torch.linspace(-4, -.5, channels))
        self.width = nn.Parameter(torch.full((channels,), -2.0))
        self.stride, self.kernel = stride, kernel
        self.register_buffer("time", torch.arange(kernel).float() - (kernel - 1) / 2)
        self.register_buffer("window", torch.hamming_window(kernel, periodic=False))

    def forward(self, x):
        # Fixed 500-Hz contract; bounded away from zero and Nyquist.
        with torch.autocast(x.device.type, enabled=False):
            low = 1 + 98 * self.low.float().sigmoid()
            high = low + 1 + (249 - low - 1) * self.width.float().sigmoid()
            t = self.time.float()[None]
            a, b = low[:, None] / 500, high[:, None] / 500
            filters = (2*b*torch.sinc(2*b*t) - 2*a*torch.sinc(2*a*t)) * self.window.float()
            filters = filters / filters.square().sum(1, keepdim=True).sqrt().clamp_min(1e-6)
            return F.conv1d(x.float(), filters[:, None], stride=self.stride, padding=self.kernel//2)


class LeadGraph(nn.Module):
    def __init__(self, mode, width=64):
        super().__init__()
        self.mode = mode
        self.mix = nn.Conv2d(width, width, 1, bias=False)
        self.strength = nn.Parameter(torch.tensor(-2.0))
        if mode == "static":
            self.adjacency = nn.Parameter(torch.eye(12))
        if mode == "reliability":
            self.reliability = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, raw):
        b, m, d, n = x.shape
        if self.mode == "uniform":
            adj = x.new_full((b, m, m), 1/m)
        elif self.mode == "static":
            adj = self.adjacency.softmax(-1).unsqueeze(0).expand(b, -1, -1)
        else:
            with torch.autocast(raw.device.type, enabled=False):
                centered = raw.float() - raw.float().mean(-1, keepdim=True)
                normalized = F.normalize(centered, dim=-1, eps=1e-6)
                adj = (normalized @ normalized.transpose(1, 2) * 2).softmax(-1)
            if self.mode == "reliability":
                stats = torch.stack((raw.abs().mean(-1), raw.std(-1, unbiased=False),
                                     raw.diff(dim=-1).abs().mean(-1)), -1)
                scores = self.reliability(stats).squeeze(-1).sigmoid()
                adj = adj * scores[:, None, :]
                adj = adj / adj.sum(-1, keepdim=True).clamp_min(1e-6)
        message = torch.einsum("bij,bjdn->bidn", adj.to(x.dtype), x)
        message = self.mix(message.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        return x + self.strength.sigmoid() * message


class SpectrogramBranch(nn.Module):
    def __init__(self, multi=False):
        super().__init__()
        self.sizes = (128, 512) if multi else (256,)
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Conv2d(12, 16, 3, padding=1), nn.GELU(),
                          nn.Conv2d(16, 32, 3, stride=(2, 1), padding=1), nn.GELU()) for _ in self.sizes
        ])
        self.projection = nn.Linear(32 * len(self.sizes), 128)
        for size in self.sizes:
            self.register_buffer(f"window_{size}", torch.hann_window(size))

    def forward(self, raw):
        b, m, t = raw.shape
        values = []
        for size, encoder in zip(self.sizes, self.encoders):
            with torch.autocast(raw.device.type, enabled=False):
                spec = torch.stft(raw.float().reshape(b*m, t), n_fft=size, hop_length=40,
                                  window=getattr(self, f"window_{size}"), center=True,
                                  return_complex=True).abs().log1p()
            spec = spec.reshape(b, m, spec.shape[-2], spec.shape[-1])
            encoded = encoder(spec)
            values.append(F.adaptive_avg_pool2d(encoded, (1, 125)).squeeze(2).transpose(1, 2))
        return self.projection(torch.cat(values, -1))


class MixerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(128), nn.LayerNorm(128)
        self.temporal = nn.Sequential(nn.Linear(125, 64), nn.GELU(), nn.Dropout(.3), nn.Linear(64, 125))
        self.feature = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 128))

    def forward(self, x):
        x = x + self.temporal(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.feature(self.norm2(x))


class PatchMixer(nn.Module):
    def __init__(self, dual=False):
        super().__init__()
        sizes = (25, 100) if dual else (50,)
        self.patches = nn.ModuleList([nn.Conv1d(12, 128//len(sizes), k, stride=k) for k in sizes])
        self.blocks = nn.Sequential(*[MixerBlock() for _ in range(3)])

    def forward(self, raw):
        parts = [F.interpolate(layer(raw), size=125, mode="linear", align_corners=False) for layer in self.patches]
        return self.blocks(torch.cat(parts, 1).transpose(1, 2))


class DilatedBranch(nn.Module):
    def __init__(self, dropout=.3):
        super().__init__()
        self.stem = nn.Conv1d(12, 128, 31, stride=10, padding=15)
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv1d(128, 256, 7, padding=3*d, dilation=d, groups=128),
            nn.GLU(dim=1), nn.Conv1d(128, 128, 1), nn.Dropout(dropout)
        ) for d in (1, 2, 4, 8)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, 128) for _ in self.blocks])

    def forward(self, raw):
        x = self.stem(raw)
        for block, norm in zip(self.blocks, self.norms):
            x = x + block(F.gelu(norm(x)))
        return F.adaptive_avg_pool1d(x, 125).transpose(1, 2)


class PeriodModule(nn.Module):
    """Fixed-period factorization inspired by TimesNet, without FFT period search."""
    def __init__(self):
        super().__init__()
        self.periods = (8, 16, 32)
        self.layers = nn.ModuleList([nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, groups=128),
                                                  nn.GELU(), nn.Conv2d(128, 128, 1)) for _ in self.periods])
        self.gate = nn.Linear(128, len(self.periods))

    def forward(self, tokens):
        b, t, d = tokens.shape
        x = tokens.transpose(1, 2)
        values = []
        for period, layer in zip(self.periods, self.layers):
            padded = F.pad(x, (0, (-t) % period))
            values.append(layer(padded.reshape(b, d, -1, period)).reshape(b, d, -1)[..., :t])
        weights = self.gate(tokens.mean(1)).softmax(-1)
        mixed = sum(v * weights[:, i, None, None] for i, v in enumerate(values))
        return tokens + mixed.transpose(1, 2)


class NextECGBackbone(nn.Module):
    sequence_dim, pooled_dim = 128, 256

    def __init__(self, variant, dropout=.3):
        super().__init__()
        self.variant = variant
        self.has_core = variant not in {"stft", "multistft", "patch_mixer", "dual_patch", "dilated"}
        if self.has_core:
            self.core = ModernTCNECGBackbone(multiscale=True, dropout=dropout)
        if variant in {"derivative", "wavelet", "wavelet_attention"}:
            inputs = 2 if variant == "derivative" else 3
            self.core.stems = nn.ModuleList([nn.Conv1d(inputs, c, k, stride=10, padding=k//2)
                                             for c, k in zip((4, 4, 8), (15, 31, 63))])
        if variant in {"sinc", "sinc_topk"}:
            self.core.stems = nn.ModuleList([SincStem(16)])
        if variant in {"antialias", "antialias_graph"}:
            time = torch.arange(81).float() - 40
            kernel = (2*20/500*torch.sinc(2*20/500*time)) * torch.hamming_window(81, periodic=False)
            self.register_buffer("lowpass", (kernel/kernel.sum())[None, None])
        graph_mode = {"graph_uniform":"uniform", "graph_static":"static", "graph_dynamic":"dynamic",
                      "graph_reliability":"reliability", "graph_timefreq":"dynamic", "antialias_graph":"dynamic"}.get(variant)
        if graph_mode:
            self.graph = LeadGraph(graph_mode)
        if variant in {"stft", "multistft", "timefreq", "graph_timefreq"}:
            self.spectral = SpectrogramBranch(multi=variant == "multistft")
        if variant in {"timefreq", "graph_timefreq"}:
            self.fusion_gate = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
        if variant == "fourier_context":
            self.band_projection = nn.Sequential(nn.Linear(12*16, 128), nn.GELU(), nn.Linear(128, 128))
            self.band_strength = nn.Parameter(torch.tensor(-2.0))
        if variant in {"patch_mixer", "dual_patch"}:
            self.patch = PatchMixer(dual=variant == "dual_patch")
        if variant == "dilated":
            self.dilated = DilatedBranch(dropout=dropout)
        if variant == "period":
            self.period = PeriodModule()
        if variant in {"attention_pool", "wavelet_attention"}:
            self.time_scores = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        if variant == "softmax_pool":
            self.pool_temperature = nn.Parameter(torch.tensor(0.0))

    def _core_tokens(self, raw):
        b, m, t = raw.shape
        x = raw.reshape(b*m, 1, t)
        if self.variant in {"antialias", "antialias_graph"}:
            x = F.conv1d(x, self.lowpass.to(x), padding=40)
        if self.variant == "derivative":
            x = torch.cat((x, F.pad(x.diff(dim=-1), (1, 0))), 1)
        if self.variant in {"wavelet", "wavelet_attention"}:
            detail = []
            for scale in (2, 4):
                z = F.pad(x, (0, (-t) % scale), mode="replicate")
                z = z.reshape(b*m, 1, -1, scale)
                d = (z[..., :scale//2].mean(-1) - z[..., scale//2:].mean(-1)) * math.sqrt(scale) / 2
                detail.append(d.repeat_interleave(scale, -1)[..., :t])
            x = torch.cat((x, *detail), 1)
        x = self.core.stem_norm(torch.cat([stem(x) for stem in self.core.stems], 1))
        x = x.reshape(b, m, x.shape[1], x.shape[2])
        for i, stage in enumerate(self.core.stages):
            if i:
                _, _, d, n = x.shape
                z = x.reshape(b*m, d, n)
                if n % 2:
                    z = F.pad(z, (0, 1), mode="replicate")
                z = self.core.downsamples[i-1](z)
                x = z.reshape(b, m, z.shape[1], z.shape[2])
            x = stage(x)
        if hasattr(self, "graph"):
            x = self.graph(x, raw)
        return self.core.output_projection(x.permute(0, 3, 1, 2).flatten(2))

    def forward_features(self, waveform):
        raw = lead_waveform(waveform)
        if raw.shape[-1] != 5000:
            raise ValueError("Specialist-next requires full 5000-sample ECG records")
        if self.has_core:
            tokens = self._core_tokens(raw)
        elif hasattr(self, "spectral"):
            tokens = self.spectral(raw)
        elif hasattr(self, "patch"):
            tokens = self.patch(raw)
        else:
            tokens = self.dilated(raw)
        if self.variant in {"timefreq", "graph_timefreq"}:
            freq = self.spectral(raw)
            gate = self.fusion_gate(torch.cat((tokens.mean(1), freq.mean(1)), -1))[:, None]
            tokens = gate * tokens + (1-gate) * freq
        if self.variant == "fourier_context":
            with torch.autocast(raw.device.type, enabled=False):
                power = torch.fft.rfft(raw.float(), dim=-1).abs().square().log1p()
                bands = F.adaptive_avg_pool1d(power, 16).flatten(1)
            tokens = tokens + self.band_strength.sigmoid() * self.band_projection(bands)[:, None]
        if hasattr(self, "period"):
            tokens = self.period(tokens)
        pooled = _pool(tokens)
        if self.variant == "mean_std":
            pooled = torch.cat((tokens.mean(1), tokens.std(1, unbiased=False)), -1)
        elif hasattr(self, "time_scores"):
            weights = self.time_scores(tokens).softmax(1)
            pooled = torch.cat(((weights*tokens).sum(1), tokens.amax(1)), -1)
        elif self.variant in {"topk_pool", "sinc_topk"}:
            pooled = torch.cat((tokens.mean(1), tokens.topk(max(1, tokens.shape[1]//5), dim=1).values.mean(1)), -1)
        elif self.variant == "softmax_pool":
            temperature = .05 + F.softplus(self.pool_temperature)
            weights = (tokens / temperature).softmax(1)
            pooled = torch.cat((tokens.mean(1), (weights*tokens).sum(1)), -1)
        return tokens, pooled


def build_next_model(cfg: ModelConfig):
    """Reuse the unmodified classifier, initialization streams and tabular path."""
    if cfg.local_backbone != "next_ecg":
        return original_build_model(cfg)
    options = copy.deepcopy(cfg.local_backbone_options)
    variant = options.pop("variant")
    if options:
        raise ValueError(f"Unknown next-backbone options: {options}")
    if variant not in {x[1] for x in SPECS[2:]}:
        raise ValueError(f"Unknown specialist-next variant: {variant}")
    model = original_build_model(replace(cfg, local_backbone="msconv", local_backbone_options={}))
    model.local_branch = model._initialize("local_branch", lambda: NextECGBackbone(variant, cfg.resnet_dropout))
    return model
