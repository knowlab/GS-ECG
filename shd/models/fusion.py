"""ECGFounder + ResNet1D dual-branch fusion model."""

from __future__ import annotations

import math
import hashlib
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from shd.models.ecgfounder import ECGFounderBackbone
from shd.models.heads import LabelQueryHead, MeanPoolClassifier, AttentionPoolHead
from shd.models.local_backbones import ConvNeXt1DBackbone, TCN1DBackbone, Mamba1DBackbone, Transformer1DBackbone
from shd.models.resnet1d import ResNet1DBackbone

NUM_TABULAR = 6
ECG_TOKEN_LEN = 20  # ECGFounder output length for 5000-sample input


class PredictionGate(nn.Module):
    """Generalist weight for scalar, label-wise, or sample/label-wise fusion."""

    def __init__(self, mode: str, dimension: int, num_labels: int, weight: float, temperature: float):
        super().__init__()
        self.mode = mode
        self.temperature = temperature
        initial_logit = math.log(weight / (1.0 - weight)) * temperature
        if mode == "logit_sample":
            self.network = nn.Sequential(nn.LayerNorm(3 * dimension), nn.Linear(3 * dimension, num_labels))
            nn.init.zeros_(self.network[-1].weight)
            nn.init.constant_(self.network[-1].bias, initial_logit)
        else:
            count = num_labels if mode == "logit_label" else 1
            self.weight_logit = nn.Parameter(torch.full((count,), initial_logit))

    def forward(self, generalist: torch.Tensor, specialist: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        if self.mode == "logit_sample":
            raw = self.network(torch.cat([generalist, specialist, tabular], dim=-1))
        else:
            raw = self.weight_logit.unsqueeze(0).expand(generalist.shape[0], -1)
        return torch.sigmoid(raw / self.temperature)


class ECGFounderDualFusion(nn.Module):
    """Unified Dual-branch ECG model for structural heart disease screening.

    Supports both legacy V1 fusion modes and advanced V2 enhancements.
    """

    def __init__(
        self,
        *,
        num_labels: int,
        branch_mode: str = "dual",
        initialization_seed: int | None = None,
        local_backbone: str = "resnet1d",
        local_backbone_options: dict | None = None,
        checkpoint=None,
        load_pretrained: bool = True,
        freeze_backbone: bool = False,
        freeze_resnet: bool = False,
        sample_zscore: bool = True,
        num_tabular: int = NUM_TABULAR,
        dropout: float = 0.1,
        resnet_filter_size: int = 16,
        resnet_dropout: float = 0.3,
        fusion_dim: int = 512,
        # V1 Fusion Mode
        fusion_mode: str = "v2",  # Default to V2 unified logic
        # V2 Downsample Mode
        downsample_mode: str = "avg_pool",
        # V2 Gate Mode
        gate_mode: str = "gated_sum",
        use_full_res_fusion: bool = False,
        use_tabular_token: bool = True,
        use_global_token: bool = True,
        branch_heads: bool = False,
        prediction_fusion: str = "feature",
        fusion_weight: float = 0.5,
        gate_init_weight: float | None = None,
        gate_temperature: float = 1.0,
        post_fusion_transformer_layers: int = 0,
        post_fusion_nheads: int = 8,
        classifier_type: str = "mean_pool",  # "mean_pool", "attn_pool", "label_query", "linear"
        label_query_layers: int = 1,
        use_pos_encoding: bool = False,
        use_se: bool = True,
        drop_path_prob: float = 0.1,
        msd_num: int = 5,
        ecg_branch_dropout: float = 0.0,
        local_branch_dropout: float = 0.0,
        nheads: int = 8, # V2 default nheads
    ):
        super().__init__()
        if branch_mode not in {"generalist", "specialist", "dual"}:
            raise ValueError(f"Unknown branch_mode: {branch_mode!r}")
        if branch_mode != "dual" and (fusion_mode != "v2" or use_full_res_fusion or downsample_mode not in {"avg_pool", "max_pool"}):
            raise ValueError("Matched single branches require V2 pooling fusion")
        self.branch_mode = branch_mode
        self.initialization_seed = initialization_seed
        self.component_initialization_seeds = {}
        if prediction_fusion not in {"feature", "logit_fixed", "logit_scalar", "logit_label", "logit_sample"}:
            raise ValueError(f"Unknown prediction_fusion: {prediction_fusion!r}")
        if not 0.0 <= fusion_weight <= 1.0:
            raise ValueError("fusion_weight must be in [0, 1]")
        if gate_init_weight is not None and not 0.0 < gate_init_weight < 1.0:
            raise ValueError("gate_init_weight must be strictly between 0 and 1")
        if not math.isfinite(gate_temperature) or gate_temperature <= 0:
            raise ValueError("gate_temperature must be finite and positive")
        if prediction_fusion not in {"feature", "logit_fixed"} and not 0.0 < fusion_weight < 1.0:
            raise ValueError("Learned prediction fusion requires fusion_weight strictly between 0 and 1")
        if branch_heads and (branch_mode != "dual" or not use_tabular_token):
            raise ValueError("Independent branch heads require both branches and the tabular token")
        if branch_heads and (fusion_mode != "v2" or downsample_mode not in {"avg_pool", "max_pool"}):
            raise ValueError("Independent branch heads require V2 average/max pooling")
        if branch_heads and classifier_type not in {"linear", "mean_pool"}:
            raise ValueError("Independent branch heads currently require the matched mean-pool classifier")
        if prediction_fusion != "feature" and not branch_heads:
            raise ValueError("Prediction-level fusion requires branch_heads=True")
        self.branch_heads = bool(branch_heads)
        self.prediction_fusion = prediction_fusion
        self.fusion_weight = float(fusion_weight)
        self.gate_init_weight = gate_init_weight
        self.gate_temperature = float(gate_temperature)
        
        # Backwards compatibility for classifier_type
        if classifier_type == "linear":
            classifier_type = "mean_pool"
            
        # Ensure modes are valid
        _valid_v1 = {"gated_sum", "concat_project", "cross_attn", "bi_cross_attn", "film", "bilinear_gated", "v2"}
        if fusion_mode not in _valid_v1:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode!r}")

        self.sample_zscore = sample_zscore
        self.num_labels = num_labels
        self.fusion_mode = fusion_mode
        self.downsample_mode = downsample_mode
        self.gate_mode = gate_mode
        self.use_full_res_fusion = use_full_res_fusion
        self.use_tabular_token = use_tabular_token
        self.use_global_token = use_global_token
        self.post_fusion_transformer_layers = post_fusion_transformer_layers
        self.ecg_branch_dropout = float(ecg_branch_dropout)
        self.local_branch_dropout = float(local_branch_dropout)
        self.num_tabular = int(num_tabular)

        # ==== Backbones ====
        self.ecgfounder = (
            self._initialize(
                "ecgfounder",
                lambda: ECGFounderBackbone(
                    checkpoint=checkpoint, freeze=freeze_backbone, load_pretrained=load_pretrained
                ),
            )
            if branch_mode != "specialist" else None
        )
        
        if branch_mode == "generalist":
            self.local_branch = None
        elif local_backbone == "resnet1d":
            self.local_branch = self._initialize("local_branch", lambda: ResNet1DBackbone(
                filter_size=resnet_filter_size, 
                dropout=resnet_dropout,
                use_se=use_se,
                drop_path_prob=drop_path_prob,
            ))
        elif local_backbone == "convnext1d":
            self.local_branch = ConvNeXt1DBackbone(drop_path_rate=drop_path_prob)
        elif local_backbone == "tcn1d":
            self.local_branch = TCN1DBackbone(dropout=resnet_dropout)
        elif local_backbone == "mamba1d":
            self.local_branch = Mamba1DBackbone(dropout=resnet_dropout)
        elif local_backbone == "transformer1d":
            self.local_branch = Transformer1DBackbone(dropout=resnet_dropout)
        elif local_backbone in {"moderntcn_ecg", "msconv"}:
            from shd.models.specialist_backbones import ModernTCNECGBackbone
            self.local_branch = self._initialize("local_branch", lambda: ModernTCNECGBackbone(
                multiscale=local_backbone == "msconv", dropout=resnet_dropout,
                **(local_backbone_options or {}),
            ))
        elif local_backbone == "medformer_ecg":
            from shd.models.medformer import MedformerECGBackbone
            self.local_branch = self._initialize("local_branch", lambda: MedformerECGBackbone(
                dropout=resnet_dropout, **(local_backbone_options or {}),
            ))
        else:
            raise ValueError(f"Unknown local_backbone: {local_backbone}")

        if freeze_resnet and self.local_branch is not None:
            for p in self.local_branch.parameters():
                p.requires_grad = False

        # ==== Projections ====
        self.ecg_proj = self.resnet_proj = None
        if self.ecgfounder is not None:
            ecgf_dim = self.ecgfounder.feature_dim
            self.ecg_proj = self._initialize("ecg_proj", lambda: nn.Sequential(nn.LayerNorm(ecgf_dim), nn.Linear(ecgf_dim, fusion_dim)))
        if self.local_branch is not None:
            local_dim = self.local_branch.sequence_dim
            self.resnet_proj = self._initialize("resnet_proj", lambda: nn.Sequential(nn.LayerNorm(local_dim), nn.Linear(local_dim, fusion_dim)))

        # Prediction fusion has no unused feature-fusion head or global path.
        if self.prediction_fusion != "feature":
            self.fusion_norm = self.global_proj = self.head = None
            self.post_fusion_transformer = None
            self.tabular_proj = self._initialize("tabular_proj", lambda: nn.Sequential(
                nn.LayerNorm(self.num_tabular), nn.Linear(self.num_tabular, fusion_dim),
                nn.GELU(), nn.Dropout(dropout),
            ))
            self._initialize_branch_heads(fusion_dim, dropout, msd_num)
            self.prediction_gate = (
                self._initialize("prediction_gate", lambda: PredictionGate(
                    self.prediction_fusion, fusion_dim, num_labels, self.fusion_weight, self.gate_temperature,
                )) if self.prediction_fusion != "logit_fixed" else None
            )
            return

        # ==================================================================== #
        #  Fusion Modules
        # ==================================================================== #
        # --- V1 Legacy Modules ---
        if self.fusion_mode in {"cross_attn", "bi_cross_attn"}:
            self.cross_attn_fuse = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=8, dropout=dropout, batch_first=True)
            self.cross_attn_norm = nn.LayerNorm(fusion_dim)
        if self.fusion_mode == "bi_cross_attn":
            self.cross_attn_fuse2 = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=8, dropout=dropout, batch_first=True)
            self.cross_attn_norm2 = nn.LayerNorm(fusion_dim)
        if self.fusion_mode == "film":
            self.film_gamma = nn.Sequential(nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, fusion_dim))
            self.film_beta = nn.Sequential(nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, fusion_dim))
        if self.fusion_mode == "bilinear_gated":
            self.bilinear_proj = nn.Sequential(nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, fusion_dim), nn.GELU(), nn.Dropout(dropout))
        if self.fusion_mode == "gated_sum":
            self.gate = nn.Sequential(nn.LayerNorm(3 * fusion_dim), nn.Linear(3 * fusion_dim, fusion_dim), nn.Sigmoid())
        if self.fusion_mode == "concat_project":
            self.concat_proj = nn.Sequential(nn.LayerNorm(2 * fusion_dim), nn.Linear(2 * fusion_dim, fusion_dim), nn.GELU(), nn.Dropout(dropout))

        # --- V2 Modules ---
        if branch_mode == "dual" and self.fusion_mode == "v2" and not use_full_res_fusion:
            if downsample_mode == "strided_conv":
                self.strided_conv = nn.Conv1d(fusion_dim, fusion_dim, kernel_size=4, stride=4)
                self.strided_norm = nn.LayerNorm(fusion_dim)
                self.strided_act = nn.GELU()
            if downsample_mode == "attn_pool_down":
                self.down_queries = nn.Parameter(torch.randn(1, ECG_TOKEN_LEN, fusion_dim) * 0.02)
                self.down_attn = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=nheads, dropout=dropout, batch_first=True)
                self.down_norm = nn.LayerNorm(fusion_dim)
            if gate_mode == "gated_sum":
                self.gate = self._initialize("gate", lambda: nn.Sequential(nn.LayerNorm(3 * fusion_dim), nn.Linear(3 * fusion_dim, fusion_dim), nn.Sigmoid()))
            elif gate_mode == "dual_gate":
                self.gate_ecg = nn.Sequential(nn.LayerNorm(3 * fusion_dim), nn.Linear(3 * fusion_dim, fusion_dim), nn.Sigmoid())
                self.gate_res = nn.Sequential(nn.LayerNorm(3 * fusion_dim), nn.Linear(3 * fusion_dim, fusion_dim), nn.Sigmoid())
            elif gate_mode == "concat_project":
                self.concat_proj = nn.Sequential(nn.LayerNorm(2 * fusion_dim), nn.Linear(2 * fusion_dim, fusion_dim), nn.GELU(), nn.Dropout(dropout))

        if self.fusion_mode == "v2" and use_full_res_fusion:
            self.fullres_cross_attn = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=nheads, dropout=dropout, batch_first=True)
            self.fullres_norm = nn.LayerNorm(fusion_dim)
            if gate_mode == "dual_gate":
                self.fullres_gate1 = nn.Sequential(nn.LayerNorm(2 * fusion_dim), nn.Linear(2 * fusion_dim, fusion_dim), nn.Sigmoid())
                self.fullres_gate2 = nn.Sequential(nn.LayerNorm(2 * fusion_dim), nn.Linear(2 * fusion_dim, fusion_dim), nn.Sigmoid())

        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.fusion_dropout = nn.Dropout(dropout)
        
        # ==== Global & Tabular tokens ====
        global_input_dim = fusion_dim + self.num_tabular
        if self.local_branch is not None:
            global_input_dim += self.local_branch.pooled_dim
        self.global_proj = self._initialize("global_proj", lambda: nn.Sequential(
            nn.LayerNorm(global_input_dim),
            nn.Linear(global_input_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ))
        self.tabular_proj = self._initialize("tabular_proj", lambda: nn.Sequential(
            nn.LayerNorm(self.num_tabular),
            nn.Linear(self.num_tabular, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ))
        
        # Optional post-fusion Transformer encoder layers
        if post_fusion_transformer_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=fusion_dim, nhead=post_fusion_nheads, dim_feedforward=fusion_dim * 4,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.post_fusion_transformer = nn.TransformerEncoder(encoder_layer, num_layers=post_fusion_transformer_layers)
        else:
            self.post_fusion_transformer = None

        # ==== Classifier Head ====
        if classifier_type == "attn_pool":
            self.head = AttentionPoolHead(input_dim=fusion_dim, num_labels=num_labels, nheads=nheads, dropout=dropout, msd_num=msd_num)
        elif classifier_type == "label_query":
            self.head = self._initialize("head", lambda: LabelQueryHead(
                input_dim=fusion_dim, num_labels=num_labels, nheads=nheads, dropout=dropout, 
                msd_num=msd_num, num_layers=label_query_layers, use_pos_encoding=use_pos_encoding
            ))
        else:
            self.head = self._initialize("head", lambda: MeanPoolClassifier(fusion_dim, num_labels, dropout=dropout, msd_num=msd_num))

        if gate_init_weight is not None:
            for name in ("gate", "gate_ecg", "gate_res"):
                gate = getattr(self, name, None)
                if gate is not None:
                    nn.init.zeros_(gate[-2].weight)
                    nn.init.constant_(gate[-2].bias, math.log(gate_init_weight / (1.0 - gate_init_weight)) * self.gate_temperature)
        if self.branch_heads:
            self._initialize_branch_heads(fusion_dim, dropout, msd_num)

    def _initialize_branch_heads(self, dimension: int, dropout: float, msd_num: int) -> None:
        """Each head sees only its own temporal features and six tabular inputs."""
        self.generalist_norm = self._initialize("generalist_norm", lambda: nn.LayerNorm(dimension))
        self.specialist_norm = self._initialize("specialist_norm", lambda: nn.LayerNorm(dimension))
        self.branch_head_dropout = nn.Dropout(dropout)
        self.generalist_head = self._initialize("generalist_head", lambda: MeanPoolClassifier(
            dimension, self.num_labels, dropout=dropout, msd_num=msd_num,
        ))
        self.specialist_head = self._initialize("specialist_head", lambda: MeanPoolClassifier(
            dimension, self.num_labels, dropout=dropout, msd_num=msd_num,
        ))

    @staticmethod
    def _gate_summary(gate: torch.Tensor) -> dict[str, torch.Tensor]:
        flat = gate.detach().float().flatten(start_dim=1)
        return {
            # Keep this existing field differentiable for the legacy gate loss.
            "fusion_gate_mean": gate.flatten(start_dim=1).mean(dim=1),
            "fusion_gate_std": flat.std(dim=1, unbiased=False),
            "fusion_gate_low_fraction": (flat < 0.05).float().mean(dim=1),
            "fusion_gate_high_fraction": (flat > 0.95).float().mean(dim=1),
        }

    def _temperature_gate(self, module: nn.Sequential, inputs: torch.Tensor) -> torch.Tensor:
        # Preserve the historical computation exactly at the default temperature.
        return module(inputs) if self.gate_temperature == 1.0 else torch.sigmoid(module[:-1](inputs) / self.gate_temperature)

    def _branch_predictions(self, ecg_t: torch.Tensor, res_t_raw: torch.Tensor, tabular_token: torch.Tensor):
        res_t = self._downsample_resnet(res_t_raw, ecg_t.shape[1])
        generalist_tokens = torch.cat([self.branch_head_dropout(self.generalist_norm(ecg_t)), tabular_token], dim=1)
        specialist_tokens = torch.cat([self.branch_head_dropout(self.specialist_norm(res_t)), tabular_token], dim=1)
        generalist_logits, _ = self.generalist_head(generalist_tokens)
        specialist_logits, _ = self.specialist_head(specialist_tokens)
        return generalist_logits, specialist_logits, ecg_t.mean(dim=1), res_t.mean(dim=1)

    def _initialize(self, name: str, factory):
        """Match shared-module initialization without depending on branch order."""
        if self.initialization_seed is None:
            return factory()
        seed = int.from_bytes(hashlib.sha256(f"{self.initialization_seed}:{name}".encode()).digest()[:8], "little") % (2**63 - 1)
        self.component_initialization_seeds[name] = seed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return factory()

    # ------------------------------------------------------------------ #
    #  Downsampling
    # ------------------------------------------------------------------ #
    def _downsample_resnet(self, res_t_raw: torch.Tensor, target_len: int) -> torch.Tensor:
        if self.downsample_mode == "avg_pool":
            return F.adaptive_avg_pool1d(res_t_raw.transpose(1, 2), target_len).transpose(1, 2)
        if self.downsample_mode == "max_pool":
            return F.adaptive_max_pool1d(res_t_raw.transpose(1, 2), target_len).transpose(1, 2)
        if self.downsample_mode == "strided_conv":
            x = res_t_raw.transpose(1, 2)
            x = self.strided_conv(x)
            if x.shape[2] != target_len:
                x = F.adaptive_avg_pool1d(x, target_len)
            x = x.transpose(1, 2)
            return self.strided_act(self.strided_norm(x))
        if self.downsample_mode == "attn_pool_down":
            B = res_t_raw.shape[0]
            queries = self.down_queries[:, :target_len, :].expand(B, -1, -1)
            attended, _ = self.down_attn(query=queries, key=res_t_raw, value=res_t_raw, need_weights=False)
            return self.down_norm(queries + attended)
        raise ValueError(f"Unknown downsample_mode: {self.downsample_mode!r}")

    # ------------------------------------------------------------------ #
    #  Gating / Fusion
    # ------------------------------------------------------------------ #
    def _fuse_gate(self, ecg_t: torch.Tensor, res_t: torch.Tensor) -> tuple[torch.Tensor, dict]:
        info: dict[str, Any] = {}
        if self.gate_mode == "gated_sum":
            cat = torch.cat([ecg_t, res_t, (ecg_t - res_t).abs()], dim=-1)
            gate = self._temperature_gate(self.gate, cat)
            fused = gate * ecg_t + (1.0 - gate) * res_t
            info.update(self._gate_summary(gate))
        elif self.gate_mode == "dual_gate":
            cat = torch.cat([ecg_t, res_t, (ecg_t - res_t).abs()], dim=-1)
            g_e = self._temperature_gate(self.gate_ecg, cat)
            g_r = self._temperature_gate(self.gate_res, cat)
            fused = g_e * ecg_t + g_r * res_t
            info["gate_ecg_mean"] = g_e.mean(dim=(1, 2))
            info["gate_res_mean"] = g_r.mean(dim=(1, 2))
            info.update(self._gate_summary(g_e / (g_e + g_r).clamp_min(1e-8)))
        elif self.gate_mode == "fixed_sum":
            fused = self.fusion_weight * ecg_t + (1.0 - self.fusion_weight) * res_t
            info.update(self._gate_summary(ecg_t.new_full((ecg_t.shape[0], 1), self.fusion_weight)))
        elif self.gate_mode == "concat_project":
            fused = self.concat_proj(torch.cat([ecg_t, res_t], dim=-1))
        elif self.gate_mode == "simple_add":
            fused = ecg_t + res_t
        else:
            raise ValueError(f"Unknown gate_mode: {self.gate_mode!r}")
        return self.fusion_norm(fused), info

    def _fullres_fuse(self, ecg_t: torch.Tensor, res_t_raw: torch.Tensor) -> tuple[torch.Tensor, dict]:
        info: dict[str, Any] = {}
        attended, attn_w = self.fullres_cross_attn(query=ecg_t, key=res_t_raw, value=res_t_raw, need_weights=True)
        if self.gate_mode == "dual_gate":
            cat = torch.cat([ecg_t, attended], dim=-1)
            g1 = self.fullres_gate1(cat)
            g2 = self.fullres_gate2(cat)
            fused = g1 * ecg_t + g2 * attended
            info["fullres_gate1_mean"] = g1.mean(dim=(1, 2))
            info["fullres_gate2_mean"] = g2.mean(dim=(1, 2))
        else:
            fused = ecg_t + attended
        fused = self.fullres_norm(fused)
        info["fullres_attn_weights"] = attn_w.detach()
        return fused, info

    def _v1_fuse(self, ecg_t: torch.Tensor, res_t_raw: torch.Tensor) -> tuple[torch.Tensor, dict]:
        if self.fusion_mode == "cross_attn":
            attended, _ = self.cross_attn_fuse(query=ecg_t, key=res_t_raw, value=res_t_raw, need_weights=False)
            return self.fusion_norm(self.cross_attn_norm(ecg_t + attended)), {}
        if self.fusion_mode == "bi_cross_attn":
            attended_ecg, _ = self.cross_attn_fuse(query=ecg_t, key=res_t_raw, value=res_t_raw, need_weights=False)
            attended_res, _ = self.cross_attn_fuse2(query=res_t_raw, key=ecg_t, value=ecg_t, need_weights=False)
            attended_res_pooled = F.adaptive_avg_pool1d(attended_res.transpose(1, 2), ecg_t.shape[1]).transpose(1, 2)
            fused = self.cross_attn_norm(ecg_t + attended_ecg) + self.cross_attn_norm2(attended_res_pooled)
            return self.fusion_norm(fused), {}

        res_t = F.adaptive_avg_pool1d(res_t_raw.transpose(1, 2), ecg_t.shape[1]).transpose(1, 2)
        if self.fusion_mode == "concat_project":
            return self.fusion_norm(self.concat_proj(torch.cat([ecg_t, res_t], dim=-1))), {}
        if self.fusion_mode == "film":
            gamma = self.film_gamma(res_t)
            beta = self.film_beta(res_t)
            fused = ecg_t * gamma + beta
            return self.fusion_norm(fused), {}
        if self.fusion_mode == "bilinear_gated":
            fused = ecg_t * self.bilinear_proj(res_t)
            return self.fusion_norm(fused), {}
        if self.fusion_mode == "gated_sum":
            cat = torch.cat([ecg_t, res_t, (ecg_t - res_t).abs()], dim=-1)
            gate = self._temperature_gate(self.gate, cat)
            fused = gate * ecg_t + (1.0 - gate) * res_t
            return self.fusion_norm(fused), self._gate_summary(gate)
        raise ValueError(f"Unknown V1 fusion mode {self.fusion_mode}")

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #
    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> dict[str, Any]:
        waveform, tabular = x_and_tabular

        # ---- ECGFounder branch ----
        ecg_seq = ecg_t = None
        if self.ecgfounder is not None:
            ecg_x = waveform.squeeze(1).transpose(1, 2).contiguous()
            if self.sample_zscore:
                mu = ecg_x.mean(dim=(1, 2), keepdim=True)
                sigma = ecg_x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                ecg_x = (ecg_x - mu) / sigma
            ecg_seq = self.ecgfounder.forward_sequence(ecg_x)
            ecg_t = self.ecg_proj(ecg_seq)  # (B, 20, fusion_dim)

        # ---- Local branch ----
        res_pooled = res_t_raw = None
        if self.local_branch is not None:
            local_x = waveform
            if self.branch_mode == "specialist" and self.sample_zscore:
                mu = local_x.mean(dim=(1, 2, 3), keepdim=True)
                sigma = local_x.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
                local_x = (local_x - mu) / sigma
            res_seq, res_pooled = self.local_branch.forward_features(local_x)
            res_t_raw = self.resnet_proj(res_seq)  # (B, L, fusion_dim)

        branch_outputs = {}
        branch_tabular_token = None
        if self.branch_heads:
            branch_tabular_token = self.tabular_proj(tabular).unsqueeze(1)
            generalist_logits, specialist_logits, generalist_pooled, specialist_pooled = self._branch_predictions(
                ecg_t, res_t_raw, branch_tabular_token,
            )
            branch_outputs = {"generalist_logits": generalist_logits, "specialist_logits": specialist_logits}

        ecg_keep = local_keep = None
        if self.branch_mode == "dual" and self.training and (self.ecg_branch_dropout > 0 or self.local_branch_dropout > 0):
            batch_size = ecg_t.shape[0]
            device = ecg_t.device
            ecg_keep = torch.ones(batch_size, 1, 1, device=device, dtype=ecg_t.dtype)
            local_keep = torch.ones(batch_size, 1, 1, device=device, dtype=res_t_raw.dtype)
            if self.ecg_branch_dropout > 0:
                ecg_keep = (torch.rand(batch_size, 1, 1, device=device) >= self.ecg_branch_dropout).to(ecg_t.dtype)
            if self.local_branch_dropout > 0:
                local_keep = (torch.rand(batch_size, 1, 1, device=device) >= self.local_branch_dropout).to(res_t_raw.dtype)
            both_dropped = (ecg_keep == 0) & (local_keep == 0)
            if both_dropped.any():
                ecg_keep = torch.where(both_dropped, torch.ones_like(ecg_keep), ecg_keep)
            ecg_t = ecg_t * ecg_keep
            res_t_raw = res_t_raw * local_keep
            res_pooled = res_pooled * local_keep.squeeze(-1)

        if self.prediction_fusion != "feature":
            if self.prediction_gate is None:
                alpha = generalist_logits.new_full((generalist_logits.shape[0], 1), self.fusion_weight)
            else:
                alpha = self.prediction_gate(generalist_pooled, specialist_pooled, branch_tabular_token.squeeze(1))
            # Auxiliary heads retain complete branch inputs; branch dropout only
            # removes a branch from final prediction fusion and renormalizes it.
            if ecg_keep is not None:
                weighted_generalist = alpha * ecg_keep.squeeze(-1)
                weighted_specialist = (1.0 - alpha) * local_keep.squeeze(-1)
                denominator = weighted_generalist + weighted_specialist
                # A fixed endpoint alpha may weight only the dropped branch.
                # In that case use whichever branch remains available.
                fallback = ecg_keep.squeeze(-1) / (ecg_keep + local_keep).squeeze(-1).clamp_min(1.0)
                alpha = torch.where(denominator > 0, weighted_generalist / denominator.clamp_min(1e-8), fallback)
            logits = alpha * generalist_logits + (1.0 - alpha) * specialist_logits
            return {
                "logits": logits,
                "fusion_logits": logits,
                **branch_outputs,
                "aux": {
                    **self._gate_summary(alpha),
                    "prediction_gate_weights": alpha.expand_as(generalist_logits).detach(),
                    "ecgfounder_sequence_features": ecg_seq,
                    "resnet_pooled_features": res_pooled,
                    "tabular_token": branch_tabular_token.squeeze(1),
                },
            }

        # ---- Fusion ----
        fuse_info = {}
        if self.branch_mode == "generalist":
            fused = self.fusion_norm(ecg_t)
        elif self.branch_mode == "specialist":
            fused = self.fusion_norm(self._downsample_resnet(res_t_raw, ECG_TOKEN_LEN))
        elif self.fusion_mode == "v2":
            if self.use_full_res_fusion:
                fused, fuse_info = self._fullres_fuse(ecg_t, res_t_raw)
            else:
                res_t = self._downsample_resnet(res_t_raw, ecg_t.shape[1])
                fused, fuse_info = self._fuse_gate(ecg_t, res_t)
        else:
            fused, fuse_info = self._v1_fuse(ecg_t, res_t_raw)

        fused = self.fusion_dropout(fused)
        
        if self.post_fusion_transformer is not None:
            fused = self.post_fusion_transformer(fused)

        # ---- Assemble sequence for head ----
        head_tokens = [fused]
        global_token = tabular_token = None

        if self.use_global_token:
            global_inputs = [fused.mean(dim=1)]
            if res_pooled is not None:
                global_inputs.append(res_pooled)
            global_inputs.append(tabular)
            global_token = self.global_proj(torch.cat(global_inputs, dim=-1)).unsqueeze(1)
            head_tokens.append(global_token)

        if self.use_tabular_token:
            tabular_token = branch_tabular_token if branch_tabular_token is not None else self.tabular_proj(tabular).unsqueeze(1)
            head_tokens.append(tabular_token)

        sequence = torch.cat(head_tokens, dim=1)

        # ---- Classifier head ----
        logits, aux = self.head(sequence)

        aux = {
            **aux,
            **fuse_info,
            "sequence_features": sequence,
            "fusion_temporal_features": fused,
            "ecgfounder_sequence_features": ecg_seq,
            "resnet_pooled_features": res_pooled,
        }
        if global_token is not None:
            aux["global_fusion_token"] = global_token.squeeze(1)
        if tabular_token is not None:
            aux["tabular_token"] = tabular_token.squeeze(1)

        result = {"logits": logits, "aux": aux}
        if self.branch_heads:
            result.update(branch_outputs)
            result["fusion_logits"] = logits
        return result
