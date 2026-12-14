import torch
import torch.nn as nn
import torch.nn.functional as F

from shd.models.resnet1d import DropPath

# --- ConvNeXt1D ---

class ConvNeXt1DBlock(nn.Module):
    def __init__(self, dim, drop_path=0.):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=15, padding=7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input_x = x
        x = self.dwconv(x)
        x = x.transpose(1, 2) # (N, C, L) -> (N, L, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.transpose(1, 2) # (N, L, C) -> (N, C, L)
        x = input_x + self.drop_path(x)
        return x

class ConvNeXt1DBackbone(nn.Module):
    def __init__(self, input_channels=12, dims=[64, 128, 256, 512], depths=[3, 3, 9, 3], drop_path_rate=0.1):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv1d(input_channels, dims[0], kernel_size=4, stride=4),
            nn.BatchNorm1d(dims[0])
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                nn.BatchNorm1d(dims[i]),
                nn.Conv1d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[ConvNeXt1DBlock(dim=dims[i], drop_path=dp_rates[cur + j]) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.sequence_dim = dims[-1]
        self.pooled_dim = self.sequence_dim * 2

    def forward_features(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = waveform.squeeze(1).transpose(1, 2).contiguous() # (N, 12, 5000)
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        x = x.transpose(1, 2) # (N, L, C)
        x = self.norm(x)
        avg_pool = x.mean(dim=1)
        max_pool = x.max(dim=1)[0]
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return x, pooled


# --- TCN1D ---

class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCN1DBackbone(nn.Module):
    def __init__(self, input_channels=12, num_channels=[64, 128, 256, 512], kernel_size=7, dropout=0.2):
        super(TCN1DBackbone, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, num_channels[0], kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(num_channels[0]),
            nn.ReLU()
        )
        
        self.blocks = nn.ModuleList()
        in_c = num_channels[0]
        for i in range(len(num_channels)):
            out_c = num_channels[i]
            dilation_size = 2 ** i
            padding = (kernel_size - 1) * dilation_size
            self.blocks.append(
                TemporalBlock(in_c, out_c, kernel_size, stride=1, dilation=dilation_size, padding=padding, dropout=dropout)
            )
            in_c = out_c

        self.pool = nn.MaxPool1d(2, 2)
        self.sequence_dim = num_channels[-1]
        self.pooled_dim = self.sequence_dim * 2

    def forward_features(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = waveform.squeeze(1).transpose(1, 2).contiguous()
        x = self.stem(x)
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.blocks) - 1:
                x = self.pool(x)
        
        tokens = x.transpose(1, 2).contiguous()
        avg_pool = tokens.mean(dim=1)
        max_pool = tokens.max(dim=1)[0]
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return tokens, pooled


# --- Mamba1D ---

class Mamba1DBackbone(nn.Module):
    def __init__(self, input_channels=12, d_model=512, n_layers=4, dropout=0.1, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.sequence_dim = d_model
        self.pooled_dim = d_model * 2
        
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, d_model // 4, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(d_model // 4),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(d_model // 4, d_model, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(d_model),
            nn.ReLU()
        )
        
        from mamba_ssm import Mamba
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            ) for _ in range(n_layers)
        ])
            
        self.norm_f = nn.LayerNorm(d_model)

    def forward_features(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = waveform.squeeze(1).transpose(1, 2).contiguous()
        x = self.stem(x)
        x = x.transpose(1, 2).contiguous()
        
        for layer in self.layers:
            norm, mamba = layer
            x = x + mamba(norm(x))
            
        x = self.norm_f(x)
        avg_pool = x.mean(dim=1)
        max_pool = x.max(dim=1)[0]
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return x, pooled


# --- Transformer1D ---

class Transformer1DBackbone(nn.Module):
    def __init__(self, input_channels=12, d_model=512, n_layers=4, dropout=0.1):
        super().__init__()
        self.sequence_dim = d_model
        self.pooled_dim = d_model * 2
        
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, d_model // 4, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(d_model // 4),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(d_model // 4, d_model, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(d_model),
            nn.ReLU()
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model*2, dropout=dropout, batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm_f = nn.LayerNorm(d_model)

    def forward_features(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = waveform.squeeze(1).transpose(1, 2).contiguous()
        x = self.stem(x)
        x = x.transpose(1, 2).contiguous()
        
        x = self.layers(x)
        x = self.norm_f(x)
        avg_pool = x.mean(dim=1)
        max_pool = x.max(dim=1)[0]
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return x, pooled


class MambaMini(nn.Module):
    """Mamba-1D + tabular concatenation for multi-label SHD prediction.

    Input:  (waveform, tabular)
               waveform: (batch, 1, 5000, 12)
               tabular:  (batch, num_tabular)
    Output: logits (batch, num_classes)
    """

    def __init__(
        self,
        num_classes: int,
        num_tabular: int = 6,
        d_model: int = 512,
        n_layers: int = 4,
        dropout: float = 0.1,
        sample_zscore: bool = True,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.sample_zscore = sample_zscore
        self.backbone = Mamba1DBackbone(
            input_channels=12,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(self.backbone.pooled_dim + num_tabular, num_classes)

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, tabular = x_and_tabular
        if self.sample_zscore:
            x = waveform.squeeze(1).transpose(1, 2).contiguous() # (batch, 12, 5000)
            mu = x.mean(dim=(1, 2), keepdim=True)
            sigma = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            x = (x - mu) / sigma
            waveform = x.transpose(1, 2).unsqueeze(1).contiguous()
            
        _, pooled = self.backbone.forward_features(waveform)
        pooled = self.dropout(pooled)
        return self.output(torch.cat([pooled, tabular], dim=1))
