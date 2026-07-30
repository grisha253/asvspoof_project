import torch
from torch import nn


class MFM(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        left, right = torch.chunk(x, 2, dim=self.dim)
        return torch.maximum(left, right)


class ConvMFM(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding
        )
        self.mfm = MFM(dim=1)

    def forward(self, x):
        return self.mfm(self.conv(x))


class LCNNModel(nn.Module):
    def __init__(
        self, n_freq=863, n_frames=600, n_class=2, dropout=0.75, hop_length=130
    ):
        super().__init__()

        self.n_fft = (n_freq - 1) * 2
        self.hop_length = hop_length
        self.n_frames = n_frames
        self.register_buffer("window", torch.blackman_window(self.n_fft))

        self.features = nn.Sequential(
            ConvMFM(1, 64, kernel_size=5),
            nn.MaxPool2d(2, 2),
            ConvMFM(32, 64, kernel_size=1),
            nn.BatchNorm2d(32),
            ConvMFM(32, 96, kernel_size=3),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(48),
            ConvMFM(48, 96, kernel_size=1),
            nn.BatchNorm2d(48),
            ConvMFM(48, 128, kernel_size=3),
            nn.MaxPool2d(2, 2),
            ConvMFM(64, 128, kernel_size=1),
            nn.BatchNorm2d(64),
            ConvMFM(64, 64, kernel_size=3),
            nn.BatchNorm2d(32),
            ConvMFM(32, 64, kernel_size=1),
            nn.BatchNorm2d(32),
            ConvMFM(32, 64, kernel_size=3),
            nn.MaxPool2d(2, 2),
        )

        flat_freq = n_freq // 16
        flat_frames = n_frames // 16
        flat_dim = 32 * flat_freq * flat_frames

        self.fc1 = nn.Linear(flat_dim, 160)
        self.mfm_fc = MFM(dim=1)
        self.dropout = nn.Dropout(dropout)
        self.bn_fc = nn.BatchNorm1d(80)
        self.fc2 = nn.Linear(80, n_class)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def compute_spectrogram(self, waveform):
        spec = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            return_complex=True,
        )
        log_power = torch.log(spec.abs().pow(2) + 1e-8)
        n_time = log_power.shape[-1]
        if n_time >= self.n_frames:
            log_power = log_power[..., : self.n_frames]
        else:
            log_power = torch.nn.functional.pad(log_power, (0, self.n_frames - n_time))
        return log_power.unsqueeze(1)

    def forward(self, data_object, **batch):
        x = self.compute_spectrogram(data_object)
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        x = self.mfm_fc(self.fc1(x))
        x = self.dropout(x)
        x = self.bn_fc(x)
        logits = self.fc2(x)
        return {"logits": logits}

    def __str__(self):
        all_parameters = sum(p.numel() for p in self.parameters())
        trainable_parameters = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        result_info = super().__str__()
        result_info += f"\nAll parameters: {all_parameters}"
        result_info += f"\nTrainable parameters: {trainable_parameters}"
        return result_info
