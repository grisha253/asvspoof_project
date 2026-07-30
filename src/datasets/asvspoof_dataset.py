import logging
from pathlib import Path

import soundfile as sf
import torch

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH

logger = logging.getLogger(__name__)


class ASVspoofDataset(BaseDataset):
    def __init__(
        self,
        protocol_path,
        data_dir,
        flac_subdir="flac",
        sample_rate=16000,
        hop_seconds=0.0081,
        n_frames=600,
        *args,
        **kwargs,
    ):
        protocol_path = self._resolve_path(protocol_path)
        data_dir = self._resolve_path(data_dir)

        self.sample_rate = sample_rate
        self.hop_length = max(1, round(hop_seconds * sample_rate))
        self.fixed_samples = n_frames * self.hop_length

        index = self._build_index(protocol_path, data_dir, flac_subdir)
        super().__init__(index, *args, **kwargs)

    @staticmethod
    def _resolve_path(path):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT_PATH / path
        return path

    @staticmethod
    def _build_index(protocol_path, data_dir, flac_subdir):
        index = []
        with open(protocol_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                _, key, _, attack_id, label = parts[:5]
                audio_path = Path(data_dir) / flac_subdir / f"{key}.flac"
                index.append(
                    {
                        "path": str(audio_path),
                        "label": 1 if label == "bonafide" else 0,
                        "key": key,
                        "attack_id": attack_id,
                    }
                )
        assert len(index) > 0, f"No entries parsed from protocol {protocol_path}"
        return index

    def load_object(self, path):
        samples, sr = sf.read(str(path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(samples.T)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            logger.warning(f"{path}: resampling {sr}Hz -> {self.sample_rate}Hz")
            waveform = torch.nn.functional.interpolate(
                waveform.unsqueeze(0),
                scale_factor=self.sample_rate / sr,
                mode="linear",
                align_corners=False,
            ).squeeze(0)
        waveform = waveform.squeeze(0)
        n = waveform.shape[0]
        if n >= self.fixed_samples:
            waveform = waveform[: self.fixed_samples]
        else:
            waveform = torch.nn.functional.pad(waveform, (0, self.fixed_samples - n))
        return waveform

    def __getitem__(self, ind):
        data_dict = self._index[ind]
        instance_data = {
            "data_object": self.load_object(data_dict["path"]),
            "labels": data_dict["label"],
            "key": data_dict["key"],
        }
        instance_data = self.preprocess_data(instance_data)
        return instance_data
