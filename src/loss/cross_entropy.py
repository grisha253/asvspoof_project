import torch
from torch import nn


class CrossEntropyLoss(nn.Module):
    """
    Plain Cross-Entropy loss for the bonafide/spoof classification.

    Wang & Yamagishi ("A Comparative Study on Recent Neural Spoofing
    Countermeasures...", arXiv:2103.11326) find that for a fixed-input-size
    LCNN back end (our case), a simple sigmoid/CE objective is comparable to
    margin-based softmax (A-Softmax/AM-Softmax) -- the margin mostly helps
    attention/RNN back ends. We therefore use CE as the default loss.

    Optional class weights compensate for the strong class imbalance in the
    ASVspoof2019 LA train partition (~1 bonafide : 9 spoof).
    """

    def __init__(self, class_weights=None):
        super().__init__()
        weight = (
            torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        )
        self.loss = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, **batch):
        return {"loss": self.loss(logits, labels)}
