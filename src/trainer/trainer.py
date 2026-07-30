import numpy as np
import torch

from src.metrics.eer_utils import compute_eer
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()  # sum of all losses is always called loss
            self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))

        if not self.is_train:
            probs = torch.softmax(batch["logits"].detach(), dim=-1)[:, 1]
            probs = probs.cpu().numpy()
            labels = batch["labels"].detach().cpu().numpy()
            self._eval_bona_scores.extend(probs[labels == 1].tolist())
            self._eval_spoof_scores.extend(probs[labels == 0].tolist())

            self._eval_batches_done += 1
            if self._eval_batches_done % self.log_step == 0:
                self.writer.set_step(self._eval_step_base, self._eval_part)
                self.writer.add_scalar("eval_progress", self._eval_batches_done)

        return batch

    def _evaluation_epoch(self, epoch, part, dataloader):
        """
        Same as BaseTrainer._evaluation_epoch, but additionally computes
        the true EER over all scores collected on this partition and logs
        it as a scalar (key "EER") together with the other metrics.
        """
        self._eval_bona_scores = []
        self._eval_spoof_scores = []
        self._eval_batches_done = 0
        self._eval_step_base = epoch * self.epoch_len
        self._eval_part = part

        logs = super()._evaluation_epoch(epoch, part, dataloader)

        if self._eval_bona_scores and self._eval_spoof_scores:
            eer, _ = compute_eer(
                np.array(self._eval_bona_scores), np.array(self._eval_spoof_scores)
            )
            eer_percent = eer * 100
            logs["EER"] = eer_percent
            self.writer.set_step(self._eval_step_base, part)
            self.writer.add_scalar("EER", eer_percent)

        return logs

    def _log_batch(self, batch_idx, batch, mode="train"):
        # logging scheme might be different for different partitions
        if mode == "train":
            pass
        else:
            pass
