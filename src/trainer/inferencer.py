import csv

import torch
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        self.save_path = save_path

        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            self._from_pretrained(config.inferencer.get("from_pretrained"))

        self.submission_path = config.inferencer.get("submission_path")
        self._batch_predictions = []

    def run_inference(self):
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch_idx, batch, metrics, part):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None:
            for met in self.metrics["inference"]:
                metrics.update(met.name, met(**batch))

        scores = torch.softmax(batch["logits"].detach(), dim=-1)[:, 1].cpu().tolist()
        keys = batch.get("key")
        if keys is None:
            batch_size = batch["logits"].shape[0]
            current_id = batch_idx * batch_size
            keys = [str(current_id + i) for i in range(batch_size)]

        self._batch_predictions = list(zip(keys, scores))

        return batch

    def _inference_part(self, part, dataloader):
        self.is_train = False
        self.model.eval()

        if self.evaluation_metrics is not None:
            self.evaluation_metrics.reset()

        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        submission_file = None
        submission_writer = None
        if self.submission_path is not None:
            submission_file = open(
                self.save_path / part / self.submission_path, "w", newline=""
            )
            submission_writer = csv.writer(submission_file)

        total = len(dataloader)
        written = 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader, desc=part, total=total)):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )
                if submission_writer is not None:
                    submission_writer.writerows(self._batch_predictions)
                    submission_file.flush()
                    written += len(self._batch_predictions)
                if batch_idx % 50 == 0:
                    print(
                        f"{part}: batch {batch_idx}/{total}, {written} predictions",
                        flush=True,
                    )

        if submission_file is not None:
            submission_file.close()
            print(
                f"Saved {written} predictions to "
                f"{self.save_path / part / self.submission_path}",
                flush=True,
            )

        if self.evaluation_metrics is not None:
            return self.evaluation_metrics.result()
        return {}
