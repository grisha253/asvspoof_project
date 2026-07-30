"""Build the WandB Report that accompanies the submission.

The assignment asks for the training logs to be attached as a WandB Report rather
than as a bare link to a run, so the report is assembled programmatically and can
be regenerated after a new run:

    python scripts/make_wandb_report.py --run-name lcnn-gpu-3

Saving prints the report URL, which then goes into README.md and REPORT.md.
Re-running creates a second report rather than replacing the first, so pass
`--update <url>` to rewrite an existing one in place and keep its URL valid.
"""

import argparse

import wandb
import wandb_workspaces.reports.v2 as wr

ENTITY = "goodb5464-hse-university"
PROJECT = "asvspoof2019-lcnn"
RUN_NAME = "lcnn-gpu-3"

# One grid row is 24 columns wide, so w=12 puts two panels side by side.
HALF = dict(w=12, h=8)


def panel_grid(runset, panels):
    """Lay panels out two per row, in the order given."""
    placed = []
    for index, panel in enumerate(panels):
        panel.layout = wr.Layout(x=12 * (index % 2), y=8 * (index // 2), **HALF)
        placed.append(panel)
    return wr.PanelGrid(runsets=[runset], panels=placed)


def build_blocks(entity, project, run_name):
    reported = wr.Runset(
        entity=entity,
        project=project,
        name=f"Reported run ({run_name})",
        filters=f"Name == '{run_name}'",
    )
    every_run = wr.Runset(entity=entity, project=project, name="All runs")

    return [
        wr.MarkdownBlock(
            "Training logs for the LightCNN countermeasure that reaches 7.94% EER on the "
            "evaluation partition of ASVspoof2019 LA. `REPORT.md` in the project repository "
            "covers the architecture, the experimental setup and how the number compares to "
            "the literature. What is here is the training history it rests on.\n\n"
            f"Every panel below is filtered to the reported run, `{run_name}`."
        ),
        wr.H1("Setup"),
        wr.MarkdownBlock(
            "| Setting | Value |\n"
            "| --- | --- |\n"
            "| front-end | log-power STFT, 863 bins, hop 130, Blackman window, 600 frames |\n"
            "| model | LightCNN with MFM activations, 10 198 818 parameters |\n"
            "| loss | cross-entropy weighted 1.0 / 8.84 for spoof / bonafide |\n"
            "| optimiser | Adam, lr 3e-4, batch size 16 |\n"
            "| schedule | 6 epochs of 1586 iterations (one full pass over train per epoch) |\n"
            "| model selection | lowest development EER |\n"
            "| hardware | one RTX 4080, about 0.205 s per iteration |\n"
        ),
        wr.H1("Losses on train and dev"),
        wr.MarkdownBlock(
            "The training curve is the mean loss over each 50-iteration logging window. The "
            "development curve is a full pass over all 24 844 dev utterances after every "
            "epoch. Both use a logarithmic y-axis, because both fall by three orders of "
            "magnitude.\n\n"
            "Development loss sits at or below training loss for the whole run, which looks "
            "wrong until you account for dropout. At 0.75 it is active during training and "
            "disabled at evaluation, so the training figure is measured on a heavily "
            "perturbed network and the development figure is not."
        ),
        panel_grid(
            reported,
            [
                wr.LinePlot(
                    title="Training loss",
                    x="_step",
                    y=["loss_train"],
                    title_x="iteration",
                    title_y="cross-entropy",
                    log_y=True,
                ),
                wr.LinePlot(
                    title="Development loss",
                    x="_step",
                    y=["loss_dev"],
                    title_x="iteration",
                    title_y="cross-entropy",
                    log_y=True,
                ),
            ],
        ),
        wr.H1("Metrics on dev"),
        wr.MarkdownBlock(
            "EER cannot be averaged over batches, because the threshold has to be found over "
            "a whole partition at once. Scores accumulate across the evaluation epoch and the "
            "metric is computed once, at the end of the pass.\n\n"
            "It falls from 0.55% after the first epoch to 0.0067% at epoch 5, which is the "
            "checkpoint that was submitted. What happens after epoch 2 is noise rather than "
            "progress: with 22 296 spoof trials in dev, one misordered utterance shifts the "
            "EER by about 0.0045 percentage points, and that is the size of the differences "
            "being compared."
        ),
        panel_grid(
            reported,
            [
                wr.LinePlot(
                    title="Development EER, %",
                    x="_step",
                    y=["EER_dev"],
                    title_x="iteration",
                    title_y="EER, %",
                    log_y=True,
                ),
                wr.LinePlot(
                    title="Accuracy on train and dev",
                    x="_step",
                    y=["Accuracy_train", "Accuracy_dev"],
                    title_x="iteration",
                    title_y="accuracy",
                ),
            ],
        ),
        wr.H1("Optimisation diagnostics"),
        wr.MarkdownBlock(
            "StepLR was set to halve the learning rate every 15 860 iterations, so in a run "
            "of 9516 it never fired and the rate held at 3e-4 from start to finish. The "
            "gradient norm falls by three orders of magnitude alongside the loss and never "
            "diverges."
        ),
        panel_grid(
            reported,
            [
                wr.LinePlot(
                    title="Learning rate",
                    x="_step",
                    y=["learning rate_train"],
                    title_x="iteration",
                    title_y="lr",
                ),
                wr.LinePlot(
                    title="Gradient norm",
                    x="_step",
                    y=["grad_norm_train"],
                    title_x="iteration",
                    title_y="grad norm",
                    log_y=True,
                ),
            ],
        ),
        wr.H1("Result"),
        wr.MarkdownBlock(
            "| Partition | EER, % |\n"
            "| --- | --- |\n"
            "| dev (epoch 5, selected) | 0.0067 |\n"
            "| eval | **7.94** |\n\n"
            "The evaluation EER is not logged here. I scored all 71 237 eval utterances with "
            "the selected checkpoint offline and ran the course-provided `grading.py` over "
            "the resulting CSV, which reports 7.9399%.\n\n"
            "The two partitions are far apart because they are not the same problem. Dev "
            "contains the attacks A01 to A06 that the model trained on, and eval contains "
            "A07 to A19, which it has never seen. The reference FFT-LightCNN of Lavrentyeva "
            "et al. (arXiv:1904.05576) shows the same shape, 0.040% on dev against 4.53% on "
            "eval."
        ),
        wr.H1("Notes on the logs"),
        wr.MarkdownBlock(
            "Every run in this project is marked `crashed`. The project template never calls "
            "`wandb.finish()`, so training exits with the run still open and the backend "
            "records no completion signal. The reported run went through all six epochs and "
            "returned exit code 0.\n\n"
            "The last logged step is 9480 of 9516. Evaluation of the final epoch is logged "
            "after the last training step, and that point did not reach the backend before "
            "the process exited, which is why the EER panel above stops at epoch 5. The "
            "epoch 6 numbers, dev loss 0.00049 and dev EER 0.0398%, come from the local log "
            "the template writes, and `scripts/export_wandb_logs.py` marks that row as "
            "recovered in its `source` column. Epoch 5 was the selected checkpoint anyway.\n\n"
            "The earlier runs are the failed attempts described in section 4.4 of the report. "
            "Some were abandoned once a plain `pip install torch` turned out to have "
            "installed the CPU-only build, which trains about 33 times slower. Others had "
            "their epoch length set to 400 iterations instead of a full pass over train, so "
            "their epochs are not comparable to the reported run's."
        ),
        wr.H1("Experiment history"),
        wr.MarkdownBlock(
            f"All nine runs of the project. Only the last one, `{run_name}`, backs the "
            "reported result."
        ),
        panel_grid(
            every_run,
            [
                wr.LinePlot(
                    title="Training loss, all runs",
                    x="_step",
                    y=["loss_train"],
                    title_x="iteration",
                    title_y="cross-entropy",
                    log_y=True,
                ),
                wr.LinePlot(
                    title="Development EER, all runs",
                    x="_step",
                    y=["EER_dev"],
                    title_x="iteration",
                    title_y="EER, %",
                    log_y=True,
                ),
            ],
        ),
    ]


def canonical_url(entity, project, report_id):
    """Look the report's URL up through the public API.

    `Report.url` builds its slug from the raw title with `os.path.join`, so on
    Windows it comes back with backslashes and with the punctuation of the title
    left in. The public API returns the slug the backend actually assigned.
    """
    for report in wandb.Api(timeout=60).reports(f"{entity}/{project}"):
        if report.id == report_id:
            return report.url
    return report_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity", default=ENTITY)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument(
        "--title",
        default="ASVspoof2019 LA: LightCNN countermeasure, training logs",
    )
    parser.add_argument(
        "--update",
        help="URL of an existing report to rewrite in place, keeping its URL",
    )
    args = parser.parse_args()

    blocks = build_blocks(args.entity, args.project, args.run_name)
    if args.update:
        report = wr.Report.from_url(args.update)
        report.blocks = blocks
    else:
        report = wr.Report(
            entity=args.entity,
            project=args.project,
            title=args.title,
            description="LightCNN with an STFT front-end, 7.94% EER on the LA evaluation set.",
            width="fluid",
            blocks=blocks,
        )
    report.save()
    print(f"report url: {canonical_url(args.entity, args.project, report.id)}")


if __name__ == "__main__":
    main()
