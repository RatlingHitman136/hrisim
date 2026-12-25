"""Logs every run to MLflow, for searching and comparing runs. If MLflow fails, the run goes on without it.

The runs of one output folder share one MLflow database, `mlflow.db`, in that folder. MLflow calls a group of runs an
experiment; here each config name gets its own. To browse them: `uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db`.
"""

import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # MLflow otherwise reports how it is used


def store(output_folder):
    return f"sqlite:///{(Path(output_folder) / 'mlflow.db').resolve()}"


def flat(settings, prefix=""):
    """Nested settings as `section.key` pairs."""
    out = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            out |= flat(value, f"{prefix}{key}.")
        else:
            out[f"{prefix}{key}"] = value
    return out


class Tracker:
    def __init__(self, folder, config, report=print, run_id=None):
        """run_id: MLflow's own id of this run, if it goes on after a break."""
        self.report, self.on, self.run_id = report, False, run_id
        try:
            import mlflow

            self.mlflow = mlflow
            mlflow.set_tracking_uri(store(Path(folder).parent))
            if mlflow.get_experiment_by_name(config.run.name) is None:  # its files go next to the runs, not into the folder you happen to be in
                mlflow.create_experiment(config.run.name, artifact_location=(Path(folder).resolve().parent / "mlflow-files").as_uri())
            mlflow.set_experiment(config.run.name)
            run = mlflow.start_run(run_id=run_id, run_name=None if run_id else folder.name, tags={"folder": str(Path(folder).resolve())})
            self.run_id = run.info.run_id
            mlflow.log_params({key: str(value)[:6000] for key, value in flat(config.resolved()).items()})
            self.on = True
        except Exception as error:
            report(f"MLflow does not log this run: {error}")

    def progress(self, progress, step):
        self._try(lambda: self.mlflow.log_metrics({"episodes_done": progress["episodes_done"], "success_rate": progress["success_rate"]["value"] or 0}, step=step))

    def finish(self, folder, summary, state):
        """state: finished, stopped or failed."""

        def finish():
            if summary:
                values = {name: metric["value"] for name, metric in summary["metrics"].items() if metric["value"] is not None}
                values |= {f"episodes_{name}": count for name, count in summary["episodes"].items()}
                self.mlflow.log_metrics(values)
                for name in ("summary.json", "config.yaml", "config.resolved.yaml", "changes.jsonl"):
                    if (folder / name).exists():
                        self.mlflow.log_artifact(str(folder / name))
            self.mlflow.end_run({"finished": "FINISHED", "stopped": "KILLED"}.get(state, "FAILED"))

        self._try(finish)

    def _try(self, work):
        if not self.on:
            return
        try:
            work()
        except Exception as error:
            self.on = False
            self.report(f"MLflow stopped logging this run: {error}")
