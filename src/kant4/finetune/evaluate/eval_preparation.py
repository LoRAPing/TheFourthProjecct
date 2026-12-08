from dataclasses import dataclass

from kant4.finetune.evaluate.dev_input import (
    DevDataset,
    load_dev_dataset,
    select_eval_records,
)
from kant4.finetune.evaluate.eval_settings import (
    DevEvalCommonSettings,
    EvalRunSettings,
)
from kant4.finetune.evaluate.experiment_loader import (
    EvalTarget,
    RejectedRunDir,
    select_eval_targets,
)
from kant4.finetune.train.jsonl_source import QaRecord


@dataclass(frozen=True)
class EvalInputs:
    settings: DevEvalCommonSettings
    dev_dataset: DevDataset
    records: list[QaRecord]
    targets: list[EvalTarget]
    rejected_run_dirs: list[RejectedRunDir]


def prepare_eval_inputs(settings: EvalRunSettings) -> EvalInputs:
    dev_dataset = load_dev_dataset(settings.dev_path, settings.field_mapping)
    target_selection = select_eval_targets(
        settings.run_dirs, settings.dev_path, settings.eval_dirname
    )
    return EvalInputs(
        settings=settings,
        dev_dataset=dev_dataset,
        records=select_eval_records(dev_dataset, settings.max_eval_rows),
        targets=target_selection.targets,
        rejected_run_dirs=target_selection.rejected,
    )


def describe_eval_inputs(inputs: EvalInputs) -> dict[str, object]:
    return {
        "dev_path": str(inputs.dev_dataset.path),
        "dev_file_sha256": inputs.dev_dataset.file_sha256,
        "dev_rows": len(inputs.dev_dataset.records),
        "eval_rows": len(inputs.records),
        "targets": [
            {
                "run_dir": str(target.run_dir),
                "experiment_id": target.experiment_id,
                "eval_dir": str(target.eval_paths.eval_dir),
                "generation_config": target.generation_config,
            }
            for target in inputs.targets
        ],
        "rejected_run_dirs": [
            {"run_dir": rejected.run_dir, "reason": rejected.reason}
            for rejected in inputs.rejected_run_dirs
        ],
    }
