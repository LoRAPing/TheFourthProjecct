from pathlib import Path

from kant4.finetune.evaluate.eval_preparation import (
    describe_eval_inputs,
    prepare_eval_inputs,
)
from kant4.finetune.evaluate.eval_settings import EvalRunSettings
from tests.finetune.evaluate.run_dir_builders import (
    build_dev_row,
    create_run_dir,
    write_jsonl,
)


def test_prepare_eval_inputs_selects_rows_and_targets(tmp_path: Path) -> None:
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl", [build_dev_row(f"q{index}") for index in range(3)]
    )
    good_run = create_run_dir(tmp_path / "good")
    no_adapter_run = create_run_dir(tmp_path / "no_adapter", with_adapter=False)
    settings = EvalRunSettings(
        dev_path=str(dev_path),
        run_dirs=(str(good_run), str(no_adapter_run)),
        max_eval_rows=2,
    )
    inputs = prepare_eval_inputs(settings)
    view = describe_eval_inputs(inputs)
    assert [record.record_id for record in inputs.records] == ["q0", "q1"]
    assert [target.run_dir for target in inputs.targets] == [good_run]
    assert view["dev_rows"] == 3
    assert view["eval_rows"] == 2
    assert view["rejected_run_dirs"] == [
        {"run_dir": str(no_adapter_run), "reason": "final_adapter/ 가 없다"}
    ]
