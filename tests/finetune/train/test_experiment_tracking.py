import logging
import sys
from types import SimpleNamespace

import pytest

from kant4.finetune.train.errors import (
    WandbApiKeyReadError,
    WandbRunFinishError,
    WandbRunStartError,
)
from kant4.finetune.train.experiment_tracking import (
    WandbRunTarget,
    build_wandb_record,
    finish_wandb_run,
    read_wandb_api_key,
    read_wandb_api_key_or_none,
    record_wandb_failure,
    start_wandb_run,
)
from tests.finetune.train.fakes import (
    FakeWandbModule,
    FakeWandbRun,
    FakeWandbSettings,
)

WANDB_KEY = "wandb-secret-key-0123456789"
TARGET = WandbRunTarget(
    project="kant4-qlora-sft",
    group="qlora-sft-raw_test-optimizer-comparison-20261202T000000Z",
    name="qlora-sft-adamw_torch-raw_test-initial-20261202T000000Z",
    config={"optimizer": "adamw_torch"},
)


@pytest.fixture
def fake_wandb(monkeypatch: pytest.MonkeyPatch) -> FakeWandbModule:
    fake_module = FakeWandbModule()
    monkeypatch.setitem(sys.modules, "wandb", fake_module.build_module())
    return fake_module


def test_read_wandb_api_key_strips_value_and_rejects_empty_secret(
    fake_colab_secrets: dict[str, str],
) -> None:
    fake_colab_secrets["WANDB_API_KEY"] = f" {WANDB_KEY}\n"
    fake_colab_secrets["EMPTY"] = "  "

    assert read_wandb_api_key("WANDB_API_KEY") == WANDB_KEY
    with pytest.raises(WandbApiKeyReadError, match="EMPTY 값이 비어 있다"):
        read_wandb_api_key("EMPTY")


def test_read_wandb_api_key_wraps_secret_access_error(
    monkeypatch: pytest.MonkeyPatch, fake_colab_secrets: dict[str, str]
) -> None:
    def deny_secret_access(secret_name: str) -> str:
        raise PermissionError(f"notebook has no access to {secret_name}")

    colab_module = sys.modules["google.colab"]
    monkeypatch.setattr(
        colab_module, "userdata", SimpleNamespace(get=deny_secret_access)
    )

    with pytest.raises(WandbApiKeyReadError, match="PermissionError") as raised:
        read_wandb_api_key("WANDB_API_KEY")

    assert isinstance(raised.value.__cause__, PermissionError)


def test_read_wandb_api_key_or_none_warns_and_returns_none_for_missing_secret(
    caplog: pytest.LogCaptureFixture, fake_colab_secrets: dict[str, str]
) -> None:
    fake_colab_secrets["WANDB_API_KEY"] = f" {WANDB_KEY} "

    with caplog.at_level(logging.WARNING):
        missing_key = read_wandb_api_key_or_none("MISSING")

    assert missing_key is None
    assert read_wandb_api_key_or_none("WANDB_API_KEY") == WANDB_KEY
    assert "action=wandb_api_key_read error=WandbApiKeyReadError" in caplog.text


def test_start_wandb_run_passes_key_only_through_settings_with_timeouts(
    fake_wandb: FakeWandbModule,
) -> None:
    started_run = start_wandb_run(TARGET, WANDB_KEY, 45.0)

    assert started_run is fake_wandb.started_runs[0]
    init_arguments = fake_wandb.started_runs[0].init_arguments
    run_settings = init_arguments.pop("settings")
    assert init_arguments == {
        "project": TARGET.project,
        "group": TARGET.group,
        "name": TARGET.name,
        "config": {"optimizer": "adamw_torch"},
    }
    assert isinstance(run_settings, FakeWandbSettings)
    assert run_settings.setting_values == {
        "api_key": WANDB_KEY,
        "init_timeout": 45.0,
        "finish_timeout": 45.0,
        "finish_timeout_raises": True,
    }


def test_start_wandb_run_wraps_error_without_key(fake_wandb: FakeWandbModule) -> None:
    fake_wandb.init_error = RuntimeError(f"auth failed for {WANDB_KEY}")

    with pytest.raises(WandbRunStartError) as raised:
        start_wandb_run(TARGET, WANDB_KEY, 45.0)

    assert WANDB_KEY not in str(raised.value)
    assert str(raised.value) == "RuntimeError: auth failed for ***"


def test_finish_wandb_run_updates_summary_and_sets_exit_code() -> None:
    passed_run = FakeWandbRun(init_arguments={})
    failed_run = FakeWandbRun(init_arguments={})

    finish_wandb_run(passed_run, {"final_loss": 1.25}, True, WANDB_KEY)
    finish_wandb_run(failed_run, {"oom": True}, False, WANDB_KEY)

    assert (passed_run.summary.values, passed_run.exit_codes) == (
        {"final_loss": 1.25},
        [0],
    )
    assert (failed_run.summary.values, failed_run.exit_codes) == ({"oom": True}, [1])


def test_finish_wandb_run_wraps_timeout_without_key() -> None:
    timed_out_run = FakeWandbRun(
        init_arguments={}, finish_error=TimeoutError(f"upload {WANDB_KEY} timed out")
    )

    with pytest.raises(WandbRunFinishError) as raised:
        finish_wandb_run(timed_out_run, {}, True, WANDB_KEY)

    assert str(raised.value) == "TimeoutError: upload *** timed out"


def test_build_wandb_record_and_failure_record_log_action_and_class(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started_record = build_wandb_record(TARGET, "passed")

    with caplog.at_level(logging.WARNING):
        failed_record = record_wandb_failure(
            started_record, "wandb_finish", WandbRunFinishError("TimeoutError: x")
        )

    assert build_wandb_record(None, "not_run") == {
        "status": "not_run",
        "project": None,
        "group": None,
        "run_name": None,
        "failed_action": None,
        "error_summary": None,
    }
    assert started_record["run_name"] == TARGET.name
    assert failed_record == {
        **started_record,
        "status": "failed",
        "failed_action": "wandb_finish",
        "error_summary": "TimeoutError: x",
    }
    assert "action=wandb_finish error=WandbRunFinishError" in caplog.text
