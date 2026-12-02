import dataclasses
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from kant4.finetune.train import session_check
from kant4.finetune.train.session_check import (
    GIB,
    collect_session_report,
    inspect_resume_run_dir,
    inspect_storage,
    is_drive_path_used,
    is_l4_gpu,
    read_free_vram,
    read_gpu_name,
    read_library_versions,
    read_nvidia_driver_version,
    read_peak_vram,
    reset_peak_vram_stats,
)
from kant4.finetune.train.settings import SftRunSettings
from kant4.finetune.train.sft_training import REQUIRED_CHECKPOINT_FILES

LOCAL_OUTPUT_ROOT = "/workspace/runs"


def read_l4_device_name(device_index: int) -> str:
    return "NVIDIA L4"


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (20 * GIB, 24 * GIB))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 21 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 18.5 * GIB)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda: calls.append("reset")
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", read_l4_device_name)
    return calls


def test_gpu_readings_are_none_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    reset_peak_vram_stats()

    assert read_free_vram() == {"free_vram_gib": None, "total_vram_gib": None}
    assert read_gpu_name() is None
    assert read_peak_vram("since attempt start") == {
        "peak_reserved_gib": None,
        "peak_allocated_gib": None,
        "basis": "since attempt start; CUDA 없음",
    }


def test_gpu_readings_report_gib_and_basis_with_cuda(fake_cuda: list[str]) -> None:
    reset_peak_vram_stats()

    assert fake_cuda == ["reset"]
    assert read_free_vram() == {"free_vram_gib": 20.0, "total_vram_gib": 24.0}
    assert read_gpu_name() == "NVIDIA L4"
    assert read_peak_vram("reserved since attempt start") == {
        "peak_reserved_gib": 21.0,
        "peak_allocated_gib": 18.5,
        "basis": "reserved since attempt start; max_memory_allocated=18.50 GiB",
    }


@pytest.mark.parametrize(
    ("gpu_name", "expected"),
    [("NVIDIA L4", True), ("NVIDIA L40S", False), ("Tesla T4", False), (None, False)],
)
def test_is_l4_gpu_matches_whole_model_name(
    gpu_name: str | None, expected: bool
) -> None:
    assert is_l4_gpu(gpu_name) is expected


def find_nvidia_smi(command_name: str) -> str:
    return "/usr/bin/nvidia-smi"


def test_read_nvidia_driver_version_uses_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_calls: list[dict[str, object]] = []

    def run_nvidia_smi(
        command: list[str], **options: object
    ) -> subprocess.CompletedProcess[str]:
        run_calls.append(options)
        return subprocess.CompletedProcess(command, 0, stdout="550.54.15\n")

    monkeypatch.setattr(shutil, "which", find_nvidia_smi)
    monkeypatch.setattr(subprocess, "run", run_nvidia_smi)

    assert read_nvidia_driver_version() == "550.54.15"
    assert run_calls[0]["timeout"] == 10


def test_read_nvidia_driver_version_handles_missing_tool_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_commands: dict[str, str] = {}
    monkeypatch.setattr(shutil, "which", no_commands.get)
    assert read_nvidia_driver_version() is None

    def raise_timeout(command: list[str], *, timeout: float, **options: object) -> None:
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(shutil, "which", find_nvidia_smi)
    monkeypatch.setattr(subprocess, "run", raise_timeout)
    assert read_nvidia_driver_version() is None


def test_read_library_versions_marks_missing_packages_none() -> None:
    library_versions = read_library_versions()

    assert library_versions["torch"] is not None
    assert set(library_versions) == set(session_check.TRACKED_LIBRARIES)


def test_inspect_storage_checks_nearest_existing_directory(tmp_path: Path) -> None:
    storage_status = inspect_storage(tmp_path / "not" / "yet")

    assert storage_status["exists"] is False
    assert storage_status["checked_path"] == str(tmp_path)
    assert storage_status["writable"] is True
    assert storage_status["free_disk_gib"] > 0


def test_inspect_resume_run_dir_reports_manifests_and_checkpoint_files(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoints" / "checkpoint-2"
    checkpoint_path.mkdir(parents=True)
    for required_filename in REQUIRED_CHECKPOINT_FILES[1:]:
        (checkpoint_path / required_filename).write_text("x", encoding="utf-8")
    (tmp_path / "run_manifest.json").write_text("{}", encoding="utf-8")

    resume_status = inspect_resume_run_dir(tmp_path)

    assert resume_status["dataset_manifest_exists"] is False
    assert resume_status["run_manifest_exists"] is True
    assert resume_status["latest_checkpoint"] == str(checkpoint_path)
    assert resume_status["missing_checkpoint_files"] == ["adapter_model.safetensors"]


def test_is_drive_path_used_checks_all_configured_paths(
    sft_settings: SftRunSettings,
) -> None:
    drive_resume = dataclasses.replace(
        sft_settings,
        output_root=LOCAL_OUTPUT_ROOT,
        resume_run_dir="/content/drive/MyDrive/run",
    )

    assert is_drive_path_used(sft_settings) is True
    assert (
        is_drive_path_used(
            dataclasses.replace(sft_settings, output_root=LOCAL_OUTPUT_ROOT)
        )
        is False
    )
    assert is_drive_path_used(drive_resume) is True


def test_collect_session_report_records_environment_without_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sft_settings: SftRunSettings
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(session_check, "read_nvidia_driver_version", lambda: None)
    settings = dataclasses.replace(
        sft_settings, output_root=str(tmp_path / "runs"), resume_run_dir=str(tmp_path)
    )

    session_report = collect_session_report(settings)

    assert (session_report["gpu_name"], session_report["is_l4"]) == (None, False)
    assert session_report["bf16_supported"] is False
    assert session_report["torch_version"] == torch.__version__
    assert session_report["output_storage"]["writable"] is True
    assert session_report["drive_required"] is False
    resume_status = session_report["resume"]
    assert resume_status is not None
    assert resume_status["latest_checkpoint"] is None
