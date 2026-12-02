import dataclasses
import subprocess

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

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
from kant4.finetune.train.sft_training import REQUIRED_CHECKPOINT_FILES


@pytest.fixture
def fake_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (20 * GIB, 24 * GIB))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 21 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 18.5 * GIB)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda: calls.append("reset")
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA L4")
    return calls


def test_gpu_readings_are_none_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    reset_peak_vram_stats()

    assert read_free_vram() == {"free_vram_gib": None, "total_vram_gib": None}
    assert read_gpu_name() is None
    assert read_peak_vram("since attempt start") == {
        "peak_reserved_gib": None,
        "peak_allocated_gib": None,
        "basis": "since attempt start; CUDA 없음",
    }


def test_gpu_readings_report_gib_and_basis_with_cuda(fake_cuda):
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
def test_is_l4_gpu_matches_whole_model_name(gpu_name, expected):
    assert is_l4_gpu(gpu_name) is expected


def test_read_nvidia_driver_version_uses_timeout(monkeypatch):
    run_calls = []
    monkeypatch.setattr(
        session_check.shutil, "which", lambda name: "/usr/bin/nvidia-smi"
    )
    monkeypatch.setattr(
        session_check.subprocess,
        "run",
        lambda command, **options: (
            run_calls.append(options)
            or subprocess.CompletedProcess(command, 0, stdout="550.54.15\n")
        ),
    )

    assert read_nvidia_driver_version() == "550.54.15"
    assert run_calls[0]["timeout"] == 10


def test_read_nvidia_driver_version_handles_missing_tool_and_timeout(monkeypatch):
    monkeypatch.setattr(session_check.shutil, "which", lambda name: None)
    assert read_nvidia_driver_version() is None

    def raise_timeout(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(
        session_check.shutil, "which", lambda name: "/usr/bin/nvidia-smi"
    )
    monkeypatch.setattr(session_check.subprocess, "run", raise_timeout)
    assert read_nvidia_driver_version() is None


def test_read_library_versions_marks_missing_packages_none():
    library_versions = read_library_versions()

    assert library_versions["torch"] is not None
    assert set(library_versions) == set(session_check.TRACKED_LIBRARIES)


def test_inspect_storage_checks_nearest_existing_directory(tmp_path):
    storage_status = inspect_storage(tmp_path / "not" / "yet")

    assert storage_status["exists"] is False
    assert storage_status["checked_path"] == str(tmp_path)
    assert storage_status["writable"] is True
    assert storage_status["free_disk_gib"] > 0


def test_inspect_resume_run_dir_reports_manifests_and_checkpoint_files(tmp_path):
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


def test_is_drive_path_used_checks_all_configured_paths(sft_settings):
    drive_resume = dataclasses.replace(
        sft_settings,
        output_root="/tmp/runs",
        resume_run_dir="/content/drive/MyDrive/run",
    )

    assert is_drive_path_used(sft_settings) is True
    assert (
        is_drive_path_used(dataclasses.replace(sft_settings, output_root="/tmp/runs"))
        is False
    )
    assert is_drive_path_used(drive_resume) is True


def test_collect_session_report_records_environment_without_gpu(
    monkeypatch, tmp_path, sft_settings
):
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
    assert session_report["resume"]["latest_checkpoint"] is None
