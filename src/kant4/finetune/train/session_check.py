"""GPU·BF16·VRAM·저장 공간·재개 경로 확인"""
# 상세 진단은 줄일 수 있음, GPU·VRAM 부분은 학습 코드도 사용

import importlib.metadata
import platform
import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

import psutil
import torch
from huggingface_hub.constants import HF_HUB_CACHE

from .manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
    format_utc_timestamp,
)
from .settings import SftRunSettings
from .sft_training import (
    CHECKPOINT_DIRNAME,
    find_latest_checkpoint,
    find_missing_checkpoint_files,
)

GIB = 1024**3
L4_GPU_NAME_PATTERN = re.compile(r"\bL4\b")
DRIVE_MOUNT_ROOT = "/content/drive"
DRIVE_MY_DRIVE_PATH = "/content/drive/MyDrive"
NVIDIA_SMI_TIMEOUT_SECONDS = 10
TRACKED_LIBRARIES = (
    "unsloth",
    "unsloth_zoo",
    "torch",
    "trl",
    "transformers",
    "peft",
    "bitsandbytes",
    "datasets",
    "accelerate",
    "huggingface_hub",
)


class FreeVramReport(TypedDict):
    free_vram_gib: float | None
    total_vram_gib: float | None


class PeakVramReading(TypedDict):
    peak_reserved_gib: float | None
    peak_allocated_gib: float | None
    basis: str


class StorageStatus(TypedDict):
    path: str
    checked_path: str
    exists: bool
    writable: bool
    free_disk_gib: float


class ResumeStatus(TypedDict):
    resume_run_dir: str
    dataset_manifest_exists: bool
    run_manifest_exists: bool
    latest_checkpoint: str | None
    missing_checkpoint_files: list[str]


class SessionReport(TypedDict):
    checked_at: str
    gpu_name: str | None
    is_l4: bool
    bf16_supported: bool
    vram: FreeVramReport
    python_version: str
    torch_version: str
    cuda_build: str | None
    nvidia_driver_version: str | None
    library_versions: dict[str, str | None]
    available_ram_gib: float
    output_storage: StorageStatus
    model_cache_storage: StorageStatus
    drive_required: bool
    drive_mounted: bool
    resume: ResumeStatus | None


def read_free_vram() -> FreeVramReport:
    if not torch.cuda.is_available():
        return FreeVramReport(free_vram_gib=None, total_vram_gib=None)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return FreeVramReport(
        free_vram_gib=round(free_bytes / GIB, 3),
        total_vram_gib=round(total_bytes / GIB, 3),
    )


def reset_peak_vram_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def read_peak_vram(basis_description: str) -> PeakVramReading:
    if not torch.cuda.is_available():
        return PeakVramReading(
            peak_reserved_gib=None,
            peak_allocated_gib=None,
            basis=f"{basis_description}; CUDA 없음",
        )
    peak_reserved_gib = round(torch.cuda.max_memory_reserved() / GIB, 3)
    peak_allocated_gib = round(torch.cuda.max_memory_allocated() / GIB, 3)
    return PeakVramReading(
        peak_reserved_gib=peak_reserved_gib,
        peak_allocated_gib=peak_allocated_gib,
        basis=f"{basis_description}; max_memory_allocated={peak_allocated_gib:.2f} GiB",
    )


def read_gpu_name() -> str | None:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def is_l4_gpu(gpu_name: str | None) -> bool:
    return gpu_name is not None and L4_GPU_NAME_PATTERN.search(gpu_name) is not None


def read_nvidia_driver_version() -> str | None:
    nvidia_smi_path = shutil.which("nvidia-smi")
    if nvidia_smi_path is None:
        return None
    try:
        completed = subprocess.run(
            [nvidia_smi_path, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None
    driver_lines = completed.stdout.strip().splitlines()
    return (
        driver_lines[0].strip() if completed.returncode == 0 and driver_lines else None
    )


def read_library_versions() -> dict[str, str | None]:
    library_versions: dict[str, str | None] = {}
    for library_name in TRACKED_LIBRARIES:
        try:
            library_versions[library_name] = importlib.metadata.version(library_name)
        except importlib.metadata.PackageNotFoundError:
            library_versions[library_name] = None
    return library_versions


def _find_nearest_existing_directory(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate.is_dir():
            return candidate
    return Path.cwd()


def _can_write_directory(directory: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=directory):
            return True
    except OSError:
        return False


def inspect_storage(path: str | Path) -> StorageStatus:
    target_path = Path(path)
    checked_path = _find_nearest_existing_directory(target_path)
    return StorageStatus(
        path=str(target_path),
        checked_path=str(checked_path),
        exists=target_path.is_dir(),
        writable=_can_write_directory(checked_path),
        free_disk_gib=round(shutil.disk_usage(checked_path).free / GIB, 3),
    )


def inspect_resume_run_dir(resume_run_dir: str | Path) -> ResumeStatus:
    run_dir = Path(resume_run_dir)
    latest_checkpoint = find_latest_checkpoint(run_dir / CHECKPOINT_DIRNAME)
    return ResumeStatus(
        resume_run_dir=str(run_dir),
        dataset_manifest_exists=(run_dir / DATASET_MANIFEST_FILENAME).is_file(),
        run_manifest_exists=(run_dir / RUN_MANIFEST_FILENAME).is_file(),
        latest_checkpoint=latest_checkpoint,
        missing_checkpoint_files=(
            find_missing_checkpoint_files(latest_checkpoint)
            if latest_checkpoint
            else []
        ),
    )


def is_drive_path_used(settings: SftRunSettings) -> bool:
    configured_paths = (
        settings.output_root,
        settings.dataset_path,
        settings.resume_run_dir,
    )
    return any(path and path.startswith(DRIVE_MOUNT_ROOT) for path in configured_paths)


def collect_session_report(settings: SftRunSettings) -> SessionReport:
    gpu_name = read_gpu_name()
    return SessionReport(
        checked_at=format_utc_timestamp(datetime.now(UTC)),
        gpu_name=gpu_name,
        is_l4=is_l4_gpu(gpu_name),
        bf16_supported=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        vram=read_free_vram(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        cuda_build=torch.version.cuda,
        nvidia_driver_version=read_nvidia_driver_version(),
        library_versions=read_library_versions(),
        available_ram_gib=round(psutil.virtual_memory().available / GIB, 3),
        output_storage=inspect_storage(settings.output_root),
        model_cache_storage=inspect_storage(HF_HUB_CACHE),
        drive_required=is_drive_path_used(settings),
        drive_mounted=Path(DRIVE_MY_DRIVE_PATH).is_dir(),
        resume=(
            inspect_resume_run_dir(settings.resume_run_dir)
            if settings.resume_run_dir
            else None
        ),
    )
