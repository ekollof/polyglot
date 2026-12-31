"""``polyglot setup`` — probe hardware vs. the installed torch build.

PyPI installs ship CPU PyTorch, which wastes an AMD/NVIDIA GPU. This command
reports what hardware is present, which backend Whisper would select, and —
on a mismatch — the exact reinstall command for the detected GPU.
``--download`` additionally fetches (and thereby validates) a Whisper model.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys


def _probe() -> dict:
    probe: dict = {
        "system": platform.system(),
        "machine": platform.machine(),
        "has_kfd": os.path.exists("/dev/kfd"),
        "rocminfo": shutil.which("rocminfo") is not None,
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "torch_version": None,
        "torch_error": None,
        "hip": None,
        "cuda_available": False,
        "gpu_name": None,
        "torch_devices": [],
        "openvino_devices": None,
    }
    try:
        import torch

        probe["torch_version"] = torch.__version__
        probe["hip"] = torch.version.hip
        probe["cuda_available"] = bool(torch.cuda.is_available())
        if probe["cuda_available"]:
            try:
                probe["gpu_name"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
    except Exception as exc:  # noqa: BLE001 - a broken torch is what we report
        probe["torch_error"] = str(exc)

    try:
        from polyglot.inference_backend import torch_devices

        probe["torch_devices"] = torch_devices()
    except Exception:
        pass

    try:
        import openvino as ov

        probe["openvino_devices"] = list(ov.Core().available_devices)
    except Exception:
        pass
    return probe


def assess(probe: dict) -> tuple[str, list[str]]:
    """Return ("ready" | "action", recommendation lines) for a probe result."""
    lines: list[str] = []
    if probe.get("torch_error") or not probe.get("torch_version"):
        detail = probe.get("torch_error") or "torch not importable"
        return "action", [
            f"PyTorch is not usable ({detail}). Reinstall and let uv pick",
            "the backend for your GPU:",
            "  uv tool install --force --torch-backend=auto polyglot-tui",
        ]

    is_rocm_build = bool(probe.get("hip"))
    is_cuda_build = bool(probe.get("cuda_available")) and not is_rocm_build
    devices = probe.get("torch_devices") or []
    has_accelerator = any(not d.startswith(("mps",)) for d in devices) or bool(
        probe.get("cuda_available")
    )
    amd_hardware = bool(probe.get("has_kfd")) or bool(probe.get("rocminfo"))
    nvidia_hardware = bool(probe.get("nvidia_smi"))

    if is_rocm_build and probe.get("cuda_available"):
        lines.append("ROCm build detected and the GPU is visible to torch.")
        lines.append("Whisper will run on the GPU. Nothing to fix.")
        return "ready", lines

    if is_cuda_build:
        lines.append("CUDA build detected and the GPU is visible to torch.")
        lines.append("Whisper will run on the GPU. Nothing to fix.")
        return "ready", lines

    if any(d.startswith(("xpu", "mps")) for d in devices):
        lines.append(f"PyTorch accelerator available: {', '.join(devices)}.")
        lines.append("Whisper will use it after validation at startup.")
        return "ready", lines

    if amd_hardware and not is_rocm_build:
        lines.append(
            "An AMD GPU/ROCm stack is present, but torch is a CPU build,"
        )
        lines.append("so transcription would run on CPU/OpenVINO only.")
        lines.append("Reinstall with the ROCm backend:")
        lines.append("  uv tool install --force --torch-backend=auto polyglot-tui")
        lines.append(
            "On Arch, or with a distro ROCm PyTorch, use the source install"
        )
        lines.append("instead (it reuses the system packages):")
        lines.append("  git clone https://github.com/ekollof/polyglot.git")
        lines.append("  cd polyglot && ./install.sh")
        return "action", lines

    if nvidia_hardware and not is_cuda_build:
        lines.append(
            "An NVIDIA GPU is present, but torch is not a CUDA build,"
        )
        lines.append("so transcription would run on CPU/OpenVINO only.")
        lines.append("Reinstall with the CUDA backend:")
        lines.append("  uv tool install --force --torch-backend=auto polyglot-tui")
        return "action", lines

    if has_accelerator:
        lines.append(f"PyTorch accelerator available: {', '.join(devices)}.")
        return "ready", lines

    ov_devices = probe.get("openvino_devices") or []
    accelerated = [d for d in ov_devices if d != "CPU"]
    if accelerated:
        lines.append(
            f"No PyTorch GPU, but OpenVINO sees {', '.join(accelerated)};"
        )
        lines.append("Whisper's encoder/decoder can run there at startup.")
    else:
        lines.append("No GPU detected; Whisper will run on CPU")
        lines.append("(OpenVINO CPU encoder if available).")
    lines.append("Recommendation: run with the default 'turbo' model, or")
    lines.append("pick 'base'/'small' in the UI on slower CPUs.")
    return "ready", lines


def _print_report(probe: dict) -> str:
    status, lines = assess(probe)
    print(f"System:        {probe['system']} {probe['machine']}")
    if probe.get("gpu_name"):
        print(f"GPU:           {probe['gpu_name']}")
    elif probe.get("has_kfd") or probe.get("rocminfo"):
        print("GPU:           AMD (ROCm stack present, device not probed)")
    elif probe.get("nvidia_smi"):
        print("GPU:           NVIDIA (nvidia-smi present, device not probed)")
    else:
        print("GPU:           none detected")
    print(
        f"PyTorch:       {probe.get('torch_version') or 'not importable'}"
        f" (HIP/ROCm: {probe.get('hip') or 'no'})"
    )
    print(f"Torch devices: {', '.join(probe.get('torch_devices') or []) or 'cpu only'}")
    ov_devices = probe.get("openvino_devices")
    print(f"OpenVINO:      {', '.join(ov_devices) if ov_devices else 'unavailable'}")
    print()
    for line in lines:
        print(line)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="polyglot setup",
        description=(
            "Check that the installed PyTorch build matches your GPU and "
            "optionally pre-download a Whisper model."
        ),
    )
    parser.add_argument(
        "--model",
        default="turbo",
        help="Whisper model to download with --download (default: %(default)s)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download and validate the Whisper model after the report",
    )
    args = parser.parse_args(argv)

    probe = _probe()
    status = _print_report(probe)

    if args.download:
        print()
        print(f"Downloading Whisper model '{args.model}'…")
        try:
            from polyglot.inference_backend import load_whisper

            model, backend = load_whisper(args.model)
            print(f"Whisper '{args.model}' ready — backend: {backend} "
                  f"(fp16={model.inference_fp16})")
            del model
        except Exception as exc:  # noqa: BLE001 - reported, exit code signals it
            print(f"error: Whisper model '{args.model}' failed to load: {exc}",
                  file=sys.stderr)
            return 1
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
