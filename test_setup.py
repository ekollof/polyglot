"""Hardware/backend assessment for `polyglot setup`."""

import unittest

from polyglot.setup import assess


def probe(**overrides):
    base = {
        "system": "Linux",
        "machine": "x86_64",
        "has_kfd": False,
        "rocminfo": False,
        "nvidia_smi": False,
        "torch_version": "2.14.1+cpu",
        "torch_error": None,
        "hip": None,
        "cuda_available": False,
        "gpu_name": None,
        "torch_devices": [],
        "openvino_devices": ["CPU"],
    }
    base.update(overrides)
    return base


class SetupAssessTests(unittest.TestCase):
    def test_rocm_build_with_visible_gpu_is_ready(self):
        status, _ = assess(
            probe(
                torch_version="2.15.0",
                hip="7.15.0",
                cuda_available=True,
                gpu_name="AMD Radeon RX 6800 XT",
                torch_devices=["cuda:0"],
                has_kfd=True,
            )
        )
        self.assertEqual(status, "ready")

    def test_amd_hardware_with_cpu_torch_needs_action(self):
        status, lines = assess(probe(has_kfd=True, rocminfo=True))
        text = "\n".join(lines)
        self.assertEqual(status, "action")
        self.assertIn("--torch-backend=auto", text)
        self.assertIn("./install.sh", text)

    def test_nvidia_hardware_with_cpu_torch_needs_action(self):
        status, lines = assess(probe(nvidia_smi=True))
        self.assertEqual(status, "action")
        self.assertIn("--torch-backend=auto", "\n".join(lines))

    def test_cuda_build_with_visible_gpu_is_ready(self):
        status, _ = assess(
            probe(
                torch_version="2.9.0+cu128",
                cuda_available=True,
                gpu_name="NVIDIA GeForce RTX 4070",
                torch_devices=["cuda:0"],
                nvidia_smi=True,
            )
        )
        self.assertEqual(status, "ready")

    def test_no_gpu_is_ready_on_cpu(self):
        status, lines = assess(probe())
        self.assertEqual(status, "ready")
        self.assertIn("CPU", "\n".join(lines))

    def test_openvino_gpu_is_reported_when_no_torch_gpu(self):
        status, lines = assess(probe(openvino_devices=["CPU", "GPU"]))
        self.assertEqual(status, "ready")
        self.assertIn("GPU", "\n".join(lines))

    def test_broken_torch_needs_action(self):
        status, lines = assess(probe(torch_version=None, torch_error="boom"))
        self.assertEqual(status, "action")
        self.assertIn("uv tool install", "\n".join(lines))

    def test_mps_and_xpu_are_ready(self):
        for devices in (["mps"], ["xpu:0"]):
            status, _ = assess(probe(torch_devices=devices))
            self.assertEqual(status, "ready")


if __name__ == "__main__":
    unittest.main()
