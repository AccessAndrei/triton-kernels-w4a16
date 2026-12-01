"""Run the course tests on the selected CUDA GPU."""

import unittest

import torch


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. In Colab, select a T4 GPU runtime.")
    unittest.main(module=None, argv=["unittest", "discover", "-v"])
