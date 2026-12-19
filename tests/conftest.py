"""Shared pytest fixtures for ZipOmni test suite."""
from __future__ import annotations

import pytest
import torch


@pytest.fixture
def dev() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda:0")
