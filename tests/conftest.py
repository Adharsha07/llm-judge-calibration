import pytest

from judgecal.dataset import build_dataset
from judgecal.experiment import run_lab


@pytest.fixture(scope="session")
def items():
    return build_dataset()


@pytest.fixture(scope="session")
def lab():
    return run_lab()
