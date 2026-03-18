"""Shared fixtures for ProtQC tests."""

from pathlib import Path

import pytest


FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """Path to the test fixtures directory."""
    return FIXTURES_DIR


@pytest.fixture
def mini_pdb(fixtures_dir: Path) -> Path:
    """Path to the minimal PDB fixture file."""
    pdb = fixtures_dir / "mini.pdb"
    assert pdb.exists(), f"Fixture PDB not found: {pdb}"
    return pdb
