"""Tests for protqc.tools.aggregation_tool — hydrophobic patch detection."""

import textwrap
from pathlib import Path

import pytest

from protqc.tools.aggregation_tool import AggregationAnalyzer, KYTE_DOOLITTLE


@pytest.fixture
def analyzer():
    return AggregationAnalyzer(config={})


def _write_pdb(tmp_path: Path, atoms: list[tuple[str, int, float, float, float]]) -> Path:
    """Write a minimal PDB with CA atoms.

    Each tuple: (res_name, res_seq, x, y, z).
    """
    lines = []
    for i, (res_name, res_seq, x, y, z) in enumerate(atoms, 1):
        lines.append(
            f"ATOM  {i:5d}  CA  {res_name:3s} A{res_seq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  "
        )
    lines.append("END")
    pdb = tmp_path / "test.pdb"
    pdb.write_text("\n".join(lines) + "\n")
    return pdb


# ── Error handling ──────────────────────────────────────────────


class TestErrorHandling:
    def test_missing_file(self, analyzer, tmp_path):
        result = analyzer.analyze(tmp_path / "nonexistent.pdb")
        assert result["success"] is False
        assert "not found" in result["error"]
        assert result["tool_name"] == "aggregation"

    def test_directory_not_file(self, analyzer, tmp_path):
        result = analyzer.analyze(tmp_path)
        assert result["success"] is False

    def test_empty_pdb(self, analyzer, tmp_path):
        pdb = tmp_path / "empty.pdb"
        pdb.write_text("END\n")
        result = analyzer.analyze(pdb)
        assert result["success"] is False
        assert "No residues" in result["error"]


# ── Happy path ──────────────────────────────────────────────────


class TestHappyPath:
    def test_analyze_returns_success(self, analyzer, tmp_path):
        pdb = _write_pdb(tmp_path, [("ALA", 1, 0.0, 0.0, 0.0)])
        result = analyzer.analyze(pdb)
        assert result["success"] is True
        assert result["tool_name"] == "aggregation"
        assert result["error"] is None

    def test_metrics_keys_present(self, analyzer, tmp_path):
        pdb = _write_pdb(tmp_path, [
            ("ALA", 1, 0.0, 0.0, 0.0),
            ("ILE", 2, 5.0, 0.0, 0.0),
            ("VAL", 3, 10.0, 0.0, 0.0),
        ])
        result = analyzer.analyze(pdb)
        assert result["success"] is True
        m = result["metrics"]
        assert "aggregation_score" in m
        assert "n_hydrophobic_patches" in m
        assert "largest_patch_size" in m
        assert "exposed_hydrophobic_fraction" in m

    def test_score_in_range(self, analyzer, tmp_path):
        pdb = _write_pdb(tmp_path, [
            ("ILE", i, float(i * 5), 0.0, 0.0) for i in range(1, 11)
        ])
        result = analyzer.analyze(pdb)
        score = result["metrics"]["aggregation_score"]
        assert 0.0 <= score <= 1.0

    def test_fraction_in_range(self, analyzer, tmp_path):
        pdb = _write_pdb(tmp_path, [
            ("ALA", 1, 0.0, 0.0, 0.0),
            ("GLU", 2, 5.0, 0.0, 0.0),
        ])
        result = analyzer.analyze(pdb)
        frac = result["metrics"]["exposed_hydrophobic_fraction"]
        assert 0.0 <= frac <= 1.0

    def test_accepts_string_path(self, analyzer, tmp_path):
        pdb = _write_pdb(tmp_path, [("ALA", 1, 0.0, 0.0, 0.0)])
        result = analyzer.analyze(str(pdb))
        assert result["success"] is True


# ── Hydrophobic classification ──────────────────────────────────


class TestHydrophobicClassification:
    def test_hydrophobic_residues(self):
        for res in ["ILE", "VAL", "LEU", "PHE", "CYS", "MET", "ALA"]:
            assert KYTE_DOOLITTLE[res] > 0.0, f"{res} should be hydrophobic"

    def test_polar_residues(self):
        for res in ["GLU", "ASP", "LYS", "ARG", "ASN", "GLN", "SER"]:
            assert KYTE_DOOLITTLE[res] < 0.0, f"{res} should not be hydrophobic"

    def test_glycine_not_hydrophobic(self):
        assert KYTE_DOOLITTLE["GLY"] < 0.0


# ── Scoring logic ──────────────────────────────────────────────


class TestScoringLogic:
    def test_all_hydrophobic_high_score(self, analyzer, tmp_path):
        """A cluster of hydrophobic residues close together → high score."""
        atoms = [("ILE", i, float(i * 6), 0.0, 0.0) for i in range(1, 16)]
        pdb = _write_pdb(tmp_path, atoms)
        result = analyzer.analyze(pdb)
        assert result["success"] is True
        assert result["metrics"]["aggregation_score"] > 0.3

    def test_all_polar_low_score(self, analyzer, tmp_path):
        """All polar residues → score near 0."""
        atoms = [("GLU", i, float(i * 6), 0.0, 0.0) for i in range(1, 16)]
        pdb = _write_pdb(tmp_path, atoms)
        result = analyzer.analyze(pdb)
        assert result["success"] is True
        assert result["metrics"]["aggregation_score"] == 0.0
        assert result["metrics"]["n_hydrophobic_patches"] == 0

    def test_mixed_residues(self, analyzer, tmp_path):
        """Mix of hydrophobic and polar → intermediate score."""
        atoms = [
            ("ILE", 1, 0.0, 0.0, 0.0),
            ("VAL", 2, 5.0, 0.0, 0.0),
            ("LEU", 3, 10.0, 0.0, 0.0),
            ("GLU", 4, 50.0, 0.0, 0.0),
            ("ASP", 5, 55.0, 0.0, 0.0),
            ("LYS", 6, 60.0, 0.0, 0.0),
        ]
        pdb = _write_pdb(tmp_path, atoms)
        result = analyzer.analyze(pdb)
        assert result["success"] is True
        score = result["metrics"]["aggregation_score"]
        assert 0.0 < score < 1.0
