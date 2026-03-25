"""Aggregation propensity prediction via surface hydrophobic patch detection.

Pure-Python replacement for Aggrescan3D (which requires Python 2.7).
Identifies solvent-exposed hydrophobic patches on the protein surface
using a neighbor-count surface heuristic and Kyte-Doolittle hydrophobicity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from protqc.config import load_config
from protqc.types import ToolResult

# Kyte-Doolittle hydrophobicity scale (Kyte & Doolittle, 1982).
KYTE_DOOLITTLE: dict[str, float] = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5,
    "MET": 1.9, "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8,
    "TRP": -0.9, "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "GLU": -3.5,
    "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5,
}


@dataclass
class _Residue:
    chain: str
    res_seq: int
    res_name: str
    ca_coord: np.ndarray
    kd_score: float
    is_hydrophobic: bool
    is_surface: bool = False


class AggregationAnalyzer:
    """Detect surface hydrophobic patches that indicate aggregation propensity."""

    TOOL_NAME = "aggregation"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if config is None:
            try:
                config = load_config()
            except Exception:
                config = {}
        self.config = config

        agg_cfg = config.get("aggregation", {})
        self.neighbor_radius = agg_cfg.get("neighbor_radius_A", 10.0)
        self.neighbor_max = agg_cfg.get("neighbor_count_surface_max", 16)
        self.cluster_distance = agg_cfg.get("cluster_distance_A", 8.0)
        self.min_patch_size = agg_cfg.get("min_patch_size", 3)
        self.patch_size_ref = agg_cfg.get("patch_size_ref", 15)
        self.fraction_ref = agg_cfg.get("fraction_ref", 0.45)
        self.count_ref = agg_cfg.get("count_ref", 5)

    def analyze(self, pdb_path: str | Path) -> ToolResult:
        """Analyze aggregation propensity of a protein structure.

        Args:
            pdb_path: Path to a PDB file.

        Returns:
            ToolResult with aggregation metrics.
        """
        pdb_path = Path(pdb_path)
        if not pdb_path.is_file():
            return self._error(f"PDB file not found: {pdb_path}")

        try:
            residues = self._parse_pdb(pdb_path)
        except Exception as exc:
            return self._error(f"Failed to parse PDB: {exc}")

        if not residues:
            return self._error("No residues found in PDB file.")

        self._identify_surface(residues)

        surface_residues = [r for r in residues if r.is_surface]
        if not surface_residues:
            return ToolResult(
                tool_name=self.TOOL_NAME,
                success=True,
                metrics={
                    "aggregation_score": 0.0,
                    "n_hydrophobic_patches": 0,
                    "largest_patch_size": 0,
                    "exposed_hydrophobic_fraction": 0.0,
                },
                error=None,
            )

        hydrophobic_surface = [r for r in surface_residues if r.is_hydrophobic]
        patches = self._cluster_hydrophobic(hydrophobic_surface)
        metrics = self._compute_score(
            patches, len(surface_residues), len(hydrophobic_surface),
        )

        return ToolResult(
            tool_name=self.TOOL_NAME,
            success=True,
            metrics=metrics,
            error=None,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_pdb(self, pdb_path: Path) -> list[_Residue]:
        """Extract one CA atom per residue from PDB ATOM records."""
        seen: dict[tuple[str, int], _Residue] = {}

        with open(pdb_path) as fh:
            for line in fh:
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                atom_name = line[12:16].strip()
                if atom_name != "CA":
                    continue

                res_name = line[17:20].strip()
                chain = line[21]
                try:
                    res_seq = int(line[22:26].strip())
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except (ValueError, IndexError):
                    continue

                key = (chain, res_seq)
                if key in seen:
                    continue

                kd = KYTE_DOOLITTLE.get(res_name, 0.0)
                seen[key] = _Residue(
                    chain=chain,
                    res_seq=res_seq,
                    res_name=res_name,
                    ca_coord=np.array([x, y, z]),
                    kd_score=kd,
                    is_hydrophobic=kd > 0.0,
                )

        return list(seen.values())

    def _identify_surface(self, residues: list[_Residue]) -> None:
        """Mark surface residues using CA neighbor-count heuristic.

        Residues with fewer than ``self.neighbor_max`` CA neighbors
        within ``self.neighbor_radius`` angstroms are classified as
        surface-exposed.
        """
        coords = np.array([r.ca_coord for r in residues])
        # Pairwise squared distances (memory-efficient for < ~5000 residues).
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        dist_sq = (diff ** 2).sum(axis=-1)
        radius_sq = self.neighbor_radius ** 2

        for i, residue in enumerate(residues):
            n_neighbors = int((dist_sq[i] < radius_sq).sum()) - 1  # exclude self
            residue.is_surface = n_neighbors < self.neighbor_max

    def _cluster_hydrophobic(
        self, residues: list[_Residue],
    ) -> list[list[_Residue]]:
        """Single-linkage cluster hydrophobic surface residues."""
        n = len(residues)
        if n == 0:
            return []

        # Union-Find for single-linkage clustering.
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        coords = np.array([r.ca_coord for r in residues])
        dist_sq_cutoff = self.cluster_distance ** 2

        for i in range(n):
            for j in range(i + 1, n):
                d2 = float(((coords[i] - coords[j]) ** 2).sum())
                if d2 <= dist_sq_cutoff:
                    union(i, j)

        clusters: dict[int, list[_Residue]] = {}
        for i, res in enumerate(residues):
            root = find(i)
            clusters.setdefault(root, []).append(res)

        return [c for c in clusters.values() if len(c) >= self.min_patch_size]

    def _compute_score(
        self,
        patches: list[list[_Residue]],
        n_surface: int,
        n_hydrophobic_surface: int,
    ) -> dict[str, Any]:
        """Compute aggregation metrics from detected patches."""
        n_patches = len(patches)
        largest = max((len(p) for p in patches), default=0)
        fraction = (
            n_hydrophobic_surface / n_surface if n_surface > 0 else 0.0
        )

        raw = (
            0.5 * (largest / self.patch_size_ref)
            + 0.3 * (fraction / self.fraction_ref)
            + 0.2 * (n_patches / self.count_ref)
        )
        score = min(1.0, max(0.0, raw))

        return {
            "aggregation_score": round(score, 4),
            "n_hydrophobic_patches": n_patches,
            "largest_patch_size": largest,
            "exposed_hydrophobic_fraction": round(fraction, 4),
        }

    def _error(self, message: str) -> ToolResult:
        return ToolResult(
            tool_name=self.TOOL_NAME,
            success=False,
            metrics={},
            error=message,
        )
