import importlib.util
from pathlib import Path

import numpy as np


def _module(name):
    path = Path(__file__).resolve().parents[2] / "experiments" / "2026-12-24_atom_centered" / name
    spec = importlib.util.spec_from_file_location(f"densityforge_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dihedral_rotation_preserves_internal_geometry():
    module = _module("conformations.py")
    cases = module.conformers()
    for cases_for_molecule in cases.values():
        reference = np.array([atom[1] for atom in cases_for_molecule[0]])
        for atoms in cases_for_molecule[1:]:
            coords = np.array([atom[1] for atom in atoms])
            np.testing.assert_allclose(np.linalg.norm(coords[0] - coords[1]),
                                       np.linalg.norm(reference[0] - reference[1]), atol=1e-12)
        assert any(not np.allclose(np.array(cases_for_molecule[0][i][1]),
                                   np.array(cases_for_molecule[1][i][1]))
                   for i in range(len(cases_for_molecule[0])))


def test_generated_reference_metadata_matches_files():
    import json
    root = Path(__file__).resolve().parents[2] / "reference" / "generated_atomic_densities"
    metadata = json.loads((root / "metadata.json").read_text())
    files = sorted(root.glob("c2_*.txt"))
    assert len(files) == len(metadata["ions"]) == 35
    assert {entry["file"] for entry in metadata["ions"]} == {path.name for path in files}
    assert max(abs(entry["tail_fraction"]) for entry in metadata["ions"]) < 0.2
    for path in files:
        fields = path.stem.split("_")
        text = path.read_text()
        assert int(text.split("atomic number =")[1].split()[0]) == int(fields[1])
        assert int(text.split("electron count =")[1].split()[0]) == int(fields[3])
        assert int(text.split("net charge =")[1].split()[0]) == int(fields[1]) - int(fields[3])
