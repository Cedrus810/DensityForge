"""MMFF geometries for the benchmark set (run once with an RDKit environment)."""
import json
import sys

from rdkit import Chem
from rdkit.Chem import AllChem

SMILES = {"water": "O", "methanol": "CO", "formamide": "NC=O", "acetate": "CC(=O)[O-]",
          "methylammonium": "C[NH3+]", "acetonitrile": "CC#N", "imidazole": "c1c[nH]cn1",
          "thiophene": "c1ccsc1", "chlorobenzene": "Clc1ccccc1", "nitromethane": "C[N+](=O)[O-]",
          "dmso": "CS(C)=O", "fluoromethane": "CF"}
out = {}
for name, smiles in SMILES.items():
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    xyz = mol.GetConformer().GetPositions().round(6).tolist()
    out[name] = {"charge": Chem.GetFormalCharge(mol), "smiles": smiles,
                 "atoms": [[a.GetSymbol(), p] for a, p in zip(mol.GetAtoms(), xyz)]}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print({k: len(v["atoms"]) for k, v in out.items()})
