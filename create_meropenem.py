#!/usr/bin/env python3
"""
Create meropenem ligand structure from SMILES for docking validation
"""

from rdkit import Chem
from rdkit.Chem import AllChem

print("Creating meropenem structure from SMILES...")

# Meropenem SMILES from PubChem (CID: 441130) with correct stereochemistry
meropenem_smiles = "C[C@@H]1[C@@H](C(=O)N2[C@H](C(C2=O)SC1)C(=O)O)[C@@H](C)O"

# Create molecule from SMILES
mol = Chem.MolFromSmiles(meropenem_smiles)
if mol is None:
    print("❌ Failed to create molecule from SMILES")
    exit(1)

# Add hydrogens
mol = Chem.AddHs(mol)

# Generate 3D coordinates
print("Generating 3D coordinates...")
AllChem.EmbedMolecule(mol, randomSeed=42)
AllChem.MMFFOptimizeMolecule(mol, maxIters=200)

# Save as PDB
Chem.MolToPDBFile(mol, 'meropenem.pdb')
print("✅ Created meropenem.pdb")

# Also save as MOL2 for better compatibility
Chem.MolToMolFile(mol, 'meropenem.mol')
print("✅ Created meropenem.mol")

print("\nMeropenem structure ready for docking validation!")
