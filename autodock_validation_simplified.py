#!/usr/bin/env python3
"""
AutoDock Vina Validation Workflow for NDM-1 Mutations (Simplified - No PyMOL)
Complete pipeline for validating mutation predictions
"""

# ============================================================================
# STEP 0: Install dependencies
# ============================================================================
import subprocess
import sys

print("Installing required packages...")
packages = ['gemmi', 'biopython', 'rdkit', 'vina', 'meeko', 'openbabel-wheel', 'pandas']
for pkg in packages:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])
print("✅ All packages installed\n")

# ============================================================================
# STEP 1: Download NDM-1 structure
# ============================================================================
print("STEP 1: Downloading NDM-1 structure...")
from Bio.PDB import PDBList, PDBIO, Select
import os

pdbl = PDBList()
pdbl.retrieve_pdb_file('3SPU', file_format='pdb', pdir='.')
os.rename('pdb3spu.ent', '3SPU.pdb')
print("✅ Downloaded NDM-1 structure (3SPU)\n")

# ============================================================================
# STEP 2: Create mutant structures using BioPython
# ============================================================================
print("STEP 2: Creating mutant structures using BioPython...")
print("⚠️  WARNING: This approach only modifies backbone - side chains are removed!")
print("    Results will NOT be accurate for real binding energy predictions.")
print("    Use PyRosetta version (autodock_validation_pyrosetta.py) for accurate results.\n")
from Bio.PDB import PDBParser, PDBIO, Select
from Bio.PDB.Polypeptide import three_to_one, one_to_three

parser = PDBParser(QUIET=True)
structure = parser.get_structure("NDM1", "3SPU.pdb")

# Remove water
class NoWaterSelect(Select):
    def accept_residue(self, residue):
        return residue.get_id()[0] == ' '  # Only keep standard residues

# Save clean WT
io = PDBIO()
io.set_structure(structure)
io.save("WT.pdb", NoWaterSelect())
print("✅ Saved wild-type structure")

mutations = [
    ('H189V', 189, 'VAL'),
    ('D124L', 124, 'LEU'),
    ('H122V', 122, 'VAL')
]

for mut_name, position, new_res in mutations:
    # Load fresh structure for each mutation
    structure = parser.get_structure("NDM1", "3SPU.pdb")
    
    # Find and rename the residue
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.get_id()[1] == position:
                    # Change residue name (simple approach - keeps backbone)
                    residue.resname = new_res
                    # Remove side chain atoms (keep only backbone N, CA, C, O)
                    atoms_to_remove = []
                    for atom in residue:
                        if atom.get_name() not in ['N', 'CA', 'C', 'O']:
                            atoms_to_remove.append(atom.get_id())
                    for atom_id in atoms_to_remove:
                        residue.detach_child(atom_id)
    
    # Save mutant
    io = PDBIO()
    io.set_structure(structure)
    io.save(f"{mut_name}.pdb", NoWaterSelect())
    print(f"✅ Created {mut_name} mutant (backbone only)")

print()

# ============================================================================
# STEP 3: Create meropenem ligand
# ============================================================================
print("STEP 3: Creating meropenem ligand...")
from rdkit import Chem
from rdkit.Chem import AllChem

# Meropenem SMILES
meropenem_smiles = "C[C@@H]1[C@@H](C(=O)N2[C@H](C(C2=O)SC1)C(=O)O)[C@@H](C)O"
mol = Chem.MolFromSmiles(meropenem_smiles)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol, randomSeed=42)
AllChem.MMFFOptimizeMolecule(mol)
Chem.MolToPDBFile(mol, 'meropenem.pdb')
print("✅ Prepared meropenem ligand\n")

# ============================================================================
# STEP 4: Prepare PDBQT files
# ============================================================================
print("STEP 4: Preparing PDBQT files...")

variants = ['WT', 'H189V', 'D124L', 'H122V']

# Prepare receptors with OpenBabel
for variant in variants:
    result = subprocess.run(
        ['obabel', f'{variant}.pdb', '-O', f'{variant}.pdbqt', '-xr'],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print(f"✅ Prepared {variant} receptor")

# Prepare ligand with meeko
from meeko import MoleculePreparation, PDBQTWriterLegacy

mol_ligand = Chem.MolFromSmiles(meropenem_smiles)
mol_ligand = Chem.AddHs(mol_ligand)
AllChem.EmbedMolecule(mol_ligand, randomSeed=42)

preparator = MoleculePreparation()
preparator.prepare(mol_ligand)
pdbqt_output = PDBQTWriterLegacy.write_string(preparator.setup)
if isinstance(pdbqt_output, tuple):
    pdbqt_output = pdbqt_output[0]
with open('meropenem.pdbqt', 'w') as f:
    f.write(pdbqt_output)
print("✅ Prepared ligand\n")

# ============================================================================
# STEP 5: Calculate active site center
# ============================================================================
print("STEP 5: Calculating active site center...")
import numpy as np

structure = parser.get_structure("NDM1", "WT.pdb")
active_site_residues = [120, 122, 124, 189, 208, 250]
coords = []

for model in structure:
    for chain in model:
        for residue in chain:
            if residue.get_id()[1] in active_site_residues:
                if 'CA' in residue:
                    coords.append(residue['CA'].get_coord())

coords = np.array(coords)
center_x, center_y, center_z = coords.mean(axis=0)
print(f"Active site center: ({center_x:.2f}, {center_y:.2f}, {center_z:.2f})\n")

# ============================================================================
# STEP 6: Run AutoDock Vina docking
# ============================================================================
print("STEP 6: Running AutoDock Vina docking...")
from vina import Vina
import pandas as pd

results = []
wt_energy = None

for variant in variants:
    print(f"\n🔬 Docking {variant}...")
    
    v = Vina(sf_name='vina')
    v.set_receptor(f'{variant}.pdbqt')
    v.set_ligand_from_file('meropenem.pdbqt')
    v.compute_vina_maps(center=[center_x, center_y, center_z], box_size=[20, 20, 20])
    v.dock(exhaustiveness=16, n_poses=10)
    
    energy = v.score()[0]
    v.write_poses(f'{variant}_docked.pdbqt', n_poses=1, overwrite=True)
    
    # Calculate ΔΔG relative to WT
    if variant == 'WT':
        wt_energy = energy
        ddg = 0.0
    else:
        ddg = energy - wt_energy
    
    results.append({
        'Variant': variant,
        'Binding Energy (kcal/mol)': round(energy, 2),
        'ΔΔG vs WT (kcal/mol)': round(ddg, 2),
        'Interpretation': 'Wild-type reference' if variant == 'WT' else 
                         ('Resistance (weaker binding)' if ddg > 0.5 else 
                          'Increased affinity' if ddg < -0.5 else 
                          'Similar affinity')
    })
    print(f"✅ {variant}: {energy:.2f} kcal/mol (ΔΔG = {ddg:+.2f})")

# ============================================================================
# STEP 7: Display results
# ============================================================================
print("\n" + "="*70)
print("BINDING ENERGY COMPARISON - NDM-1 MUTATION VALIDATION")
print("="*70)
df = pd.DataFrame(results)
print(df.to_string(index=False))
print("\n" + "="*70)
print("✅ Validation complete!")
print("="*70)

df.to_csv('docking_results.csv', index=False)
print("\n💾 Results saved to docking_results.csv")
