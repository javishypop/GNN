#!/usr/bin/env python3
"""
AutoDock Vina Validation Workflow with PyRosetta
Full-atom mutagenesis for realistic binding energies
"""

# Suppress warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STEP 0: Install dependencies
# ============================================================================
import subprocess
import sys

print("Installing required packages...")
packages = ['biopython', 'rdkit', 'vina', 'meeko', 'openbabel-wheel', 'pandas', 'pyrosetta']
for pkg in packages:
    print(f"Installing {pkg}...")
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])
print("✅ All packages installed\n")

# ============================================================================
# STEP 1: Download NDM-1 structure
# ============================================================================
print("STEP 1: Downloading NDM-1 structure...")
from Bio.PDB import PDBList
import os

pdbl = PDBList()
pdbl.retrieve_pdb_file('3SPU', file_format='pdb', pdir='.')
os.rename('pdb3spu.ent', '3SPU.pdb')
print("✅ Downloaded NDM-1 structure (3SPU)\n")

# ============================================================================
# STEP 2: Initialize PyRosetta and clean structure
# ============================================================================
print("STEP 2: Initializing PyRosetta...")
import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
from pyrosetta.rosetta.protocols.minimization_packing import MinMover, PackRotamersMover
from pyrosetta.rosetta.core.pack.task import TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import RestrictToRepacking

# Initialize PyRosetta with options
pyrosetta.init(
    "-ignore_unrecognized_res -ignore_waters -mute all",
    silent=True
)
print("✅ PyRosetta initialized\n")

# ============================================================================
# STEP 3: Create mutant structures with PyRosetta
# ============================================================================
print("STEP 3: Creating mutant structures with full-atom modeling...")

def create_mutant(input_pdb, position, new_aa, output_name):
    """
    Create a mutant structure with PyRosetta
    position: residue number (1-indexed)
    new_aa: single letter code (e.g., 'V' for valine)
    """
    # Load structure
    pose = pose_from_pdb(input_pdb)
    
    # Find the actual residue index (accounting for chain breaks)
    pdb_info = pose.pdb_info()
    rosetta_resnum = pdb_info.pdb2pose('A', position)
    
    if rosetta_resnum == 0:
        print(f"⚠️  Warning: Residue {position} not found in chain A")
        return False
    
    # Perform mutation
    mutator = MutateResidue(rosetta_resnum, new_aa)
    mutator.apply(pose)
    
    # Repack surrounding residues (8Å shell)
    task_factory = TaskFactory()
    task_factory.push_back(RestrictToRepacking())
    
    pack_mover = PackRotamersMover()
    pack_mover.task_factory(task_factory)
    pack_mover.apply(pose)
    
    # Energy minimization
    scorefxn = pyrosetta.get_fa_scorefxn()
    min_mover = MinMover()
    min_mover.score_function(scorefxn)
    min_mover.apply(pose)
    
    # Save structure
    pose.dump_pdb(output_name)
    
    return True

# Clean and save WT structure
pose_wt = pose_from_pdb('3SPU.pdb')
pose_wt.dump_pdb('WT.pdb')
print("✅ Saved wild-type structure")

# Create mutations
mutations = [
    (189, 'V', 'H189V'),
    (124, 'L', 'D124L'),
    (122, 'V', 'H122V')
]

for position, new_aa, name in mutations:
    success = create_mutant('WT.pdb', position, new_aa, f'{name}.pdb')
    if success:
        print(f"✅ Created {name} mutant with full side chains")
    else:
        print(f"❌ Failed to create {name}")

print()

# ============================================================================
# STEP 4: Create meropenem ligand
# ============================================================================
print("STEP 4: Creating meropenem ligand...")
from rdkit import Chem
from rdkit.Chem import AllChem

# Meropenem SMILES (with stereochemistry)
meropenem_smiles = "C[C@@H]1[C@@H](C(=O)N2[C@H](C(C2=O)SC1)C(=O)O)[C@@H](C)O"
mol = Chem.MolFromSmiles(meropenem_smiles)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol, randomSeed=42)
AllChem.MMFFOptimizeMolecule(mol)
Chem.MolToPDBFile(mol, 'meropenem.pdb')
print("✅ Prepared meropenem ligand\n")

# ============================================================================
# STEP 5: Prepare PDBQT files
# ============================================================================
print("STEP 5: Preparing PDBQT files...")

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
# STEP 6: Calculate active site center
# ============================================================================
print("STEP 6: Calculating active site center...")
import numpy as np
from Bio.PDB import PDBParser

parser = PDBParser(QUIET=True)
structure = parser.get_structure("NDM1", "WT.pdb")

# Zinc-binding active site residues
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
# Convert to Python float for Vina
center_x, center_y, center_z = float(center_x), float(center_y), float(center_z)

print(f"Active site center: ({center_x:.2f}, {center_y:.2f}, {center_z:.2f})\n")

# ============================================================================
# STEP 7: Run AutoDock Vina docking
# ============================================================================
print("STEP 7: Running AutoDock Vina docking with full-atom structures...")
from vina import Vina
import pandas as pd

results = []

for variant in variants:
    print(f"\n🔬 Docking {variant}...")
    
    v = Vina(sf_name='vina')
    v.set_receptor(f'{variant}.pdbqt')
    v.set_ligand_from_file('meropenem.pdbqt')
    v.compute_vina_maps(center=[center_x, center_y, center_z], box_size=[20, 20, 20])
    v.dock(exhaustiveness=32, n_poses=20)
    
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
# STEP 8: Display results
# ============================================================================
print("\n" + "="*80)
print("BINDING ENERGY VALIDATION - NDM-1 MUTATIONS (PyRosetta Full-Atom)")
print("="*80)
df = pd.DataFrame(results)
print(df.to_string(index=False))
print("\n" + "="*80)
print("✅ Full-atom validation complete!")
print("="*80)

df.to_csv('docking_results_pyrosetta.csv', index=False)
print("\n💾 Results saved to docking_results_pyrosetta.csv")

# Summary statistics
print("\n📊 Summary:")
print(f"   WT binding energy: {wt_energy:.2f} kcal/mol")
print(f"   Number of resistance mutations (ΔΔG > 0.5): {sum(1 for r in results if r['ΔΔG vs WT (kcal/mol)'] > 0.5)}")
print(f"   Average ΔΔG for mutants: {np.mean([r['ΔΔG vs WT (kcal/mol)'] for r in results[1:]]):.2f} kcal/mol")
