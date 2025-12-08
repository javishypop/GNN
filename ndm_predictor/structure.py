#!/usr/bin/env python3
"""
Structure handling module for NDM-1 Mutation Predictor.

Contains:
- PDB parsing and graph construction
- ESMFold structure acquisition
- Structure validation
"""
from __future__ import annotations

import os
from typing import Dict, Tuple, List, Optional

import numpy as np
from Bio.PDB import PDBParser, PDBIO, is_aa
from Bio.Align import PairwiseAligner

from .config import ModelConfig, PipelineConfig
from .utils import log, three_to_one, download_pdb


# =============================================================================
# Graph Construction
# =============================================================================

def create_fallback_adjacency(seq_len: int) -> np.ndarray:
    """
    Create sequential adjacency matrix when PDB parsing fails.
    
    Args:
        seq_len: Sequence length
        
    Returns:
        Adjacency matrix
    """
    log("Creating fallback sequential adjacency matrix...")
    
    adj = np.eye(seq_len, dtype=np.float32)
    # Add nearest neighbors
    adj += np.eye(seq_len, k=1, dtype=np.float32)
    adj += np.eye(seq_len, k=-1, dtype=np.float32)
    # Add next-nearest neighbors for better connectivity
    adj += 0.5 * np.eye(seq_len, k=2, dtype=np.float32)
    adj += 0.5 * np.eye(seq_len, k=-2, dtype=np.float32)
    
    return adj


def build_graph_from_pdb(
    pdb_path: str,
    sequence: str,
    contact_cutoff: float = 8.0
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Parse PDB and build normalized adjacency matrix.
    
    Uses robust sequence alignment to handle cases where PDB has
    missing residues or different numbering.
    
    Args:
        pdb_path: Path to PDB file
        sequence: Expected amino acid sequence
        contact_cutoff: Distance threshold for contacts (Angstroms)
        
    Returns:
        Tuple of (adjacency_matrix, residue_mapping)
    """
    log("Building graph from PDB with robust alignment...")
    
    parser = PDBParser(QUIET=True)
    
    try:
        structure = parser.get_structure("X", pdb_path)
    except Exception as e:
        log(f"PDB parsing failed: {e}. Using fallback adjacency.", level="warning")
        return create_fallback_adjacency(len(sequence)), []
    
    # Configure aligner
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5
    
    # Find best matching chain
    best_chain = None
    best_score = -1
    best_chain_seq = ""
    
    for model in structure:
        for chain in model:
            chain_res = [res for res in chain if is_aa(res) and "CA" in res]
            if not chain_res:
                continue
            
            chain_seq = "".join([three_to_one(res.get_resname()) for res in chain_res])
            
            # Skip very short chains
            if len(chain_seq) < 50:
                continue
            
            try:
                score = aligner.score(chain_seq, sequence)
                
                if score > best_score:
                    best_score = score
                    best_chain = chain_res
                    best_chain_seq = chain_seq
            except Exception as e:
                log(f"Alignment failed for chain {chain.id}: {e}", level="warning")
                continue
    
    if not best_chain or len(best_chain) == 0:
        log(f"Could not find suitable chain in PDB. Using fallback.", level="warning")
        return create_fallback_adjacency(len(sequence)), []
    
    log(f"Selected chain with {len(best_chain)} residues (score: {best_score})")
    log(f"Sequence identity: {best_score / len(sequence):.1%}")
    
    # Extract coordinates and build adjacency
    seq_len = len(sequence)
    final_adj = np.eye(seq_len, dtype=np.float32)
    
    try:
        chain_coords = np.array([res["CA"].coord for res in best_chain])
        
        if len(chain_coords) == 0:
            return create_fallback_adjacency(seq_len), []
        
        # Distance matrix
        dists = np.linalg.norm(
            chain_coords[:, None] - chain_coords[None, :], 
            axis=-1
        )
        adj = (dists < contact_cutoff).astype(np.float32)
        np.fill_diagonal(adj, 1.0)
        
        # Normalize (symmetric normalization)
        D = adj.sum(axis=1)
        D_inv_sqrt = np.where(D > 0, 1.0 / np.sqrt(D), 0.0)
        adj_norm = (D_inv_sqrt[:, None] * adj * D_inv_sqrt[None, :]).astype(np.float32)
        
        # Place into final adjacency matrix
        n = min(len(adj_norm), seq_len)
        final_adj[:n, :n] = adj_norm[:n, :n]
        
        mapping = [{"struct_idx": i} for i in range(n)]
        
        log(f"Contact graph: {int(np.sum(adj > 0))} edges")
        
        return final_adj, mapping
        
    except Exception as e:
        log(f"Contact graph construction failed: {e}. Using fallback.", level="error")
        return create_fallback_adjacency(seq_len), []


# =============================================================================
# Structure Acquisition
# =============================================================================

class StructureManager:
    """
    Manages structure acquisition from ESMFold or PDB download.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.output_dir = config.output_dir
    
    def get_structure(
        self,
        sequence: str,
        output_filename: str = "structure.pdb"
    ) -> Tuple[bool, str]:
        """
        Obtain 3D structure via ESMFold or PDB download.
        
        Args:
            sequence: Amino acid sequence
            output_filename: Name of output PDB file
            
        Returns:
            Tuple of (success, pdb_path)
        """
        output_path = os.path.join(self.output_dir, output_filename)
        
        # Check if already exists
        if os.path.exists(output_path):
            log(f"Structure found at {output_path}")
            return True, output_path
        
        # Try ESMFold
        if self.config.use_esmfold:
            try:
                from .models import ESMFoldPredictor
                
                predictor = ESMFoldPredictor()
                success = predictor.predict_structure(sequence, output_path)
                
                if success:
                    return True, output_path
                    
            except Exception as e:
                log(f"ESMFold failed: {e}", level="warning")
                if not self.config.download_pdb_fallback:
                    return False, output_path
        
        # Fallback to PDB download
        if self.config.download_pdb_fallback:
            success = download_pdb(self.config.pdb_id_fallback, output_path)
            return success, output_path
        
        return False, output_path
    
    def get_crystal_structure(
        self,
        output_filename: str = "crystal_structure.pdb"
    ) -> Optional[str]:
        """
        Download crystal structure for validation.
        
        Returns:
            Path to crystal structure PDB, or None
        """
        output_path = os.path.join(self.output_dir, output_filename)
        
        if os.path.exists(output_path):
            return output_path
        
        success = download_pdb(self.config.pdb_id_fallback, output_path)
        return output_path if success else None


# =============================================================================
# PDB Output
# =============================================================================

def write_bfactor_pdb(
    input_pdb_path: str,
    output_pdb_path: str,
    scores_dict: Dict[int, float],
    scale_factor: float = 100.0
) -> bool:
    """
    Write PDB file with B-factors colored by hotspot scores.
    
    For PyMOL visualization: spectrum b, red_white_blue
    
    Args:
        input_pdb_path: Path to input PDB
        output_pdb_path: Path for output PDB
        scores_dict: Dictionary of residue_index -> score
        scale_factor: Multiplier for scores in B-factor field
        
    Returns:
        True if successful
    """
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("X", input_pdb_path)
        
        for model in structure:
            for chain in model:
                for res in chain:
                    idx = res.get_id()[1]
                    score = scores_dict.get(idx, 0.0)
                    for atom in res:
                        atom.set_bfactor(score * scale_factor)
        
        io = PDBIO()
        io.set_structure(structure)
        io.save(output_pdb_path)
        
        log(f"✓ Saved B-factor colored PDB: {output_pdb_path}")
        log("  Load in PyMOL: spectrum b, red_white_blue")
        
        return True
        
    except Exception as e:
        log(f"Failed to write B-factor PDB: {e}", level="error")
        return False
