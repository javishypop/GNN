#!/usr/bin/env python3
"""
Configuration module for NDM-1 Mutation Predictor.

Centralizes all configuration settings, constants, and hyperparameters
for easy modification and reproducibility.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path


@dataclass
class ModelConfig:
    """GNN and ESM model hyperparameters."""
    
    # GNN Architecture
    gnn_hidden: int = 128
    gnn_heads: int = 8
    gnn_dropout: float = 0.3
    gnn_layers: int = 2
    
    # Training
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    epochs: int = 500
    patience: int = 50
    batch_size: int = 2
    
    # Ensemble
    n_ensemble_models: int = 5
    n_folds: int = 5
    
    # Feature Engineering
    pca_components: int = 32
    umap_neighbors: int = 15
    contact_cutoff: float = 8.0  # Angstroms


@dataclass
class PipelineConfig:
    """Pipeline execution settings."""
    
    # Directories
    output_dir: str = "output"
    cache_dir: str = "esm_cache"
    
    # Structure settings
    use_esmfold: bool = True
    download_pdb_fallback: bool = True
    pdb_id_fallback: str = "3SPU"
    validate_structure_rmsd: bool = True
    
    # Analysis settings
    use_msa_conservation: bool = True
    n_permutations: int = 100
    
    # Scoring weights
    l2_weight: float = 0.6
    gnn_weight: float = 0.4
    
    # Random seed
    seed: int = 42
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)


@dataclass
class SequenceData:
    """NDM-1 sequence data and variants."""
    
    # NDM-1 Baseline Sequence (270 AA)
    baseline_name: str = "NDM-1"
    baseline_sequence: str = (
        "MELPNIMHPVAKLSTALAAALMLSGCMPGEIRPTIGQQMETGDQRFGDLVFRQLAPNVWQHTSYLDMPGFGAVASNGLIVRDGGRVLVVDTAWTDDQTAQILNWIKQEINLPVALAVVTHAHQDKMGGMDALHAAGIATYANALSNQLAPQEGMVAAQHSLTFAANGWVEPATAPNFGPLKVFYPGPGHTSDNITVGIDGTDIAFGGCLIKDSKAKSLGNLGDADTEHYAASARAFGAAFPKASMIVMSHSAPDSRAAITHTARMADKLR"
    )
    
    # Known active site residues (1-based) - Zinc-binding and catalytic residues
    active_site_residues: List[int] = field(
        default_factory=lambda: [120, 122, 124, 189, 208, 250]
    )
    
    @property
    def sequence_length(self) -> int:
        return len(self.baseline_sequence)
    
    def get_ndm_variants(self) -> Dict[str, str]:
        """Return dictionary of NDM variant sequences."""
        seq = self.baseline_sequence
        return {
            self.baseline_name: seq,
            "NDM-2": seq[:36] + "V" + seq[37:],      # P37V
            "NDM-3": seq[:63] + "L" + seq[64:],      # D64L
            "NDM-4": seq[:153] + "L" + seq[154:],    # M154L
            "NDM-5": seq[:87] + "L" + seq[88:],      # V88L
            "NDM-6": seq[:87] + "L" + seq[88:153] + "L" + seq[154:],  # V88L + M154L
            "NDM-7": seq[:63] + "L" + seq[64:153] + "L" + seq[154:],  # D64L + M154L
            "NDM-9": seq[:97] + "L" + seq[98:],      # E98L
        }


# Experimental MIC data (µg/mL) for carbapenem resistance
# Higher MIC = stronger resistance (King et al. 2011, Hornsey et al. 2011)
EXPERIMENTAL_MIC: Dict[str, Dict[str, int]] = {
    "NDM-1": {"meropenem": 32, "imipenem": 16},
    "NDM-2": {"meropenem": 32, "imipenem": 16},
    "NDM-4": {"meropenem": 64, "imipenem": 32},
    "NDM-5": {"meropenem": 128, "imipenem": 64},
    "NDM-6": {"meropenem": 128, "imipenem": 64},
    "NDM-7": {"meropenem": 64, "imipenem": 32},
}

# Physicochemical properties for each amino acid
AA_PROPERTIES: Dict[str, Dict[str, float]] = {
    'A': {'hydrophobicity': 1.8, 'charge': 0, 'size': 89, 'polarity': 0},
    'R': {'hydrophobicity': -4.5, 'charge': 1, 'size': 174, 'polarity': 1},
    'N': {'hydrophobicity': -3.5, 'charge': 0, 'size': 132, 'polarity': 1},
    'D': {'hydrophobicity': -3.5, 'charge': -1, 'size': 133, 'polarity': 1},
    'C': {'hydrophobicity': 2.5, 'charge': 0, 'size': 121, 'polarity': 0},
    'Q': {'hydrophobicity': -3.5, 'charge': 0, 'size': 146, 'polarity': 1},
    'E': {'hydrophobicity': -3.5, 'charge': -1, 'size': 147, 'polarity': 1},
    'G': {'hydrophobicity': -0.4, 'charge': 0, 'size': 75, 'polarity': 0},
    'H': {'hydrophobicity': -3.2, 'charge': 0.5, 'size': 155, 'polarity': 1},
    'I': {'hydrophobicity': 4.5, 'charge': 0, 'size': 131, 'polarity': 0},
    'L': {'hydrophobicity': 3.8, 'charge': 0, 'size': 131, 'polarity': 0},
    'K': {'hydrophobicity': -3.9, 'charge': 1, 'size': 146, 'polarity': 1},
    'M': {'hydrophobicity': 1.9, 'charge': 0, 'size': 149, 'polarity': 0},
    'F': {'hydrophobicity': 2.8, 'charge': 0, 'size': 165, 'polarity': 0},
    'P': {'hydrophobicity': -1.6, 'charge': 0, 'size': 115, 'polarity': 0},
    'S': {'hydrophobicity': -0.8, 'charge': 0, 'size': 105, 'polarity': 1},
    'T': {'hydrophobicity': -0.7, 'charge': 0, 'size': 119, 'polarity': 1},
    'W': {'hydrophobicity': -0.9, 'charge': 0, 'size': 204, 'polarity': 0},
    'Y': {'hydrophobicity': -1.3, 'charge': 0, 'size': 181, 'polarity': 1},
    'V': {'hydrophobicity': 4.2, 'charge': 0, 'size': 117, 'polarity': 0},
}

# Substitution Map for Suggestions (Conservative + Chemically Interesting)
SUBSTITUTION_MAP: Dict[str, List[str]] = {
    "A": ["V", "S", "G"], "R": ["K", "H", "Q"], "N": ["D", "Q", "H"],
    "D": ["E", "N", "H"], "C": ["S", "A", "M"], "Q": ["N", "E", "H"],
    "E": ["D", "Q", "K"], "G": ["A", "S", "P"], "H": ["R", "N", "Q"],
    "I": ["L", "V", "M"], "L": ["I", "V", "M"], "K": ["R", "Q", "E"],
    "M": ["L", "I", "V"], "F": ["Y", "W", "L"], "P": ["A", "G", "S"],
    "S": ["T", "A", "C"], "T": ["S", "V", "A"], "W": ["Y", "F", "L"],
    "Y": ["F", "W", "H"], "V": ["I", "L", "A"]
}


def get_default_config() -> tuple[ModelConfig, PipelineConfig, SequenceData]:
    """Return default configuration objects."""
    return ModelConfig(), PipelineConfig(), SequenceData()
