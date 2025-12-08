#!/usr/bin/env python3
"""
Utility functions for NDM-1 Mutation Predictor.

Contains helper functions for:
- Logging and output
- Sequence operations
- Memory management
- Feature extraction
"""
from __future__ import annotations

import gc
import io
import logging
import sys
import urllib.request
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Any

import numpy as np
import torch
from Bio.Data import IUPACData
from Bio.Align import PairwiseAligner

from .config import AA_PROPERTIES, PipelineConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger("ndm_predictor")


# =============================================================================
# Logging Utilities
# =============================================================================

def log(msg: str, level: str = "info") -> None:
    """Log a message with the appropriate level."""
    getattr(logger, level)(msg)


def log_step(step_num: int, total_steps: int, description: str) -> None:
    """Log a pipeline step with formatting."""
    logger.info(f"\n[STEP {step_num}/{total_steps}] {description}...")


# =============================================================================
# Context Managers
# =============================================================================

@contextmanager
def suppress_stderr():
    """Temporarily suppress stderr output (useful for noisy library imports)."""
    old_stderr = sys.stderr
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        sys.stderr = old_stderr


@contextmanager
def gpu_memory_context():
    """Context manager to ensure GPU memory is cleared after operations."""
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()


# =============================================================================
# Decorators
# =============================================================================

def memory_efficient(func: Callable) -> Callable:
    """Decorator to ensure GPU memory is cleared after function execution."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
    return wrapper


def torch_no_grad(func: Callable) -> Callable:
    """Decorator to run function in torch.no_grad() context."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            return func(*args, **kwargs)
    return wrapper


# =============================================================================
# Sequence Utilities
# =============================================================================

def three_to_one(resname: str) -> str:
    """Convert 3-letter amino acid code to 1-letter code."""
    try:
        return IUPACData.protein_letters_3to1.get(resname.upper(), "X")
    except (AttributeError, KeyError):
        return "X"


def validate_sequence(sequence: str) -> bool:
    """Validate that a sequence contains only valid amino acid characters."""
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    return all(aa in valid_aa for aa in sequence.upper())


def calculate_shannon_entropy(sequences_dict: Dict[str, str]) -> np.ndarray:
    """
    Calculate Shannon entropy (conservation) per position from MSA.
    
    Lower entropy = more conserved = functionally important.
    
    Args:
        sequences_dict: Dictionary of sequence name -> sequence string
        
    Returns:
        Array of conservation scores (higher = more conserved)
    """
    log("Calculating Shannon entropy (conservation scores)...")
    
    seq_list = list(sequences_dict.values())
    align_len = len(seq_list[0])
    
    entropy_scores = []
    
    for pos in range(align_len):
        # Get amino acids at this position across all sequences
        aa_at_pos = [seq[pos] for seq in seq_list if pos < len(seq)]
        
        # Count frequencies
        aa_counts = Counter(aa_at_pos)
        total = len(aa_at_pos)
        
        # Calculate Shannon entropy: H = -Σ(p * log2(p))
        entropy = 0.0
        for count in aa_counts.values():
            if count > 0:
                p = count / total
                entropy -= p * np.log2(p)
        
        entropy_scores.append(entropy)
    
    # Normalize to [0, 1]: higher score = more variable = less conserved
    entropy_array = np.array(entropy_scores, dtype=np.float32)
    max_entropy = np.log2(20)  # Maximum possible entropy (20 amino acids)
    entropy_norm = entropy_array / max_entropy
    
    # Invert so higher score = more conserved (for biological intuition)
    conservation_scores = 1.0 - entropy_norm
    
    return conservation_scores


# =============================================================================
# Feature Extraction
# =============================================================================

def get_physicochemical_features(sequence: str) -> np.ndarray:
    """
    Extract physicochemical property features for each residue.
    
    Args:
        sequence: Amino acid sequence string
        
    Returns:
        Array of shape (seq_len, 4) with hydrophobicity, charge, size, polarity
    """
    features = []
    for aa in sequence:
        props = AA_PROPERTIES.get(
            aa, 
            {'hydrophobicity': 0, 'charge': 0, 'size': 0, 'polarity': 0}
        )
        features.append([
            props['hydrophobicity'], 
            props['charge'], 
            props['size'] / 200.0,  # Normalize size
            props['polarity']
        ])
    return np.array(features, dtype=np.float32)


# =============================================================================
# Alignment Utilities
# =============================================================================

def create_pairwise_aligner() -> PairwiseAligner:
    """Create a configured pairwise aligner for protein sequences."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5
    return aligner


# =============================================================================
# File I/O Utilities
# =============================================================================

def download_pdb(pdb_id: str, output_path: str) -> bool:
    """
    Download a PDB file from RCSB.
    
    Args:
        pdb_id: 4-character PDB identifier
        output_path: Path to save the downloaded file
        
    Returns:
        True if download successful, False otherwise
    """
    try:
        log(f"Downloading PDB {pdb_id} from RCSB...")
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        urllib.request.urlretrieve(url, output_path)
        log("Download successful.")
        return True
    except Exception as e:
        log(f"PDB download failed: {e}", level="error")
        return False


def save_dataframe_safely(df: Any, filepath: str, description: str = "data") -> bool:
    """
    Safely save a DataFrame to CSV with verification.
    
    Args:
        df: pandas DataFrame to save
        filepath: Output file path
        description: Description for logging
        
    Returns:
        True if save successful, False otherwise
    """
    import os
    try:
        df.to_csv(filepath, index=False)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            size = os.path.getsize(filepath)
            log(f"✓ Saved: {description} ({size:,} bytes)")
            return True
        else:
            log(f"⚠️ Failed to save: {description}", level="warning")
            return False
    except Exception as e:
        log(f"Error saving {description}: {e}", level="error")
        return False


# =============================================================================
# Device Utilities
# =============================================================================

def get_device(prefer_cuda: bool = True) -> str:
    """
    Get the best available device.
    
    Args:
        prefer_cuda: Whether to prefer CUDA if available
        
    Returns:
        Device string ('cuda' or 'cpu')
    """
    if prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_gpu_memory_info() -> Optional[Dict[str, float]]:
    """Get GPU memory usage information if CUDA is available."""
    if not torch.cuda.is_available():
        return None
    
    return {
        "allocated_gb": torch.cuda.memory_allocated() / 1e9,
        "cached_gb": torch.cuda.memory_reserved() / 1e9,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "max_cached_gb": torch.cuda.max_memory_reserved() / 1e9,
    }


def log_gpu_memory() -> None:
    """Log current GPU memory usage."""
    info = get_gpu_memory_info()
    if info:
        log(f"GPU memory - allocated: {info['allocated_gb']:.2f} GB, "
            f"cached: {info['cached_gb']:.2f} GB")


# =============================================================================
# Normalization Utilities
# =============================================================================

def normalize_array(arr: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    Normalize an array.
    
    Args:
        arr: Input array
        method: Normalization method ('minmax', 'zscore')
        
    Returns:
        Normalized array
    """
    if method == "minmax":
        min_val = arr.min()
        max_val = arr.max()
        return (arr - min_val) / (max_val - min_val + 1e-9)
    elif method == "zscore":
        return (arr - arr.mean()) / (arr.std() + 1e-9)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
