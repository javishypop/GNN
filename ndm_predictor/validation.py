#!/usr/bin/env python3
"""
Validation module for NDM-1 Mutation Predictor.

Contains:
- Structure validation (RMSD calculation)
- Statistical tests (permutation, correlation)
- Experimental data validation
- Performance metrics (ROC-AUC, PR-AUC)
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

from .config import EXPERIMENTAL_MIC
from .utils import log


# =============================================================================
# Structure Validation
# =============================================================================

def calculate_structure_rmsd(pdb_path1: str, pdb_path2: str) -> Optional[float]:
    """
    Calculate RMSD between two PDB structures.
    
    Validates ESMFold prediction accuracy against crystal structure.
    RMSD < 2.0 Å is considered excellent.
    
    Args:
        pdb_path1: Path to first PDB file
        pdb_path2: Path to second PDB file
        
    Returns:
        RMSD in Angstroms, or None if calculation fails
    """
    try:
        from Bio.PDB import PDBParser, Superimposer
        
        parser = PDBParser(QUIET=True)
        structure1 = parser.get_structure("s1", pdb_path1)
        structure2 = parser.get_structure("s2", pdb_path2)
        
        # Get CA atoms from first chain
        atoms1 = [atom for atom in structure1.get_atoms() if atom.get_name() == "CA"]
        atoms2 = [atom for atom in structure2.get_atoms() if atom.get_name() == "CA"]
        
        # Ensure same length
        min_len = min(len(atoms1), len(atoms2))
        atoms1 = atoms1[:min_len]
        atoms2 = atoms2[:min_len]
        
        if min_len == 0:
            log("No CA atoms found for RMSD calculation", level="warning")
            return None
        
        # Superimpose and calculate RMSD
        super_imposer = Superimposer()
        super_imposer.set_atoms(atoms1, atoms2)
        rmsd = super_imposer.rms
        
        return float(rmsd)
        
    except Exception as e:
        log(f"RMSD calculation failed: {e}", level="error")
        return None


# =============================================================================
# Experimental Validation
# =============================================================================

def validate_against_mic_data(
    embeddings_dict: Dict[str, np.ndarray],
    baseline_name: str = "NDM-1"
) -> Optional[Dict[str, Any]]:
    """
    Validate predictions against experimental MIC (resistance) data.
    
    Tests whether embedding distance correlates with antibiotic resistance.
    
    Args:
        embeddings_dict: Dictionary of variant name -> embedding array
        baseline_name: Name of the baseline/wildtype variant
        
    Returns:
        Dictionary with correlation statistics and data, or None
    """
    log("Validating against experimental MIC data...")
    
    if baseline_name not in embeddings_dict:
        log(f"Baseline {baseline_name} not found in embeddings", level="error")
        return None
    
    # Compute embedding distances from baseline
    baseline_emb = embeddings_dict[baseline_name].mean(axis=0)
    
    variants_with_mic = []
    embedding_distances = []
    meropenem_mics = []
    
    for variant_name, mic_data in EXPERIMENTAL_MIC.items():
        if variant_name in embeddings_dict and variant_name != baseline_name:
            var_emb = embeddings_dict[variant_name].mean(axis=0)
            dist = float(np.linalg.norm(baseline_emb - var_emb))
            
            variants_with_mic.append(variant_name)
            embedding_distances.append(dist)
            meropenem_mics.append(mic_data["meropenem"])
    
    if len(embedding_distances) < 3:
        log("Not enough variants with MIC data for correlation analysis", level="warning")
        return None
    
    # Compute correlations
    pearson_r, pearson_p = pearsonr(embedding_distances, meropenem_mics)
    spearman_r, spearman_p = spearmanr(embedding_distances, meropenem_mics)
    
    result = {
        'variants': variants_with_mic,
        'embedding_distances': embedding_distances,
        'meropenem_mics': meropenem_mics,
        'pearson_r': float(pearson_r),
        'pearson_p': float(pearson_p),
        'spearman_r': float(spearman_r),
        'spearman_p': float(spearman_p),
    }
    
    log(f"MIC validation: Pearson r = {pearson_r:.3f}, p = {pearson_p:.4f}")
    
    return result


# =============================================================================
# Correlation Statistics
# =============================================================================

def compute_correlation_statistics(
    agg_df: pd.DataFrame,
    active_site_residues: List[int]
) -> Dict[str, Optional[float]]:
    """
    Compute correlation and performance statistics.
    
    Args:
        agg_df: Aggregated results DataFrame
        active_site_residues: List of known active site positions
        
    Returns:
        Dictionary of statistics
    """
    log("Computing correlation statistics...")
    
    # Correlation between L2 and GNN scores
    pearson_corr, pearson_p = pearsonr(agg_df["L2_Norm"], agg_df["GNN_Norm"])
    spearman_corr, spearman_p = spearmanr(agg_df["L2_Norm"], agg_df["GNN_Norm"])
    
    # Correlation with combined score
    pearson_l2_combined, p_l2 = pearsonr(agg_df["L2_Norm"], agg_df["Combined_Score"])
    pearson_gnn_combined, p_gnn = pearsonr(agg_df["GNN_Norm"], agg_df["Combined_Score"])
    
    result = {
        'pearson_l2_gnn': float(pearson_corr),
        'pearson_l2_gnn_p': float(pearson_p),
        'spearman_l2_gnn': float(spearman_corr),
        'spearman_l2_gnn_p': float(spearman_p),
        'pearson_l2_combined': float(pearson_l2_combined),
        'pearson_l2_combined_p': float(p_l2),
        'pearson_gnn_combined': float(pearson_gnn_combined),
        'pearson_gnn_combined_p': float(p_gnn),
        'roc_auc_combined': None,
        'roc_auc_l2': None,
        'roc_auc_gnn': None,
        'pr_auc': None,
    }
    
    # Compute ROC-AUC for active site prediction
    y_true = np.array([
        1 if idx in active_site_residues else 0 
        for idx in agg_df["Residue_Index"]
    ])
    
    if y_true.sum() > 0 and y_true.sum() < len(y_true):
        try:
            result['roc_auc_combined'] = float(roc_auc_score(y_true, agg_df["Combined_Score"]))
            result['roc_auc_l2'] = float(roc_auc_score(y_true, agg_df["L2_Norm"]))
            result['roc_auc_gnn'] = float(roc_auc_score(y_true, agg_df["GNN_Norm"]))
            
            # Precision-Recall AUC
            precision, recall, _ = precision_recall_curve(y_true, agg_df["Combined_Score"])
            result['pr_auc'] = float(auc(recall, precision))
            
        except Exception as e:
            log(f"ROC-AUC calculation failed: {e}", level="warning")
    
    log(f"Pearson (L2 vs GNN): r = {pearson_corr:.3f}, p = {pearson_p:.4f}")
    
    return result


# =============================================================================
# Permutation Testing
# =============================================================================

def permutation_test(
    agg_df: pd.DataFrame,
    active_site_residues: List[int],
    n_permutations: int = 100,
    early_stopping: bool = True
) -> Dict[str, float]:
    """
    Statistical significance testing via permutation.
    
    Tests whether top predictions are enriched for high scores
    more than expected by chance.
    
    Args:
        agg_df: Aggregated results DataFrame (sorted by Combined_Score)
        active_site_residues: List of known active site positions
        n_permutations: Number of permutation iterations
        early_stopping: Stop early if p-value is clearly significant
        
    Returns:
        Dictionary with p-values and observed statistics
    """
    log(f"Running permutation test ({n_permutations} iterations)...")
    
    scores = agg_df["Combined_Score"].values
    active_mask = agg_df["Residue_Index"].isin(active_site_residues).values
    
    # Observed statistics
    observed_mean = scores[:15].mean()  # Top 15 mean
    observed_active_mean = scores[active_mask].mean()
    
    permuted_means = []
    permuted_active_means = []
    min_iterations = min(50, n_permutations)
    
    for i in range(n_permutations):
        shuffled_scores = np.random.permutation(scores)
        permuted_means.append(shuffled_scores[:15].mean())
        permuted_active_means.append(shuffled_scores[active_mask].mean())
        
        # Early stopping check
        if early_stopping and i >= min_iterations and i % 20 == 0:
            current_p = np.sum(np.array(permuted_means) >= observed_mean) / len(permuted_means)
            if current_p < 0.001 or current_p > 0.1:
                log(f"Early stopping at {i+1} iterations (p-value converged)")
                break
    
    actual_iterations = len(permuted_means)
    p_value_top15 = np.sum(np.array(permuted_means) >= observed_mean) / actual_iterations
    p_value_active = np.sum(np.array(permuted_active_means) >= observed_active_mean) / actual_iterations
    
    result = {
        'p_value_top15': float(p_value_top15),
        'p_value_active_sites': float(p_value_active),
        'observed_top15_mean': float(observed_mean),
        'observed_active_mean': float(observed_active_mean),
        'n_iterations': actual_iterations,
    }
    
    log(f"Permutation p-value (top 15): {p_value_top15:.4f}")
    log(f"Permutation p-value (active sites): {p_value_active:.4f}")
    
    return result


# =============================================================================
# Enrichment Analysis
# =============================================================================

def calculate_enrichment(
    agg_df: pd.DataFrame,
    active_site_residues: List[int],
    top_k: int = 30
) -> Dict[str, float]:
    """
    Calculate enrichment of active sites in top predictions.
    
    Args:
        agg_df: Aggregated results DataFrame (sorted by Combined_Score)
        active_site_residues: List of known active site positions
        top_k: Number of top predictions to consider
        
    Returns:
        Dictionary with enrichment statistics
    """
    seq_len = len(agg_df)
    top_indices = set(agg_df.head(top_k)["Residue_Index"].values)
    active_set = set(active_site_residues)
    
    active_in_top = len(top_indices.intersection(active_set))
    n_active = len(active_set)
    
    # Expected by chance
    expected = (top_k / seq_len) * n_active
    
    # Fold enrichment
    enrichment = (active_in_top / n_active) / (top_k / seq_len) if n_active > 0 else 0
    
    result = {
        'active_in_top': active_in_top,
        'total_active': n_active,
        'top_k': top_k,
        'enrichment_fold': float(enrichment),
        'expected_by_chance': float(expected),
    }
    
    log(f"Enrichment: {active_in_top}/{n_active} active sites in top {top_k} ({enrichment:.2f}x)")
    
    return result


# =============================================================================
# Comprehensive Validation Suite
# =============================================================================

class ValidationSuite:
    """
    Comprehensive validation suite for NDM-1 predictions.
    """
    
    def __init__(
        self,
        active_site_residues: List[int],
        n_permutations: int = 100
    ):
        self.active_sites = active_site_residues
        self.n_permutations = n_permutations
        self.results: Dict[str, Any] = {}
    
    def run_all_validations(
        self,
        agg_df: pd.DataFrame,
        embeddings_dict: Optional[Dict[str, np.ndarray]] = None,
        pdb_path: Optional[str] = None,
        crystal_pdb_path: Optional[str] = None,
        baseline_name: str = "NDM-1"
    ) -> Dict[str, Any]:
        """
        Run complete validation suite.
        
        Args:
            agg_df: Aggregated results DataFrame
            embeddings_dict: Optional embeddings for MIC validation
            pdb_path: Optional path to predicted structure
            crystal_pdb_path: Optional path to crystal structure
            baseline_name: Baseline variant name
            
        Returns:
            Dictionary of all validation results
        """
        log("="*60)
        log("Running Comprehensive Validation Suite")
        log("="*60)
        
        # Correlation statistics
        self.results['correlations'] = compute_correlation_statistics(
            agg_df, self.active_sites
        )
        
        # Permutation tests
        self.results['permutation'] = permutation_test(
            agg_df, self.active_sites, self.n_permutations
        )
        
        # Enrichment analysis
        self.results['enrichment'] = calculate_enrichment(
            agg_df, self.active_sites
        )
        
        # Structure validation (if paths provided)
        if pdb_path and crystal_pdb_path:
            if os.path.exists(pdb_path) and os.path.exists(crystal_pdb_path):
                rmsd = calculate_structure_rmsd(pdb_path, crystal_pdb_path)
                self.results['structure_rmsd'] = rmsd
                if rmsd:
                    log(f"Structure RMSD: {rmsd:.2f} Å")
        
        # Experimental validation (if embeddings provided)
        if embeddings_dict:
            mic_validation = validate_against_mic_data(
                embeddings_dict, baseline_name
            )
            if mic_validation:
                self.results['mic_validation'] = mic_validation
        
        # Summary
        log("="*60)
        log("Validation Summary:")
        log(f"  • ROC-AUC: {self.results['correlations'].get('roc_auc_combined', 'N/A')}")
        log(f"  • PR-AUC: {self.results['correlations'].get('pr_auc', 'N/A')}")
        log(f"  • Enrichment: {self.results['enrichment']['enrichment_fold']:.2f}x")
        log(f"  • Permutation p-value: {self.results['permutation']['p_value_top15']:.4f}")
        log("="*60)
        
        return self.results
