#!/usr/bin/env python3
"""
NDM-1 Mutation Hotspot Predictor - Main Pipeline

A competition-grade computational biology pipeline for predicting antibiotic
resistance mutation hotspots in NDM-1 using Protein Language Models and
Graph Neural Networks.

Features:
- ESM-2 embeddings (650M parameters)
- ESMFold structure prediction
- Ensemble GNN (5 models)
- Multi-modal scoring (evolutionary + structural)
- Statistical validation
- Publication-quality visualizations

Author: Amir + AI Assistant (GitHub Copilot)
"""
from __future__ import annotations

import os
import gc
import time
import pickle
from typing import Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from Bio.Align import PairwiseAligner

from .config import (
    ModelConfig, 
    PipelineConfig, 
    SequenceData,
    get_default_config
)
from .utils import (
    log, 
    log_step, 
    log_gpu_memory,
    get_device,
    get_physicochemical_features,
    calculate_shannon_entropy,
    normalize_array,
    save_dataframe_safely
)
from .models import ESM2Wrapper, GNNTrainer, PYG_AVAILABLE, ESM_AVAILABLE
from .structure import StructureManager, build_graph_from_pdb, write_bfactor_pdb
from .validation import ValidationSuite, validate_against_mic_data, calculate_structure_rmsd
from .visualization import Visualizer
from .reporting import ReportGenerator, generate_mutation_suggestions


class NDMPredictor:
    """
    Main NDM-1 Mutation Hotspot Predictor pipeline.
    
    Combines ESM-2 protein language model embeddings with Graph Neural Networks
    to predict mutation hotspots that may affect antibiotic resistance.
    """
    
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        pipeline_config: Optional[PipelineConfig] = None,
        sequence_data: Optional[SequenceData] = None
    ):
        """
        Initialize the predictor.
        
        Args:
            model_config: GNN and ESM model hyperparameters
            pipeline_config: Pipeline execution settings
            sequence_data: NDM-1 sequence data
        """
        self.model_config = model_config or ModelConfig()
        self.pipeline_config = pipeline_config or PipelineConfig()
        self.seq_data = sequence_data or SequenceData()
        
        # Set random seeds
        self._set_seeds(self.pipeline_config.seed)
        
        # Initialize device
        self.device = get_device()
        
        # Initialize components
        self.esm_wrapper: Optional[ESM2Wrapper] = None
        self.structure_manager = StructureManager(self.pipeline_config)
        self.visualizer = Visualizer(
            self.pipeline_config.output_dir,
            self.seq_data.active_site_residues
        )
        self.validator = ValidationSuite(
            self.seq_data.active_site_residues,
            self.pipeline_config.n_permutations
        )
        self.report_generator = ReportGenerator(
            self.pipeline_config.output_dir,
            self.seq_data
        )
        
        # Results storage
        self.embeddings: Dict[str, np.ndarray] = {}
        self.agg_df: Optional[pd.DataFrame] = None
        self.metrics: Dict[str, Any] = {}
        
        log("NDM-1 Predictor initialized")
        log(f"  Device: {self.device}")
        log(f"  ESM available: {ESM_AVAILABLE}")
        log(f"  PyG available: {PYG_AVAILABLE}")
    
    def _set_seeds(self, seed: int) -> None:
        """Set random seeds for reproducibility."""
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def run(self) -> pd.DataFrame:
        """
        Run the complete prediction pipeline.
        
        Returns:
            DataFrame with ranked mutation hotspots
        """
        print("\n" + "="*80)
        print("🚀 NDM-1 MUTATION HOTSPOT PREDICTOR")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Output: {self.pipeline_config.output_dir}")
        print("="*80 + "\n")
        
        start_time = time.time()
        total_steps = 8
        
        # Step 1: Structure Acquisition
        log_step(1, total_steps, "Acquiring 3D Structure")
        has_structure, pdb_path = self.structure_manager.get_structure(
            self.seq_data.baseline_sequence
        )
        
        structure_rmsd = None
        if self.pipeline_config.validate_structure_rmsd and has_structure:
            crystal_path = self.structure_manager.get_crystal_structure()
            if crystal_path:
                structure_rmsd = calculate_structure_rmsd(pdb_path, crystal_path)
                if structure_rmsd:
                    log(f"✓ Structure RMSD: {structure_rmsd:.2f} Å")
        
        # Step 2: Generate ESM-2 Embeddings
        log_step(2, total_steps, "Generating ESM-2 Embeddings")
        self.esm_wrapper = ESM2Wrapper(
            device=self.device,
            cache_dir=self.pipeline_config.cache_dir
        )
        
        variants = self.seq_data.get_ndm_variants()
        self.embeddings = self.esm_wrapper.generate_embeddings(
            variants,
            batch_size=self.model_config.batch_size
        )
        log(f"Generated embeddings for {len(self.embeddings)} sequences")
        log_gpu_memory()
        
        # Step 3: Compute Evolutionary Deltas
        log_step(3, total_steps, "Computing Evolutionary Deltas")
        df_deltas = self._compute_deltas(variants)
        log(f"Computed {len(df_deltas)} residue-level comparisons")
        
        # Step 4: Build Protein Graph
        log_step(4, total_steps, "Building Protein Contact Graph")
        if has_structure:
            adj, mapping = build_graph_from_pdb(
                pdb_path,
                self.seq_data.baseline_sequence,
                self.model_config.contact_cutoff
            )
        else:
            from .structure import create_fallback_adjacency
            adj = create_fallback_adjacency(self.seq_data.sequence_length)
            mapping = []
        
        # Step 5: Feature Engineering
        log_step(5, total_steps, "Engineering Features")
        X_pca, phys_features = self._prepare_features()
        
        # Create labels
        y_labels = np.zeros(self.seq_data.sequence_length)
        for pos in self.seq_data.active_site_residues:
            if pos <= self.seq_data.sequence_length:
                y_labels[pos - 1] = 1.0
        log(f"Training labels: {int(y_labels.sum())} positive, {len(y_labels) - int(y_labels.sum())} negative")
        
        # Step 6: Train GNN Ensemble
        log_step(6, total_steps, "Training GNN Ensemble")
        gnn_scores, gnn_std, self.metrics, attention_weights = self._train_gnn(
            X_pca, adj, y_labels, phys_features
        )
        
        # Experimental validation
        exp_validation = validate_against_mic_data(
            self.embeddings, 
            self.seq_data.baseline_name
        )
        
        # Step 7: Aggregate Scores
        log_step(7, total_steps, "Aggregating Scores & Running Validation")
        self.agg_df = self._aggregate_scores(df_deltas, gnn_scores, gnn_std)
        
        # Run validation suite
        validation_results = self.validator.run_all_validations(
            self.agg_df,
            embeddings_dict=self.embeddings,
            pdb_path=pdb_path if has_structure else None,
            crystal_pdb_path=self.structure_manager.get_crystal_structure() if has_structure else None,
            baseline_name=self.seq_data.baseline_name
        )
        
        # Step 8: Generate Outputs
        log_step(8, total_steps, "Generating Outputs")
        self._generate_outputs(
            df_deltas=df_deltas,
            adj_matrix=adj,
            attention_weights=attention_weights,
            exp_validation=exp_validation,
            validation_results=validation_results,
            structure_rmsd=structure_rmsd,
            pdb_path=pdb_path if has_structure else None
        )
        
        # Final summary
        elapsed = time.time() - start_time
        self._print_summary(elapsed, validation_results)
        
        return self.agg_df
    
    def _compute_deltas(self, variants: Dict[str, str]) -> pd.DataFrame:
        """Compute per-residue embedding distances between variants."""
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2
        aligner.mismatch_score = -1
        aligner.open_gap_score = -2
        aligner.extend_gap_score = -0.5
        
        ref_seq = self.seq_data.baseline_sequence
        ref_emb = self.embeddings[self.seq_data.baseline_name]
        records = []
        
        for name, seq in variants.items():
            if name == self.seq_data.baseline_name:
                continue
            
            alignments = aligner.align(ref_seq, seq)
            if len(alignments) == 0:
                log(f"Warning: Could not align {name}", level="warning")
                continue
            
            aln = alignments[0]
            ref_aligned = str(aln[0])
            var_aligned = str(aln[1])
            
            ref_pos = 0
            var_pos = 0
            
            for i in range(len(ref_aligned)):
                ref_aa = ref_aligned[i]
                var_aa = var_aligned[i]
                
                if ref_aa == '-':
                    if var_aa != '-':
                        var_pos += 1
                    continue
                
                if var_aa == '-':
                    ref_pos += 1
                    continue
                
                if ref_pos < len(ref_emb) and var_pos < len(self.embeddings[name]):
                    ref_vec = ref_emb[ref_pos]
                    var_vec = self.embeddings[name][var_pos]
                    
                    l2 = float(np.linalg.norm(ref_vec - var_vec))
                    
                    records.append({
                        "Variant": name,
                        "Residue_Index": ref_pos + 1,
                        "WT_AA": ref_aa,
                        "Variant_AA": var_aa,
                        "L2_Delta": l2,
                        "Alignment_Type": "match" if ref_aa == var_aa else "mismatch"
                    })
                
                ref_pos += 1
                var_pos += 1
        
        return pd.DataFrame(records)
    
    def _prepare_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare node features for GNN."""
        baseline_emb = self.embeddings[self.seq_data.baseline_name]
        
        # PCA reduction
        log("Fitting PCA...")
        pca = PCA(n_components=self.model_config.pca_components, random_state=42)
        X_pca = pca.fit_transform(baseline_emb)
        log(f"PCA variance explained: {pca.explained_variance_ratio_.sum():.2%}")
        
        # Physicochemical features
        phys_features = get_physicochemical_features(self.seq_data.baseline_sequence)
        
        # Secondary structure prediction
        ss_features = self.esm_wrapper.predict_secondary_structure(
            self.seq_data.baseline_sequence
        )
        log(f"Secondary structure features: {ss_features.shape}")
        
        # Conservation scores
        if self.pipeline_config.use_msa_conservation:
            variants = self.seq_data.get_ndm_variants()
            conservation = calculate_shannon_entropy(variants)
            log(f"Conservation scores: mean = {conservation.mean():.3f}")
            phys_features = np.concatenate([
                phys_features, 
                ss_features, 
                conservation.reshape(-1, 1)
            ], axis=1)
        else:
            phys_features = np.concatenate([phys_features, ss_features], axis=1)
        
        log(f"Total features: {X_pca.shape[1]} (ESM-PCA) + {phys_features.shape[1]} (phys)")
        
        return X_pca, phys_features
    
    def _train_gnn(
        self,
        X: np.ndarray,
        adj: np.ndarray,
        y_labels: np.ndarray,
        phys_features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict, Any]:
        """Train GNN ensemble."""
        if not PYG_AVAILABLE:
            log("PyTorch Geometric not available, returning zero scores", level="warning")
            n = len(X)
            return np.zeros(n), np.zeros(n), {}, None
        
        trainer = GNNTrainer(self.model_config, device=self.device)
        return trainer.train_ensemble(X, adj, y_labels, phys_features)
    
    def _aggregate_scores(
        self,
        df_deltas: pd.DataFrame,
        gnn_scores: np.ndarray,
        gnn_std: np.ndarray
    ) -> pd.DataFrame:
        """Aggregate and normalize scores."""
        l2_max = df_deltas.groupby("Residue_Index")["L2_Delta"].max()
        
        agg_df = pd.DataFrame({
            "Residue_Index": np.arange(1, self.seq_data.sequence_length + 1),
            "Residue": list(self.seq_data.baseline_sequence),
            "Mean_GNN_Score": gnn_scores,
            "GNN_Std": gnn_std
        })
        
        agg_df = agg_df.merge(l2_max, on="Residue_Index", how="left").fillna(0)
        agg_df.rename(columns={"L2_Delta": "Max_L2_Delta"}, inplace=True)
        
        # Normalize scores
        agg_df["L2_Norm"] = normalize_array(agg_df["Max_L2_Delta"].values)
        agg_df["GNN_Norm"] = normalize_array(agg_df["Mean_GNN_Score"].values)
        
        # Combined score
        l2_weight = self.pipeline_config.l2_weight
        gnn_weight = self.pipeline_config.gnn_weight
        agg_df["Combined_Score"] = (
            l2_weight * agg_df["L2_Norm"] + 
            gnn_weight * agg_df["GNN_Norm"]
        )
        
        # Sort by combined score
        agg_df = agg_df.sort_values("Combined_Score", ascending=False).reset_index(drop=True)
        
        return agg_df
    
    def _generate_outputs(
        self,
        df_deltas: pd.DataFrame,
        adj_matrix: np.ndarray,
        attention_weights: Any,
        exp_validation: Optional[Dict],
        validation_results: Dict,
        structure_rmsd: Optional[float],
        pdb_path: Optional[str]
    ) -> None:
        """Generate all output files and visualizations."""
        output_dir = self.pipeline_config.output_dir
        
        # Save CSVs
        save_dataframe_safely(
            self.agg_df,
            os.path.join(output_dir, "final_rankings.csv"),
            "final_rankings.csv"
        )
        save_dataframe_safely(
            df_deltas,
            os.path.join(output_dir, "variant_deltas.csv"),
            "variant_deltas.csv"
        )
        
        # Generate mutation suggestions
        df_suggestions = generate_mutation_suggestions(
            self.agg_df,
            self.seq_data.baseline_sequence,
            esm_model=self.esm_wrapper.model if self.esm_wrapper else None,
            batch_converter=self.esm_wrapper.batch_converter if self.esm_wrapper else None
        )
        save_dataframe_safely(
            df_suggestions,
            os.path.join(output_dir, "mutation_suggestions.csv"),
            "mutation_suggestions.csv"
        )
        
        # Save checkpoint
        try:
            checkpoint = {
                'agg_df': self.agg_df,
                'df_deltas': df_deltas,
                'metrics': self.metrics,
                'validation': validation_results,
                'timestamp': time.strftime('%Y%m%d_%H%M%S')
            }
            with open(os.path.join(output_dir, "checkpoint.pkl"), 'wb') as f:
                pickle.dump(checkpoint, f)
            log("✓ Checkpoint saved")
        except Exception as e:
            log(f"Could not save checkpoint: {e}", level="warning")
        
        # Generate visualizations
        corr_stats = validation_results.get('correlations', {})
        self.visualizer.generate_all_plots(
            self.agg_df,
            adj_matrix,
            metrics=self.metrics,
            embeddings_dict=self.embeddings,
            corr_stats=corr_stats,
            std_scores=self.agg_df["GNN_Std"].values if "GNN_Std" in self.agg_df else None,
            attention_weights=attention_weights,
            exp_validation=exp_validation
        )
        
        # Generate report
        self.report_generator.generate_markdown_report(
            self.agg_df,
            df_suggestions,
            perm_results=validation_results.get('permutation'),
            corr_stats=corr_stats,
            metrics=self.metrics,
            exp_validation=exp_validation,
            structure_rmsd=structure_rmsd,
            enrichment=validation_results.get('enrichment'),
            conservation_available=self.pipeline_config.use_msa_conservation
        )
        
        # B-factor colored PDB
        if pdb_path:
            scores_map = dict(zip(
                self.agg_df["Residue_Index"],
                self.agg_df["Combined_Score"]
            ))
            write_bfactor_pdb(
                pdb_path,
                os.path.join(output_dir, "colored_structure.pdb"),
                scores_map
            )
    
    def _print_summary(self, elapsed: float, validation_results: Dict) -> None:
        """Print final summary."""
        log("\n" + "="*80)
        log("🏆 PIPELINE COMPLETE! 🏆")
        log("="*80)
        log(f"Total runtime: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
        
        if torch.cuda.is_available():
            log(f"\n💾 GPU Memory Usage:")
            log(f"   Peak allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        
        log(f"\nOutputs saved to: {self.pipeline_config.output_dir}/")
        log("\n📊 CORE OUTPUTS:")
        log("  ✓ comprehensive_report.md - Full scientific report")
        log("  ✓ final_rankings.csv - All residue scores")
        log("  ✓ mutation_suggestions.csv - Top candidates")
        
        log("\n📈 FIGURES:")
        log("  ✓ comprehensive_analysis.png")
        log("  ✓ correlation_analysis.png")
        log("  ✓ attention_analysis.png")
        log("  ✓ contact_analysis.png")
        
        # Key metrics
        corr = validation_results.get('correlations', {})
        perm = validation_results.get('permutation', {})
        enrich = validation_results.get('enrichment', {})
        
        log("\n📊 KEY METRICS:")
        if corr.get('roc_auc_combined'):
            log(f"  • ROC-AUC: {corr['roc_auc_combined']:.3f}")
        if enrich.get('enrichment_fold'):
            log(f"  • Enrichment: {enrich['enrichment_fold']:.2f}x")
        if perm.get('p_value_top15'):
            log(f"  • Permutation p-value: {perm['p_value_top15']:.4f}")
        
        log("\n" + "="*80)


def main():
    """Main entry point."""
    predictor = NDMPredictor()
    results = predictor.run()
    return results


if __name__ == "__main__":
    main()
