#!/usr/bin/env python3
"""
Visualization module for NDM-1 Mutation Predictor.

Creates publication-quality figures for:
- Hotspot score profiles
- Contact maps
- Training curves
- UMAP embeddings
- Attention analysis
- Experimental validation
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .config import PipelineConfig, SequenceData
from .utils import log


# Set matplotlib defaults for publication quality
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10


class Visualizer:
    """
    Handles all visualization tasks for the NDM-1 predictor.
    """
    
    def __init__(
        self, 
        output_dir: str,
        active_site_residues: List[int],
        figsize_large: Tuple[int, int] = (14, 10),
        figsize_medium: Tuple[int, int] = (12, 8),
        figsize_small: Tuple[int, int] = (10, 6)
    ):
        self.output_dir = output_dir
        self.active_sites = active_site_residues
        self.figsize_large = figsize_large
        self.figsize_medium = figsize_medium
        self.figsize_small = figsize_small
        
        os.makedirs(output_dir, exist_ok=True)
    
    def _save_figure(self, fig: plt.Figure, filename: str) -> bool:
        """Save figure with error handling."""
        try:
            filepath = os.path.join(self.output_dir, filename)
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            if os.path.exists(filepath):
                log(f"✓ Saved: {filename}")
                return True
            else:
                log(f"⚠️ Failed to save: {filename}", level="warning")
                return False
        except Exception as e:
            log(f"Error saving {filename}: {e}", level="error")
            plt.close(fig)
            return False
    
    def plot_comprehensive_analysis(
        self,
        agg_df: pd.DataFrame,
        std_scores: Optional[np.ndarray] = None
    ) -> bool:
        """
        Create multi-panel score profile visualization.
        
        Panels:
            A) Combined score with confidence intervals
            B) Score components (L2 vs GNN)
            C) Top 15 hotspots bar chart
        """
        fig, axes = plt.subplots(3, 1, figsize=self.figsize_large)
        
        # Panel A: Combined Score with CI
        ax = axes[0]
        ax.plot(
            agg_df["Residue_Index"], 
            agg_df["Combined_Score"],
            label="Combined Score", 
            color="purple", 
            linewidth=2
        )
        
        # Add confidence intervals if available
        if std_scores is not None and "GNN_Std" in agg_df.columns:
            upper = agg_df["Combined_Score"] + agg_df["GNN_Std"] * 0.4
            lower = agg_df["Combined_Score"] - agg_df["GNN_Std"] * 0.4
            ax.fill_between(agg_df["Residue_Index"], lower, upper, alpha=0.2, color="purple")
        else:
            ax.fill_between(agg_df["Residue_Index"], agg_df["Combined_Score"], alpha=0.2, color="purple")
        
        # Color scatter by score
        ax.scatter(
            agg_df["Residue_Index"], 
            agg_df["Combined_Score"],
            c=agg_df["Combined_Score"], 
            cmap="viridis", 
            s=20
        )
        
        # Highlight active sites
        for site in self.active_sites:
            ax.axvline(site, color='red', linestyle='--', alpha=0.5, linewidth=1)
        
        ax.set_xlabel("Residue Index")
        ax.set_ylabel("Hotspot Score")
        ax.set_title("A) NDM-1 Mutation Hotspot Profile", fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Panel B: Component Scores
        ax = axes[1]
        ax.plot(
            agg_df["Residue_Index"], 
            agg_df["L2_Norm"],
            label="Evolutionary (L2)", 
            color="blue", 
            linewidth=1.5, 
            alpha=0.7
        )
        ax.plot(
            agg_df["Residue_Index"], 
            agg_df["GNN_Norm"],
            label="Structural (GNN)", 
            color="green", 
            linewidth=1.5, 
            alpha=0.7
        )
        
        ax.set_xlabel("Residue Index")
        ax.set_ylabel("Normalized Score")
        ax.set_title("B) Score Components Analysis", fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Panel C: Top Hotspots Bar Chart
        ax = axes[2]
        top_15 = agg_df.head(15).sort_values("Combined_Score")
        colors = [
            'red' if x in self.active_sites else 'steelblue' 
            for x in top_15["Residue_Index"]
        ]
        ax.barh(range(len(top_15)), top_15["Combined_Score"], color=colors)
        ax.set_yticks(range(len(top_15)))
        ax.set_yticklabels([
            f"{row['Residue']}{row['Residue_Index']}" 
            for _, row in top_15.iterrows()
        ])
        ax.set_xlabel("Combined Score")
        ax.set_title("C) Top 15 Predicted Hotspots (Red = Known Active Site)", fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        return self._save_figure(fig, "comprehensive_analysis.png")
    
    def plot_correlation_analysis(
        self,
        agg_df: pd.DataFrame,
        corr_stats: Dict[str, float]
    ) -> bool:
        """
        Create correlation analysis visualization.
        
        Panels:
            1) L2 vs GNN scatter plot
            2) Score distribution histograms
        """
        fig, axes = plt.subplots(1, 2, figsize=self.figsize_medium)
        
        # Panel 1: L2 vs GNN scatter
        ax = axes[0]
        scatter = ax.scatter(
            agg_df["L2_Norm"], 
            agg_df["GNN_Norm"],
            c=agg_df["Combined_Score"], 
            cmap="viridis", 
            s=30, 
            alpha=0.6
        )
        
        # Highlight active sites
        active_mask = agg_df["Residue_Index"].isin(self.active_sites)
        ax.scatter(
            agg_df[active_mask]["L2_Norm"], 
            agg_df[active_mask]["GNN_Norm"],
            s=100, 
            facecolors='none', 
            edgecolors='red', 
            linewidths=2, 
            label='Active Sites'
        )
        
        ax.set_xlabel("Evolutionary Score (L2 Norm)")
        ax.set_ylabel("Structural Score (GNN Norm)")
        
        pearson_r = corr_stats.get('pearson_l2_gnn', 0)
        pearson_p = corr_stats.get('pearson_l2_gnn_p', 1)
        ax.set_title(
            f"Score Component Correlation\nPearson r = {pearson_r:.3f}, p = {pearson_p:.4f}",
            fontweight='bold'
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Combined Score')
        
        # Panel 2: Score distributions
        ax = axes[1]
        ax.hist(agg_df["L2_Norm"], bins=30, alpha=0.5, label='L2 (Evolutionary)', color='blue')
        ax.hist(agg_df["GNN_Norm"], bins=30, alpha=0.5, label='GNN (Structural)', color='green')
        ax.hist(agg_df["Combined_Score"], bins=30, alpha=0.5, label='Combined', color='purple')
        
        ax.set_xlabel("Score")
        ax.set_ylabel("Frequency")
        ax.set_title("Score Distribution Analysis", fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        return self._save_figure(fig, "correlation_analysis.png")
    
    def plot_contact_map(
        self,
        adj_matrix: np.ndarray,
        agg_df: pd.DataFrame
    ) -> bool:
        """
        Create contact map visualization.
        
        Panels:
            1) Full protein contact map
            2) Top 30 hotspot contacts
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Panel 1: Full contact map
        sns.heatmap(
            adj_matrix, 
            cmap="Blues", 
            cbar=True, 
            square=True, 
            ax=axes[0],
            cbar_kws={'label': 'Contact Strength'}
        )
        axes[0].set_title("Protein Contact Map", fontweight='bold')
        axes[0].set_xlabel("Residue Index")
        axes[0].set_ylabel("Residue Index")
        
        # Panel 2: Hotspot contacts
        top_indices = agg_df.head(30)["Residue_Index"].values - 1
        # Ensure indices are within bounds
        top_indices = top_indices[top_indices < adj_matrix.shape[0]]
        if len(top_indices) > 0:
            hotspot_contacts = adj_matrix[np.ix_(top_indices, top_indices)]
            sns.heatmap(
                hotspot_contacts, 
                cmap="Reds", 
                cbar=True, 
                square=True, 
                ax=axes[1]
            )
        axes[1].set_title("Top 30 Hotspot Contacts", fontweight='bold')
        axes[1].set_xlabel("Hotspot Rank")
        axes[1].set_ylabel("Hotspot Rank")
        
        plt.tight_layout()
        return self._save_figure(fig, "contact_analysis.png")
    
    def plot_training_curves(self, metrics: Dict[str, Any]) -> bool:
        """Plot GNN training dynamics."""
        if 'train_losses' not in metrics:
            log("No training losses to plot", level="warning")
            return False
        
        fig, ax = plt.subplots(1, 1, figsize=self.figsize_small)
        
        ax.plot(metrics['train_losses'], label='Training Loss', linewidth=2)
        ax.plot(metrics['val_losses'], label='Validation Loss', linewidth=2)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('GNN Training Dynamics', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self._save_figure(fig, "training_curves.png")
    
    def plot_umap_embeddings(
        self,
        embeddings_dict: Dict[str, np.ndarray],
        n_neighbors: int = 15,
        seed: int = 42
    ) -> bool:
        """
        Create UMAP visualization of variant embeddings.
        """
        try:
            import umap
        except ImportError:
            log("UMAP not available, skipping visualization", level="warning")
            return False
        
        try:
            # Average embeddings per variant
            all_embs = np.vstack([
                embeddings_dict[k].mean(axis=0) 
                for k in embeddings_dict.keys()
            ])
            
            # Ensure n_neighbors is valid
            n_neighbors = min(n_neighbors, len(all_embs) - 1)
            if n_neighbors < 2:
                n_neighbors = 2
            
            reducer = umap.UMAP(
                n_neighbors=n_neighbors, 
                random_state=seed, 
                n_components=2
            )
            embedding_2d = reducer.fit_transform(all_embs)
            
            fig, ax = plt.subplots(1, 1, figsize=self.figsize_small)
            
            scatter = ax.scatter(
                embedding_2d[:, 0], 
                embedding_2d[:, 1],
                c=range(len(embeddings_dict)), 
                cmap='tab10', 
                s=200, 
                alpha=0.7
            )
            
            for i, name in enumerate(embeddings_dict.keys()):
                ax.annotate(
                    name, 
                    (embedding_2d[i, 0], embedding_2d[i, 1]),
                    fontsize=11, 
                    fontweight='bold', 
                    ha='center'
                )
            
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.set_title('NDM Variant Embedding Space (UMAP)', fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            return self._save_figure(fig, "variant_umap.png")
            
        except Exception as e:
            log(f"UMAP visualization failed: {e}", level="error")
            return False
    
    def plot_attention_weights(
        self,
        attention_weights_list: List[Any],
        agg_df: pd.DataFrame
    ) -> bool:
        """
        Visualize GNN attention patterns.
        """
        if not attention_weights_list or attention_weights_list[0] is None:
            log("No attention weights to visualize", level="warning")
            return False
        
        try:
            # Get first layer attention from first model
            attn_edges, attn_values = attention_weights_list[0][0]
            attn_edges = attn_edges.cpu().numpy()
            attn_values = attn_values.cpu().numpy()
            
            # Handle multi-dimensional attention
            if len(attn_values.shape) > 1:
                attn_values = attn_values.mean(axis=-1) if attn_values.shape[-1] > 1 else attn_values.flatten()
            
            # Aggregate attention per node
            n_residues = len(agg_df)
            incoming_attention = np.zeros(n_residues)
            outgoing_attention = np.zeros(n_residues)
            
            for i in range(attn_edges.shape[1]):
                src, dst = attn_edges[0, i], attn_edges[1, i]
                if src < n_residues and dst < n_residues:
                    weight = attn_values[i] if i < len(attn_values) else 0
                    outgoing_attention[src] += weight
                    incoming_attention[dst] += weight
            
            # Normalize
            incoming_attention = incoming_attention / (incoming_attention.max() + 1e-9)
            outgoing_attention = outgoing_attention / (outgoing_attention.max() + 1e-9)
            
            # Create visualization
            fig, axes = plt.subplots(2, 1, figsize=self.figsize_large)
            
            # Panel 1: Attention along sequence
            ax = axes[0]
            ax.plot(
                agg_df["Residue_Index"], 
                incoming_attention,
                label="Incoming Attention", 
                color="blue", 
                linewidth=2, 
                alpha=0.7
            )
            ax.plot(
                agg_df["Residue_Index"], 
                outgoing_attention,
                label="Outgoing Attention", 
                color="green", 
                linewidth=2, 
                alpha=0.7
            )
            
            for site in self.active_sites:
                ax.axvline(site, color='red', linestyle='--', alpha=0.3, linewidth=1)
            
            ax.set_xlabel("Residue Index")
            ax.set_ylabel("Attention Weight")
            ax.set_title("GNN Attention Pattern Analysis", fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Panel 2: Attention vs Hotspot Score
            ax = axes[1]
            total_attention = incoming_attention + outgoing_attention
            scatter = ax.scatter(
                total_attention, 
                agg_df["Combined_Score"],
                c=agg_df["Residue_Index"], 
                cmap='viridis', 
                s=40, 
                alpha=0.6
            )
            
            active_mask = agg_df["Residue_Index"].isin(self.active_sites)
            ax.scatter(
                total_attention[active_mask], 
                agg_df[active_mask]["Combined_Score"],
                s=120, 
                facecolors='none', 
                edgecolors='red', 
                linewidths=2.5, 
                label='Active Sites'
            )
            
            ax.set_xlabel("Total Attention Weight")
            ax.set_ylabel("Hotspot Score")
            ax.set_title("Attention-Score Correlation", fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax, label='Residue Position')
            
            plt.tight_layout()
            return self._save_figure(fig, "attention_analysis.png")
            
        except Exception as e:
            log(f"Attention visualization failed: {e}", level="error")
            return False
    
    def plot_experimental_validation(
        self,
        exp_validation: Dict[str, Any]
    ) -> bool:
        """
        Create experimental validation plot (MIC correlation).
        """
        if not exp_validation:
            log("No experimental validation data to plot", level="warning")
            return False
        
        try:
            fig, ax = plt.subplots(1, 1, figsize=self.figsize_small)
            
            variants = exp_validation['variants']
            distances = exp_validation['embedding_distances']
            mics = exp_validation['meropenem_mics']
            
            # Scatter plot
            ax.scatter(
                distances, 
                mics,
                s=150, 
                alpha=0.7, 
                c=range(len(variants)), 
                cmap='tab10'
            )
            
            # Add variant labels
            for i, variant in enumerate(variants):
                ax.annotate(
                    variant,
                    (distances[i], mics[i]),
                    fontsize=11, 
                    fontweight='bold', 
                    ha='right', 
                    va='bottom'
                )
            
            # Add trend line
            z = np.polyfit(distances, mics, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(distances), max(distances), 100)
            ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
            
            ax.set_xlabel('Embedding Distance from NDM-1')
            ax.set_ylabel('Meropenem MIC (µg/mL)')
            
            pearson_r = exp_validation['pearson_r']
            pearson_p = exp_validation['pearson_p']
            ax.set_title(
                f"Experimental Validation\nPearson r = {pearson_r:.3f}, p = {pearson_p:.4f}",
                fontweight='bold'
            )
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            return self._save_figure(fig, "experimental_validation.png")
            
        except Exception as e:
            log(f"Experimental validation plot failed: {e}", level="error")
            return False
    
    def generate_all_plots(
        self,
        agg_df: pd.DataFrame,
        adj_matrix: np.ndarray,
        metrics: Optional[Dict] = None,
        embeddings_dict: Optional[Dict] = None,
        corr_stats: Optional[Dict] = None,
        std_scores: Optional[np.ndarray] = None,
        attention_weights: Optional[List] = None,
        exp_validation: Optional[Dict] = None
    ) -> Dict[str, bool]:
        """
        Generate all visualization plots.
        
        Returns:
            Dictionary mapping plot names to success status
        """
        results = {}
        
        results['comprehensive'] = self.plot_comprehensive_analysis(agg_df, std_scores)
        
        if corr_stats:
            results['correlation'] = self.plot_correlation_analysis(agg_df, corr_stats)
        
        results['contact_map'] = self.plot_contact_map(adj_matrix, agg_df)
        
        if metrics:
            results['training'] = self.plot_training_curves(metrics)
        
        if embeddings_dict:
            results['umap'] = self.plot_umap_embeddings(embeddings_dict)
        
        if attention_weights:
            results['attention'] = self.plot_attention_weights(attention_weights, agg_df)
        
        if exp_validation:
            results['validation'] = self.plot_experimental_validation(exp_validation)
        
        # Summary
        success_count = sum(results.values())
        total_count = len(results)
        log(f"Generated {success_count}/{total_count} plots successfully")
        
        return results
