#!/usr/bin/env python3
"""
Command-line interface for NDM-1 Mutation Hotspot Predictor.

Usage:
    python -m ndm_predictor
    python -m ndm_predictor --output-dir results/
    python -m ndm_predictor --no-esmfold --pdb-id 3SPU
"""

import argparse
import sys
import os


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="NDM-1 Mutation Hotspot Predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m ndm_predictor
      Run with default settings
      
  python -m ndm_predictor --output-dir results/
      Specify custom output directory
      
  python -m ndm_predictor --no-esmfold --pdb-id 3SPU
      Skip ESMFold, download PDB structure instead
      
  python -m ndm_predictor --n-ensemble 3 --n-permutations 50
      Faster run with fewer models and permutations
        """
    )
    
    # Output settings
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="output",
        help="Output directory for results (default: output)"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="esm_cache",
        help="Cache directory for ESM models (default: esm_cache)"
    )
    
    # Structure settings
    parser.add_argument(
        "--no-esmfold",
        action="store_true",
        help="Disable ESMFold structure prediction"
    )
    parser.add_argument(
        "--pdb-id",
        type=str,
        default="3SPU",
        help="PDB ID for fallback structure (default: 3SPU)"
    )
    parser.add_argument(
        "--no-rmsd-validation",
        action="store_true",
        help="Skip RMSD structure validation"
    )
    
    # Model settings
    parser.add_argument(
        "--n-ensemble",
        type=int,
        default=5,
        help="Number of GNN models in ensemble (default: 5)"
    )
    parser.add_argument(
        "--gnn-hidden",
        type=int,
        default=128,
        help="GNN hidden dimension (default: 128)"
    )
    parser.add_argument(
        "--gnn-heads",
        type=int,
        default=8,
        help="Number of attention heads (default: 8)"
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=32,
        help="PCA components for embeddings (default: 32)"
    )
    
    # Validation settings
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=100,
        help="Number of permutations for statistical testing (default: 100)"
    )
    parser.add_argument(
        "--no-conservation",
        action="store_true",
        help="Disable Shannon entropy conservation scores"
    )
    
    # Scoring weights
    parser.add_argument(
        "--l2-weight",
        type=float,
        default=0.6,
        help="Weight for evolutionary (L2) score (default: 0.6)"
    )
    parser.add_argument(
        "--gnn-weight",
        type=float,
        default=0.4,
        help="Weight for structural (GNN) score (default: 0.4)"
    )
    
    # General settings
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device to use (default: auto)"
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 2.0.0"
    )
    
    return parser.parse_args()


def main():
    """Main CLI entry point."""
    args = parse_args()
    
    # Import here to avoid slow imports when just checking --help
    from .config import ModelConfig, PipelineConfig, SequenceData
    from .pipeline import NDMPredictor
    
    # Build configuration from arguments
    model_config = ModelConfig(
        gnn_hidden=args.gnn_hidden,
        gnn_heads=args.gnn_heads,
        n_ensemble_models=args.n_ensemble,
        pca_components=args.pca_components
    )
    
    pipeline_config = PipelineConfig(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        use_esmfold=not args.no_esmfold,
        download_pdb_fallback=True,
        pdb_id_fallback=args.pdb_id,
        validate_structure_rmsd=not args.no_rmsd_validation,
        use_msa_conservation=not args.no_conservation,
        n_permutations=args.n_permutations,
        l2_weight=args.l2_weight,
        gnn_weight=args.gnn_weight,
        seed=args.seed
    )
    
    sequence_data = SequenceData()
    
    # Override device if specified
    if args.device != "auto":
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA requested but not available, using CPU")
    
    # Create and run predictor
    try:
        predictor = NDMPredictor(
            model_config=model_config,
            pipeline_config=pipeline_config,
            sequence_data=sequence_data
        )
        
        results = predictor.run()
        
        print(f"\n✓ Results saved to: {args.output_dir}/")
        print(f"  Top hotspot: {results.iloc[0]['Residue']}{results.iloc[0]['Residue_Index']}")
        print(f"  Score: {results.iloc[0]['Combined_Score']:.4f}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 1
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
