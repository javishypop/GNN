#!/usr/bin/env python3
"""
NDM-1 Mutation Hotspot Predictor

A competition-grade computational biology pipeline for predicting antibiotic
resistance mutation hotspots in NDM-1 using Protein Language Models and
Graph Neural Networks.

Example usage:
    from ndm_predictor import NDMPredictor
    
    predictor = NDMPredictor()
    results = predictor.run()
    
Or from command line:
    python -m ndm_predictor
    python -m ndm_predictor --output-dir results/
"""

from .config import (
    ModelConfig,
    PipelineConfig,
    SequenceData,
    EXPERIMENTAL_MIC,
    AA_PROPERTIES,
    SUBSTITUTION_MAP,
    get_default_config
)

from .utils import (
    log,
    get_device,
    get_physicochemical_features,
    calculate_shannon_entropy
)

from .models import (
    ESM2Wrapper,
    GNNTrainer,
    ESM_AVAILABLE,
    PYG_AVAILABLE
)

from .structure import (
    StructureManager,
    build_graph_from_pdb,
    write_bfactor_pdb
)

from .validation import (
    ValidationSuite,
    calculate_structure_rmsd,
    validate_against_mic_data,
    compute_correlation_statistics,
    permutation_test
)

from .visualization import Visualizer

from .reporting import (
    ReportGenerator,
    generate_mutation_suggestions
)

from .pipeline import NDMPredictor, main

__version__ = "2.0.0"
__author__ = "Amir + GitHub Copilot"
__description__ = "NDM-1 Mutation Hotspot Predictor using ESM-2 and GNN"

__all__ = [
    # Main predictor
    "NDMPredictor",
    "main",
    
    # Configuration
    "ModelConfig",
    "PipelineConfig",
    "SequenceData",
    "get_default_config",
    
    # Models
    "ESM2Wrapper",
    "GNNTrainer",
    "ESM_AVAILABLE",
    "PYG_AVAILABLE",
    
    # Structure
    "StructureManager",
    "build_graph_from_pdb",
    
    # Validation
    "ValidationSuite",
    "validate_against_mic_data",
    
    # Visualization
    "Visualizer",
    
    # Reporting
    "ReportGenerator",
    "generate_mutation_suggestions",
    
    # Constants
    "EXPERIMENTAL_MIC",
    "AA_PROPERTIES",
    "SUBSTITUTION_MAP",
]
