#!/usr/bin/env python3
"""
Neural network models for NDM-1 Mutation Predictor.

Contains:
- AdvancedGNN: Multi-layer GAT-GCN hybrid architecture
- ESM model loading and embedding generation
- Structure prediction with ESMFold
"""
from __future__ import annotations

import os
import gc
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

from .config import ModelConfig, PipelineConfig
from .utils import log, suppress_stderr, memory_efficient, get_device

# Lazy imports for optional dependencies
try:
    with suppress_stderr():
        import esm
    ESM_AVAILABLE = True
except (ImportError, AttributeError) as e:
    ESM_AVAILABLE = False
    log(f"fair-esm not available: {e}", level="warning")

try:
    with suppress_stderr():
        from torch_geometric.data import Data
        from torch_geometric.nn import GCNConv, GATConv
        from torch.nn import BatchNorm1d as BatchNorm
    PYG_AVAILABLE = True
except (ImportError, AttributeError) as e:
    PYG_AVAILABLE = False
    log(f"torch-geometric not available: {e}", level="warning")


# =============================================================================
# Graph Neural Network
# =============================================================================

if PYG_AVAILABLE:
    class AdvancedGNN(nn.Module):
        """
        Multi-layer GAT-GCN hybrid with batch norm and residual connections.
        
        Architecture:
            - 2× Graph Attention layers (configurable heads)
            - 1× Graph Convolution layer
            - Residual connections + Batch Normalization
            - 2-layer MLP classification head
        
        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden layer dimension
            out_channels: Output dimension (default 1 for binary classification)
            heads: Number of attention heads
            dropout: Dropout probability
        """
        
        def __init__(
            self, 
            in_channels: int,
            hidden_channels: int = 128,
            out_channels: int = 1,
            heads: int = 8,
            dropout: float = 0.3
        ):
            super().__init__()
            
            # GAT layers
            self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
            self.bn1 = BatchNorm(hidden_channels * heads)
            
            self.gat2 = GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout)
            self.bn2 = BatchNorm(hidden_channels * heads)
            
            # GCN layer
            self.gcn = GCNConv(hidden_channels * heads, hidden_channels)
            self.bn3 = BatchNorm(hidden_channels)
            
            # Classification head
            self.fc1 = nn.Linear(hidden_channels, hidden_channels // 2)
            self.fc2 = nn.Linear(hidden_channels // 2, out_channels)
            
            # Regularization
            self.dropout = nn.Dropout(dropout)
            self.relu = nn.ReLU()
            
            # Store attention weights for interpretability
            self.attention_weights: Optional[Tuple] = None

        def forward(
            self, 
            x: torch.Tensor, 
            edge_index: torch.Tensor,
            return_attention: bool = False
        ) -> torch.Tensor | Tuple[torch.Tensor, Tuple]:
            """
            Forward pass through the network.
            
            Args:
                x: Node features [num_nodes, in_channels]
                edge_index: Edge indices [2, num_edges]
                return_attention: Whether to return attention weights
                
            Returns:
                Node predictions [num_nodes, out_channels]
                Optionally: tuple of attention weights from GAT layers
            """
            # GAT Layer 1
            x1, attn1 = self.gat1(x, edge_index, return_attention_weights=True)
            x1 = self.bn1(x1)
            x1 = self.relu(x1)
            x1 = self.dropout(x1)
            
            # GAT Layer 2 with residual
            x2, attn2 = self.gat2(x1, edge_index, return_attention_weights=True)
            x2 = self.bn2(x2)
            x2 = self.relu(x2)
            x2 = self.dropout(x2)
            x2 = x2 + x1  # Residual connection
            
            # GCN Layer
            x3 = self.gcn(x2, edge_index)
            x3 = self.bn3(x3)
            x3 = self.relu(x3)
            x3 = self.dropout(x3)
            
            # Classification head
            x_out = self.fc1(x3)
            x_out = self.relu(x_out)
            x_out = self.dropout(x_out)
            x_out = self.fc2(x_out)
            
            if return_attention:
                self.attention_weights = (attn1, attn2)
                return x_out, (attn1, attn2)
            
            return x_out


# =============================================================================
# ESM-2 Model Wrapper
# =============================================================================

class ESM2Wrapper:
    """
    Wrapper for ESM-2 model operations.
    
    Provides:
        - Model loading with caching
        - Embedding generation
        - Masked language modeling predictions
        - Secondary structure estimation
    """
    
    def __init__(
        self, 
        device: str = "auto",
        cache_dir: str = "esm_cache"
    ):
        if not ESM_AVAILABLE:
            raise ImportError("fair-esm is required. Install via 'pip install fair-esm'")
        
        self.device = get_device() if device == "auto" else device
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        torch.hub.set_dir(cache_dir)
        
        self.model = None
        self.alphabet = None
        self.batch_converter = None
        
    def load_model(self) -> None:
        """Load ESM-2 model (esm2_t33_650M_UR50D)."""
        log("Loading ESM-2 (esm2_t33_650M_UR50D)...")
        with suppress_stderr():
            self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            self.batch_converter = self.alphabet.get_batch_converter()
            self.model.eval().to(self.device)
        log(f"ESM-2 loaded on {self.device}")
    
    @memory_efficient
    def generate_embeddings(
        self, 
        sequences: Dict[str, str],
        batch_size: int = 2,
        use_cache: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Generate ESM-2 embeddings for sequences.
        
        Args:
            sequences: Dictionary of name -> sequence
            batch_size: Batch size for processing
            use_cache: Whether to use cached embeddings
            
        Returns:
            Dictionary of name -> embedding array
        """
        if self.model is None:
            self.load_model()
        
        # Check cache
        cache_file = os.path.join(self.cache_dir, "embeddings_cache.npz")
        if use_cache and os.path.exists(cache_file):
            try:
                log("Loading embeddings from cache...")
                cached = np.load(cache_file, allow_pickle=True)
                cached_dict = {k: cached[k] for k in cached.files}
                if all(name in cached_dict for name in sequences.keys()):
                    log(f"✓ Loaded {len(cached_dict)} embeddings from cache")
                    return cached_dict
            except Exception as e:
                log(f"Cache load failed: {e}, regenerating...", level="warning")
        
        # Adjust batch size based on sequence length and memory
        max_seq_len = max(len(seq) for seq in sequences.values())
        if max_seq_len > 500:
            batch_size = 1
            log("Large sequences detected, using batch_size=1")
        elif torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 8e9:
            batch_size = 1
            log("Limited GPU memory detected, reducing batch_size to 1")
        
        embeddings = {}
        names = list(sequences.keys())
        
        log(f"Processing {len(names)} sequences with batch_size={batch_size}...")
        
        from tqdm import tqdm
        for i in tqdm(range(0, len(names), batch_size), desc="Embedding generation"):
            batch_names = names[i:i+batch_size]
            batch_seqs = [sequences[n] for n in batch_names]
            
            data = list(zip(batch_names, batch_seqs))
            _, _, batch_tokens = self.batch_converter(data)
            batch_tokens = batch_tokens.to(self.device)
            
            with torch.no_grad():
                results = self.model(batch_tokens, repr_layers=[33], return_contacts=False)
            
            token_repr = results["representations"][33]
            
            for j, name in enumerate(batch_names):
                seq_len = len(batch_seqs[j])
                # Slice [1 : seq_len+1] to remove <cls> and <eos>
                emb = token_repr[j, 1:seq_len+1].cpu().numpy()
                embeddings[name] = emb
        
        # Cache embeddings
        if use_cache:
            try:
                np.savez_compressed(cache_file, **embeddings)
                log(f"✓ Embeddings cached to {cache_file}")
            except Exception as e:
                log(f"Warning: Could not save cache: {e}", level="warning")
        
        return embeddings
    
    def predict_secondary_structure(self, sequence: str) -> np.ndarray:
        """
        Predict secondary structure probabilities using ESM-2 embeddings.
        
        Note: This is a heuristic approximation. For production, use
        a dedicated SS predictor like NetSurfP or PSIPRED.
        
        Args:
            sequence: Amino acid sequence
            
        Returns:
            Array of shape (seq_len, 3) with helix/sheet/coil propensities
        """
        if self.model is None:
            self.load_model()
        
        try:
            data = [("protein", sequence)]
            _, _, batch_tokens = self.batch_converter(data)
            batch_tokens = batch_tokens.to(self.device)
            
            with torch.no_grad():
                results = self.model(batch_tokens, repr_layers=[33], return_contacts=False)
            
            embeddings = results["representations"][33][0, 1:-1].cpu().numpy()
            
            # Use PCA to approximate secondary structure propensities
            pca = PCA(n_components=3)
            ss_features = pca.fit_transform(embeddings)
            
            # Normalize to pseudo-probabilities
            ss_probs = np.exp(ss_features) / np.exp(ss_features).sum(axis=1, keepdims=True)
            
            return ss_probs
            
        except Exception as e:
            log(f"Secondary structure prediction failed: {e}", level="warning")
            return np.ones((len(sequence), 3)) / 3.0
    
    def predict_mutations_mlm(
        self, 
        sequence: str, 
        position: int, 
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Use ESM-2's Masked Language Modeling to suggest mutations.
        
        Args:
            sequence: Original amino acid sequence
            position: 0-indexed position to predict
            top_k: Number of top predictions to return
            
        Returns:
            List of (amino_acid, probability) tuples
        """
        if self.model is None:
            self.load_model()
        
        try:
            # Create masked sequence
            masked_seq = sequence[:position] + '<mask>' + sequence[position+1:]
            
            data = [("masked", masked_seq)]
            _, _, batch_tokens = self.batch_converter(data)
            batch_tokens = batch_tokens.to(self.device)
            
            with torch.no_grad():
                results = self.model(batch_tokens, repr_layers=[33])
                logits = results["logits"]
            
            # Get predictions for the masked position
            mask_logits = logits[0, position + 1, :]
            probs = torch.softmax(mask_logits, dim=0)
            
            top_probs, top_indices = torch.topk(probs, top_k)
            
            # Convert indices to amino acids
            aa_list = list("ACDEFGHIKLMNPQRSTVWY")
            suggestions = []
            
            for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
                # ESM alphabet maps 4-23 to standard amino acids
                if 4 <= idx <= 23:
                    aa_idx = idx - 4
                    if aa_idx < len(aa_list):
                        suggestions.append((aa_list[aa_idx], float(prob)))
            
            return suggestions
            
        except Exception as e:
            log(f"MLM prediction failed at position {position}: {e}", level="warning")
            return []


# =============================================================================
# ESMFold Structure Predictor
# =============================================================================

class ESMFoldPredictor:
    """
    Wrapper for ESMFold structure prediction.
    """
    
    def __init__(self, device: str = "auto"):
        if not ESM_AVAILABLE:
            raise ImportError("fair-esm is required for ESMFold")
        
        self.device = get_device() if device == "auto" else device
        self.model = None
    
    @memory_efficient
    def predict_structure(
        self, 
        sequence: str, 
        output_path: str,
        use_cpu_for_long_seqs: bool = True
    ) -> bool:
        """
        Predict 3D structure using ESMFold.
        
        Args:
            sequence: Amino acid sequence
            output_path: Path to save PDB file
            use_cpu_for_long_seqs: Use CPU for sequences > 400 AA
            
        Returns:
            True if prediction successful
        """
        log("Attempting structure prediction with ESMFold...")
        
        try:
            # Determine device based on GPU memory and sequence length
            fold_device = self.device
            if fold_device == "cuda":
                gpu_mem = torch.cuda.get_device_properties(0).total_memory
                if gpu_mem < 6e9 or (use_cpu_for_long_seqs and len(sequence) > 400):
                    fold_device = "cpu"
                    log(f"Using CPU for structure prediction (seq_len={len(sequence)})")
            
            log(f"Loading ESMFold model on {fold_device}...")
            self.model = esm.pretrained.esmfold_v1()
            self.model = self.model.eval().to(fold_device)
            
            # Run inference
            with torch.no_grad():
                if fold_device == "cuda":
                    torch.cuda.empty_cache()
                output = self.model.infer(sequence)
            
            # Save PDB
            pdb_str = self.model.output_to_pdb(output)[0]
            with open(output_path, "w") as f:
                f.write(pdb_str)
            
            log(f"✓ ESMFold structure saved to {output_path}")
            
            # Cleanup
            del self.model, output
            self.model = None
            if fold_device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            
            return True
            
        except Exception as e:
            log(f"ESMFold failed: {e}", level="error")
            return False


# =============================================================================
# GNN Trainer
# =============================================================================

class GNNTrainer:
    """
    Trainer for the AdvancedGNN model.
    
    Supports:
        - Ensemble training
        - K-fold cross-validation
        - Early stopping
        - Attention weight extraction
    """
    
    def __init__(self, config: ModelConfig, device: str = "auto"):
        if not PYG_AVAILABLE:
            raise ImportError("torch-geometric is required for GNN training")
        
        self.config = config
        self.device = get_device() if device == "auto" else device
    
    def train_ensemble(
        self,
        X: np.ndarray,
        adj: np.ndarray,
        y_labels: np.ndarray,
        phys_features: np.ndarray,
        n_models: int = None
    ) -> Tuple[np.ndarray, np.ndarray, Dict, List]:
        """
        Train an ensemble of GNN models.
        
        Args:
            X: Node features (PCA-reduced embeddings)
            adj: Adjacency matrix
            y_labels: Node labels
            phys_features: Physicochemical features
            n_models: Number of ensemble models
            
        Returns:
            mean_scores, std_scores, metrics, attention_weights
        """
        n_models = n_models or self.config.n_ensemble_models
        
        log(f"Training ensemble of {n_models} GNN models...")
        
        all_scores = []
        all_metrics = []
        all_attention_weights = []
        
        for model_idx in range(n_models):
            # Set different seed for each model
            torch.manual_seed(42 + model_idx)
            np.random.seed(42 + model_idx)
            
            scores, metrics, attn = self._train_single(
                X, adj, y_labels, phys_features, model_idx
            )
            all_scores.append(scores)
            all_metrics.append(metrics)
            all_attention_weights.append(attn)
        
        # Compute mean and std
        scores_array = np.array(all_scores)
        mean_scores = scores_array.mean(axis=0)
        std_scores = scores_array.std(axis=0)
        
        # Aggregate metrics
        ensemble_metrics = {
            'mean_train_loss': np.mean([m['final_train_loss'] for m in all_metrics]),
            'mean_val_loss': np.mean([m['final_val_loss'] for m in all_metrics]),
            'std_val_loss': np.std([m['final_val_loss'] for m in all_metrics]),
            'individual_metrics': all_metrics
        }
        
        log(f"Ensemble complete. Mean val loss: {ensemble_metrics['mean_val_loss']:.4f} "
            f"± {ensemble_metrics['std_val_loss']:.4f}")
        
        return mean_scores, std_scores, ensemble_metrics, all_attention_weights
    
    def _train_single(
        self,
        X: np.ndarray,
        adj: np.ndarray,
        y_labels: np.ndarray,
        phys_features: np.ndarray,
        model_idx: int = 0
    ) -> Tuple[np.ndarray, Dict, Any]:
        """Train a single GNN model."""
        
        # Combine features
        X_combined = np.concatenate([X, phys_features], axis=1)
        
        # Prepare PyG data
        edge_index = torch.tensor(np.vstack(np.where(adj > 0)), dtype=torch.long)
        x_tensor = torch.tensor(X_combined, dtype=torch.float32)
        y_tensor = torch.tensor(y_labels, dtype=torch.float32).unsqueeze(1)
        
        # Create train/val masks
        labeled_indices = np.where(y_labels > 0)[0]
        n_labeled = len(labeled_indices)
        n_train = int(0.8 * n_labeled)
        
        train_mask = np.zeros(len(y_labels), dtype=bool)
        val_mask = np.zeros(len(y_labels), dtype=bool)
        train_mask[labeled_indices[:n_train]] = True
        val_mask[labeled_indices[n_train:]] = True
        
        # Add random negative samples
        unlabeled_indices = np.where(y_labels == 0)[0]
        neg_samples = np.random.choice(
            unlabeled_indices, 
            size=min(n_labeled * 2, len(unlabeled_indices)), 
            replace=False
        )
        train_mask[neg_samples[:int(len(neg_samples) * 0.8)]] = True
        val_mask[neg_samples[int(len(neg_samples) * 0.8):]] = True
        
        train_mask = torch.tensor(train_mask)
        val_mask = torch.tensor(val_mask)
        
        # Create model and data
        data = Data(x=x_tensor, edge_index=edge_index, y=y_tensor).to(self.device)
        model = AdvancedGNN(
            in_channels=X_combined.shape[1],
            hidden_channels=self.config.gnn_hidden,
            heads=self.config.gnn_heads,
            dropout=self.config.gnn_dropout
        ).to(self.device)
        
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=self.config.learning_rate, 
            weight_decay=self.config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=20, factor=0.5
        )
        criterion = nn.BCEWithLogitsLoss()
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses, val_losses = [], []
        best_model_state = None
        
        for epoch in range(self.config.epochs):
            # Train
            model.train()
            optimizer.zero_grad()
            out = model(data.x, data.edge_index)
            loss = criterion(out[train_mask], data.y[train_mask])
            loss.backward()
            optimizer.step()
            
            # Validate
            model.eval()
            with torch.no_grad():
                val_out = model(data.x, data.edge_index)
                val_loss = criterion(val_out[val_mask], data.y[val_mask])
            
            train_losses.append(loss.item())
            val_losses.append(val_loss.item())
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                
            if patience_counter >= self.config.patience:
                log(f"Model {model_idx}: Early stopping at epoch {epoch}")
                break
        
        # Load best model and get predictions
        model.load_state_dict(best_model_state)
        model.eval()
        
        with torch.no_grad():
            logits, attention_weights = model(data.x, data.edge_index, return_attention=True)
            scores = torch.sigmoid(logits).cpu().numpy().flatten()
        
        metrics = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'final_train_loss': train_losses[-1] if train_losses else 0,
            'final_val_loss': val_losses[-1] if val_losses else 0
        }
        
        return scores, metrics, attention_weights
