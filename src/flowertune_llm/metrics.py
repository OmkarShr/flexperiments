"""Metric computation for federated learning heterogeneity experiments.

All functions are pure and operate on numpy arrays / dicts.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from collections import OrderedDict


# ---------------------------------------------------------------------------
# Flatten / unflatten helpers
# ---------------------------------------------------------------------------

def flatten_state_dict(state_dict: OrderedDict) -> np.ndarray:
    """Flatten a LoRA state dict into a single 1-D numpy vector."""
    return np.concatenate([v.cpu().numpy().ravel() for v in state_dict.values()])


def params_list_to_vector(params: List[np.ndarray]) -> np.ndarray:
    """Flatten a list of numpy arrays (as returned by get_parameters) to 1-D."""
    return np.concatenate([p.ravel() for p in params])


# ---------------------------------------------------------------------------
# Delta computation
# ---------------------------------------------------------------------------

def compute_deltas(
    client_params_list: List[List[np.ndarray]],
    global_params: List[np.ndarray],
) -> List[np.ndarray]:
    """Compute per-client update vectors: delta_i = client_i - global.

    Args:
        client_params_list: List of per-client parameter lists (each from get_parameters).
        global_params: Global model parameter list before the round.

    Returns:
        List of 1-D delta vectors, one per client.
    """
    global_vec = params_list_to_vector(global_params)
    deltas = []
    for cp in client_params_list:
        client_vec = params_list_to_vector(cp)
        deltas.append(client_vec - global_vec)
    return deltas


# ---------------------------------------------------------------------------
# Per-layer norms
# ---------------------------------------------------------------------------

def compute_norms(
    client_params_list: List[List[np.ndarray]],
    global_params: List[np.ndarray],
    layer_names: List[str],
) -> Dict:
    """Compute overall and per-layer L2 norms for each client's delta.

    Returns:
        {
            "overall": [norm_client_0, norm_client_1, ...],
            "per_layer": {
                layer_name: [norm_client_0, norm_client_1, ...],
                ...
            }
        }
    """
    num_clients = len(client_params_list)
    overall_norms = []
    per_layer: Dict[str, List[float]] = {name: [] for name in layer_names}

    for ci in range(num_clients):
        layer_deltas = []
        for li, name in enumerate(layer_names):
            d = client_params_list[ci][li] - global_params[li]
            layer_norm = float(np.linalg.norm(d))
            per_layer[name].append(layer_norm)
            layer_deltas.append(d.ravel())
        full_delta = np.concatenate(layer_deltas)
        overall_norms.append(float(np.linalg.norm(full_delta)))

    return {"overall": overall_norms, "per_layer": per_layer}


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

def compute_cosine_similarity_matrix(deltas: List[np.ndarray]) -> np.ndarray:
    """Compute NxN pairwise cosine similarity matrix.

    Args:
        deltas: List of 1-D delta vectors (one per client).

    Returns:
        NxN numpy array where entry [i,j] = cos(delta_i, delta_j).
    """
    n = len(deltas)
    mat = np.zeros((n, n), dtype=np.float64)
    norms = [np.linalg.norm(d) for d in deltas]

    for i in range(n):
        for j in range(i, n):
            if norms[i] < 1e-12 or norms[j] < 1e-12:
                sim = 0.0
            else:
                sim = float(np.dot(deltas[i], deltas[j]) / (norms[i] * norms[j]))
            mat[i, j] = sim
            mat[j, i] = sim
    return mat


# ---------------------------------------------------------------------------
# Outlier scores
# ---------------------------------------------------------------------------

def compute_outlier_scores(cosine_matrix: np.ndarray) -> np.ndarray:
    """Compute outlier score per client: 1 - mean cos similarity to others.

    Returns:
        1-D array of outlier scores (higher = more different from others).
    """
    n = cosine_matrix.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        others = [cosine_matrix[i, j] for j in range(n) if j != i]
        scores[i] = 1.0 - np.mean(others)
    return scores


# ---------------------------------------------------------------------------
# Subspace residual (PCA/SVD)
# ---------------------------------------------------------------------------

def compute_subspace_residual(
    deltas: List[np.ndarray],
    reference_indices: Optional[List[int]] = None,
    n_components: int = 2,
) -> Dict:
    """Compute PCA subspace residual ratio for each client.

    Fits PCA on the reference clients' deltas (or all if reference_indices is None),
    then for each client computes:
        rho_i = ||delta_i - projection||^2 / ||delta_i||^2

    Args:
        deltas: List of 1-D delta vectors.
        reference_indices: Indices of "IID" / reference clients for fitting PCA.
                          If None, uses all clients.
        n_components: Number of PCA components for the subspace.

    Returns:
        {"residual_ratios": [rho_0, rho_1, ...], "explained_variance_ratio": [...]}
    """
    if reference_indices is None:
        reference_indices = list(range(len(deltas)))

    # Stack reference deltas
    ref_matrix = np.stack([deltas[i] for i in reference_indices])  # (k, d)

    # Center
    mean_vec = ref_matrix.mean(axis=0)
    centered = ref_matrix - mean_vec

    # SVD on centered reference matrix
    # Use min(n_components, min(centered.shape) - 1) to avoid issues
    effective_components = min(n_components, min(centered.shape[0], centered.shape[1]) - 1)
    if effective_components < 1:
        # Not enough data for PCA
        return {
            "residual_ratios": [0.0] * len(deltas),
            "explained_variance_ratio": [],
        }

    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    # Top-k right singular vectors define the subspace
    basis = Vt[:effective_components]  # (k, d)

    # Explained variance
    total_var = np.sum(S ** 2)
    explained = S[:effective_components] ** 2 / total_var if total_var > 1e-12 else np.zeros(effective_components)

    # Project each client's delta and compute residual ratio
    residual_ratios = []
    for delta in deltas:
        centered_delta = delta - mean_vec
        projection = basis.T @ (basis @ centered_delta)  # project onto subspace
        residual = centered_delta - projection
        delta_norm_sq = np.dot(centered_delta, centered_delta)
        if delta_norm_sq < 1e-12:
            residual_ratios.append(0.0)
        else:
            rho = float(np.dot(residual, residual) / delta_norm_sq)
            residual_ratios.append(rho)

    return {
        "residual_ratios": residual_ratios,
        "explained_variance_ratio": explained.tolist(),
    }


# ---------------------------------------------------------------------------
# 2-D PCA embedding
# ---------------------------------------------------------------------------

def compute_pca_2d(deltas: List[np.ndarray]) -> np.ndarray:
    """Project delta vectors into 2-D via PCA for visualization.

    Returns:
        (N, 2) numpy array of 2-D coordinates.
    """
    if len(deltas) < 2:
        return np.zeros((len(deltas), 2))

    mat = np.stack(deltas)  # (N, d)
    mean_vec = mat.mean(axis=0)
    centered = mat - mean_vec

    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    # Project onto first 2 components
    k = min(2, Vt.shape[0])
    coords = centered @ Vt[:k].T  # (N, k)

    if k < 2:
        coords = np.column_stack([coords, np.zeros(len(deltas))])

    return coords


# ---------------------------------------------------------------------------
# Saving helpers
# ---------------------------------------------------------------------------

def save_round_metrics(
    save_dir: str,
    round_num: int,
    cosine_matrix: np.ndarray,
    norms: Dict,
    outlier_scores: np.ndarray,
    subspace_residual: Dict,
    pca_coords: np.ndarray,
    eval_metrics: Dict,
    train_losses: List[float],
    client_names: List[str],
) -> None:
    """Save all metrics for a single round to disk."""
    round_dir = os.path.join(save_dir, f"round_{round_num}")
    os.makedirs(round_dir, exist_ok=True)

    # Cosine similarity matrix as CSV
    import csv
    csv_path = os.path.join(round_dir, "cosine_matrix.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + client_names)
        for i, name in enumerate(client_names):
            writer.writerow([name] + [f"{cosine_matrix[i, j]:.6f}" for j in range(len(client_names))])

    # Norms
    with open(os.path.join(round_dir, "norms.json"), "w") as f:
        json.dump(norms, f, indent=2)

    # Outlier scores
    outlier_dict = {name: float(score) for name, score in zip(client_names, outlier_scores)}
    with open(os.path.join(round_dir, "outlier_scores.json"), "w") as f:
        json.dump(outlier_dict, f, indent=2)

    # Subspace residual
    residual_dict = {
        "residual_ratios": {name: r for name, r in zip(client_names, subspace_residual["residual_ratios"])},
        "explained_variance_ratio": subspace_residual["explained_variance_ratio"],
    }
    with open(os.path.join(round_dir, "subspace_residual.json"), "w") as f:
        json.dump(residual_dict, f, indent=2)

    # PCA 2D coords
    pca_dict = {name: {"x": float(pca_coords[i, 0]), "y": float(pca_coords[i, 1])}
                for i, name in enumerate(client_names)}
    with open(os.path.join(round_dir, "pca_2d.json"), "w") as f:
        json.dump(pca_dict, f, indent=2)

    # Eval metrics
    with open(os.path.join(round_dir, "eval_metrics.json"), "w") as f:
        json.dump(eval_metrics, f, indent=2)

    # Train losses
    loss_dict = {name: loss for name, loss in zip(client_names, train_losses)}
    with open(os.path.join(round_dir, "train_losses.json"), "w") as f:
        json.dump(loss_dict, f, indent=2)


def save_experiment_config(save_dir: str, config: Dict) -> None:
    """Save the full experiment configuration."""
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)


def save_summary(save_dir: str, summary: Dict) -> None:
    """Save aggregated summary across all rounds."""
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
