"""
Evaluation Module
==================
- evaluate(): full evaluation on all users — NDCG@K, Recall@K, HR@K
- evaluate_quick(): fast evaluation on sampled users (for GA fitness)
"""

import torch
import numpy as np
import math


def compute_ndcg_at_k(ranked_list, ground_truth, k):
    """
    Compute NDCG@K (Normalized Discounted Cumulative Gain).

    Args:
        ranked_list: list of recommended item IDs (top-K, ordered by score)
        ground_truth: set of relevant item IDs
        k: cutoff

    Returns:
        ndcg score (float)
    """
    dcg = 0.0
    for i, item in enumerate(ranked_list[:k]):
        if item in ground_truth:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because positions are 1-indexed

    # Ideal DCG: all relevant items ranked at the top
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_recall_at_k(ranked_list, ground_truth, k):
    """
    Compute Recall@K = |recommended ∩ relevant| / |relevant|

    Args:
        ranked_list: list of recommended item IDs (top-K)
        ground_truth: set of relevant item IDs
        k: cutoff

    Returns:
        recall score (float)
    """
    if len(ground_truth) == 0:
        return 0.0
    hits = len(set(ranked_list[:k]) & ground_truth)
    return hits / len(ground_truth)


def compute_hr_at_k(ranked_list, ground_truth, k):
    """
    Compute Hit Rate@K (HR@K).
    HR = 1 if at least one relevant item is in top-K, else 0.

    Args:
        ranked_list: list of recommended item IDs (top-K)
        ground_truth: set of relevant item IDs
        k: cutoff

    Returns:
        1.0 or 0.0
    """
    hits = len(set(ranked_list[:k]) & ground_truth)
    return 1.0 if hits > 0 else 0.0


def evaluate(model, test_data, train_data, k=10, batch_size=256):
    """
    Full evaluation on ALL users in test_data.

    For each user:
    1. Score all items
    2. Exclude items already in training set
    3. Get top-K items
    4. Compute NDCG@K, Recall@K, HR@K

    Args:
        model: trained model with get_all_ratings(user_ids) method
        test_data: dict {norm_user_id: [norm_item_ids]} — ground truth
        train_data: dict {norm_user_id: [norm_item_ids]} — to exclude
        k: top-K cutoff (default 10)
        batch_size: number of users to process at once

    Returns:
        dict with keys: "ndcg", "recall", "hr" — averaged over all users
    """
    model.eval()

    n_users = model.n_users
    n_items = model.n_items
    n_users_offset = n_users  # items are indexed from n_users

    test_users = list(test_data.keys())
    n_test_users = len(test_users)

    if n_test_users == 0:
        return {"ndcg": 0.0, "recall": 0.0, "hr": 0.0}

    ndcg_list = []
    recall_list = []
    hr_list = []

    with torch.no_grad():
        for start in range(0, n_test_users, batch_size):
            end = min(start + batch_size, n_test_users)
            batch_users = test_users[start:end]
            user_tensor = torch.LongTensor(batch_users).to(
                next(model.parameters()).device
            )

            # Get scores for all items: (batch_size, n_items)
            scores = model.get_all_ratings(user_tensor)

            for idx, user in enumerate(batch_users):
                user_scores = scores[idx].cpu().numpy()

                # Mask out training items (set score to -inf)
                if user in train_data:
                    train_items = train_data[user]
                    # Convert normalized item IDs to 0-indexed item positions
                    train_item_indices = [item - n_users_offset for item in train_items]
                    # Filter valid indices
                    valid_mask = [
                        i for i in train_item_indices
                        if 0 <= i < n_items
                    ]
                    user_scores[valid_mask] = -np.inf

                # Get top-K item indices (0-indexed relative to items)
                top_k_indices = np.argpartition(user_scores, -k)[-k:]
                top_k_indices = top_k_indices[np.argsort(-user_scores[top_k_indices])]

                # Convert back to normalized item IDs for comparison with test_data
                top_k_items = [idx_item + n_users_offset for idx_item in top_k_indices]

                # Ground truth
                ground_truth = set(test_data[user])

                # Compute metrics
                ndcg_list.append(compute_ndcg_at_k(top_k_items, ground_truth, k))
                recall_list.append(compute_recall_at_k(top_k_items, ground_truth, k))
                hr_list.append(compute_hr_at_k(top_k_items, ground_truth, k))

    results = {
        "ndcg": float(np.mean(ndcg_list)),
        "recall": float(np.mean(recall_list)),
        "hr": float(np.mean(hr_list)),
    }

    return results


def evaluate_quick(model, val_data, train_data, k=10, n_sample_users=500,
                   batch_size=256, seed=42):
    """
    Quick evaluation on a SAMPLE of users for fast fitness estimation during GA.
    Identical logic to evaluate(), but only evaluates n_sample_users random users.

    Args:
        model: trained model
        val_data: dict {norm_user_id: [norm_item_ids]}
        train_data: dict {norm_user_id: [norm_item_ids]}
        k: top-K cutoff
        n_sample_users: number of users to sample (default 500)
        batch_size: batch size for scoring
        seed: random seed for reproducibility

    Returns:
        dict with keys: "ndcg", "recall", "hr"
    """
    # Sample users
    all_val_users = list(val_data.keys())
    rng = np.random.RandomState(seed)

    if len(all_val_users) <= n_sample_users:
        sampled_users = all_val_users
    else:
        sampled_users = rng.choice(all_val_users, size=n_sample_users, replace=False).tolist()

    # Build a sub-dict for sampled users
    sampled_val_data = {u: val_data[u] for u in sampled_users}

    return evaluate(model, sampled_val_data, train_data, k=k, batch_size=batch_size)


if __name__ == "__main__":
    import os
    import pickle
    from lightgcn import LightGCN, MatrixFactorization

    # Load processed data
    data_dir = os.path.dirname(os.path.abspath(__file__))
    pkl_path = os.path.join(data_dir, "processed_data.pkl")

    print("Loading processed data...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    n_users = data["n_users"]
    n_items = data["n_items"]
    edge_list = data["edge_list"]
    train_dict = data["train_dict"]
    val_dict = data["val_dict"]
    test_dict = data["test_dict"]

    # Build an untrained LightGCN model (random embeddings)
    print("\nBuilding untrained LightGCN model...")
    model = LightGCN(
        n_users=n_users,
        n_items=n_items,
        edge_list=edge_list,
        embedding_dim=64,
        n_layers=2,
        dropout=0.0
    )

    # Test full evaluation (untrained model — scores should be near random)
    print("\n--- Full Evaluation (untrained, expect low scores) ---")
    results = evaluate(model, test_dict, train_dict, k=10)
    print(f"  NDCG@10:   {results['ndcg']:.4f}")
    print(f"  Recall@10: {results['recall']:.4f}")
    print(f"  HR@10:     {results['hr']:.4f}")

    # Test quick evaluation
    print("\n--- Quick Evaluation (500 sampled users) ---")
    quick_results = evaluate_quick(model, val_dict, train_dict, k=10, n_sample_users=500)
    print(f"  NDCG@10:   {quick_results['ndcg']:.4f}")
    print(f"  Recall@10: {quick_results['recall']:.4f}")
    print(f"  HR@10:     {quick_results['hr']:.4f}")

    # Test with MF baseline too
    print("\n--- MF Baseline Evaluation (untrained) ---")
    mf = MatrixFactorization(n_users, n_items, embedding_dim=64)
    mf_results = evaluate_quick(mf, val_dict, train_dict, k=10, n_sample_users=500)
    print(f"  NDCG@10:   {mf_results['ndcg']:.4f}")
    print(f"  Recall@10: {mf_results['recall']:.4f}")
    print(f"  HR@10:     {mf_results['hr']:.4f}")

    print("\n✓ Evaluation module verified!")
