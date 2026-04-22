"""
Training Utility Module
========================
- train_epoch(): one training epoch with BPR loss and negative sampling
- train_model(): full training loop with validation, returns trained model + val NDCG@10
"""

import torch
import numpy as np
import time
from lightgcn import LightGCN, MatrixFactorization
from evaluate import evaluate, evaluate_quick


def sample_negative(user, train_items_set, n_items, n_users):
    """
    Sample a negative item for a user (item they haven't interacted with).

    Args:
        user: normalized user ID
        train_items_set: set of normalized item IDs the user has interacted with
        n_items: total number of items
        n_users: offset for item IDs (items are in [n_users, n_users+n_items-1])

    Returns:
        neg_item: a normalized item ID not in train_items_set
    """
    while True:
        neg = np.random.randint(n_users, n_users + n_items)
        if neg not in train_items_set:
            return neg


def train_epoch(model, optimizer, train_data, n_items, batch_size=1024):
    """
    Train for one epoch using BPR loss with uniform negative sampling.

    For each positive (user, item) pair in train_data, sample one negative item
    and compute BPR loss.

    Args:
        model: LightGCN or MatrixFactorization model
        optimizer: torch optimizer
        train_data: dict {norm_user_id: [norm_item_ids]}
        n_items: total number of items
        batch_size: training batch size

    Returns:
        avg_loss: average BPR loss over all batches
    """
    model.train()
    n_users = model.n_users
    device = next(model.parameters()).device

    # Build flat training pairs: (user, pos_item)
    users_list = []
    items_list = []
    for user, items in train_data.items():
        for item in items:
            users_list.append(user)
            items_list.append(item)

    users_arr = np.array(users_list)
    items_arr = np.array(items_list)
    n_pairs = len(users_arr)

    # Pre-build train sets for fast negative sampling
    train_sets = {u: set(items) for u, items in train_data.items()}

    # Shuffle
    perm = np.random.permutation(n_pairs)
    users_arr = users_arr[perm]
    items_arr = items_arr[perm]

    total_loss = 0.0
    n_batches = 0

    for start in range(0, n_pairs, batch_size):
        end = min(start + batch_size, n_pairs)
        batch_users = users_arr[start:end]
        batch_pos = items_arr[start:end]

        # Sample negatives
        batch_neg = np.array([
            sample_negative(u, train_sets[u], n_items, n_users)
            for u in batch_users
        ])

        # Convert to tensors
        users_t = torch.LongTensor(batch_users).to(device)
        pos_t = torch.LongTensor(batch_pos).to(device)
        neg_t = torch.LongTensor(batch_neg).to(device)

        # Forward + backward
        optimizer.zero_grad()
        loss = model.bpr_loss(users_t, pos_t, neg_t)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss


def train_model(config_dict, train_data, val_data, edge_list, n_users, n_items,
                n_epochs=50, quick=False, verbose=True, model_type="lightgcn"):
    """
    Full training pipeline: build model from config, train, evaluate.

    Args:
        config_dict: dict with keys:
            - embedding_dim (int)
            - n_layers (int)
            - dropout (float)
            - learning_rate (float)
        train_data: dict {norm_user_id: [norm_item_ids]}
        val_data: dict {norm_user_id: [norm_item_ids]}
        edge_list: list of (user, item) tuples for graph construction
        n_users: number of users
        n_items: number of items
        n_epochs: number of training epochs
        quick: if True, use evaluate_quick (500 users) instead of full evaluate
        verbose: if True, print epoch-level progress
        model_type: "lightgcn" or "mf" (matrix factorization)

    Returns:
        model: trained model
        val_ndcg: NDCG@10 on validation set after training
    """
    embedding_dim = config_dict["embedding_dim"]
    n_layers = config_dict.get("n_layers", 2)
    dropout = config_dict.get("dropout", 0.0)
    learning_rate = config_dict["learning_rate"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    if model_type == "mf":
        model = MatrixFactorization(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=embedding_dim,
            device=device,
        )
        if verbose:
            print(f"[Trainer] MF model — dim={embedding_dim}, lr={learning_rate}")
    else:
        model = LightGCN(
            n_users=n_users,
            n_items=n_items,
            edge_list=edge_list,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
            dropout=dropout,
            device=device,
        )
        if verbose:
            print(f"[Trainer] LightGCN — layers={n_layers}, dim={embedding_dim}, "
                  f"dropout={dropout}, lr={learning_rate}")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    best_val_ndcg = 0.0
    best_epoch = 0
    patience = 15
    no_improve_count = 0
    best_state_dict = None

    for epoch in range(1, n_epochs + 1):
        t_start = time.time()

        # Train one epoch
        avg_loss = train_epoch(model, optimizer, train_data, n_items, batch_size=1024)

        t_elapsed = time.time() - t_start

        # Evaluate periodically (every 5 epochs for full training, every epoch for quick)
        if quick or epoch == n_epochs or epoch % 5 == 0:
            if quick:
                val_results = evaluate_quick(model, val_data, train_data, k=10)
            else:
                val_results = evaluate_quick(model, val_data, train_data, k=10,
                                             n_sample_users=1000)

            val_ndcg = val_results["ndcg"]

            if val_ndcg > best_val_ndcg:
                best_val_ndcg = val_ndcg
                best_epoch = epoch
                no_improve_count = 0
                best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                no_improve_count += 1
                if not quick and no_improve_count >= patience:
                    if verbose:
                        print(f"  [Early Stop] No improvement for {patience} checks. Stopping.")
                    model.load_state_dict(best_state_dict)
                    break

            if verbose:
                print(f"  Epoch {epoch:3d}/{n_epochs} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Val NDCG@10: {val_ndcg:.4f} | "
                      f"Best: {best_val_ndcg:.4f} (ep {best_epoch}) | "
                      f"Time: {t_elapsed:.1f}s")
        else:
            if verbose:
                print(f"  Epoch {epoch:3d}/{n_epochs} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Time: {t_elapsed:.1f}s")

        scheduler.step()

    # Final validation

    # Final validation
    if quick:
        final_results = evaluate_quick(model, val_data, train_data, k=10)
    else:
        final_results = evaluate(model, val_data, train_data, k=10)

    val_ndcg = final_results["ndcg"]

    if verbose:
        print(f"[Trainer] Training complete — Final Val NDCG@10: {val_ndcg:.4f}")

    return model, val_ndcg


if __name__ == "__main__":
    import os
    import pickle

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

    # Quick test: train LightGCN for 3 epochs with quick eval
    print("\n--- Quick Training Test (LightGCN, 3 epochs) ---")
    config = {
        "embedding_dim": 64,
        "n_layers": 2,
        "dropout": 0.0,
        "learning_rate": 0.001,
    }
    model, val_ndcg = train_model(
        config_dict=config,
        train_data=train_dict,
        val_data=val_dict,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        n_epochs=3,
        quick=True,
        verbose=True,
        model_type="lightgcn",
    )
    print(f"Final Val NDCG@10: {val_ndcg:.4f}")

    # Quick test: train MF for 3 epochs
    print("\n--- Quick Training Test (MF, 3 epochs) ---")
    mf_config = {
        "embedding_dim": 64,
        "learning_rate": 0.001,
    }
    mf_model, mf_val_ndcg = train_model(
        config_dict=mf_config,
        train_data=train_dict,
        val_data=val_dict,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        n_epochs=3,
        quick=True,
        verbose=True,
        model_type="mf",
    )
    print(f"MF Final Val NDCG@10: {mf_val_ndcg:.4f}")

    print("\n✓ Trainer module verified!")
