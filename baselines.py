"""
Baselines Module
=================
Three baseline models for comparison against GA-optimized LightGCN:

1. MatrixFactorization (MF): basic embedding dot product with BPR loss, no graph
2. LightGCN_Default: LightGCN with default hyperparameters
3. RandomSearch: randomly sample 20 configs (same budget as GA), pick best
"""

import time
from trainer import train_model
from evaluate import evaluate
from ga_optimizer1 import random_search


def train_mf_baseline(train_data, val_data, edge_list, n_users, n_items,
                      n_epochs=50):
    """
    Train a Matrix Factorization baseline (no graph structure).
    Uses embedding_dim=64, lr=0.001.

    Returns:
        model: trained MF model
        config: config dict used
    """
    config = {
        "embedding_dim": 64,
        "learning_rate": 0.001,
    }

    print("\n" + "=" * 60)
    print("  Baseline 1: Matrix Factorization (MF)")
    print("=" * 60)
    print(f"  Config: dim={config['embedding_dim']}, lr={config['learning_rate']}")
    print(f"  Training for {n_epochs} epochs...")

    t0 = time.time()
    model, val_ndcg = train_model(
        config_dict=config,
        train_data=train_data,
        val_data=val_data,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        n_epochs=n_epochs,
        quick=False,
        verbose=True,
        model_type="mf",
    )
    elapsed = time.time() - t0

    print(f"  MF Training complete in {elapsed:.0f}s — Val NDCG@10: {val_ndcg:.4f}")

    return model, config


def train_lightgcn_default_baseline(train_data, val_data, edge_list,
                                     n_users, n_items, n_epochs=50):
    """
    Train LightGCN with default (unoptimized) hyperparameters.
    Default: embedding_dim=64, n_layers=2, lr=0.001, dropout=0.0

    Returns:
        model: trained LightGCN model
        config: config dict used
    """
    config = {
        "embedding_dim": 64,
        "n_layers": 2,
        "learning_rate": 0.001,
        "dropout": 0.0,
    }

    print("\n" + "=" * 60)
    print("  Baseline 2: LightGCN with Default Hyperparameters")
    print("=" * 60)
    print(f"  Config: layers={config['n_layers']}, dim={config['embedding_dim']}, "
          f"lr={config['learning_rate']}, dropout={config['dropout']}")
    print(f"  Training for {n_epochs} epochs...")

    t0 = time.time()
    model, val_ndcg = train_model(
        config_dict=config,
        train_data=train_data,
        val_data=val_data,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        n_epochs=n_epochs,
        quick=False,
        verbose=True,
        model_type="lightgcn",
    )
    elapsed = time.time() - t0

    print(f"  LightGCN_Default training complete in {elapsed:.0f}s — "
          f"Val NDCG@10: {val_ndcg:.4f}")

    return model, config


def train_random_search_baseline(train_data, val_data, edge_list,
                                  n_users, n_items,
                                  n_configs=20, fitness_epochs=5,
                                  full_train_epochs=50):
    """
    Random search baseline: sample n_configs random configurations,
    evaluate each for fitness_epochs, pick the best, then fully train it.

    Returns:
        model: trained LightGCN with best random config
        config: best config found by random search
    """
    print("\n" + "=" * 60)
    print("  Baseline 3: Random Search")
    print("=" * 60)

    # Phase 1: Search (same budget as GA: 20 configurations × 5 epochs)
    t0 = time.time()
    best_config, best_fitness = random_search(
        train_data=train_data,
        val_data=val_data,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        n_configs=n_configs,
        fitness_epochs=fitness_epochs,
    )
    search_time = time.time() - t0

    print(f"\n  Random Search completed in {search_time:.0f}s")
    print(f"  Best config found: {best_config}")
    print(f"  Search fitness: {best_fitness:.4f}")

    # Phase 2: Full training with best config
    print(f"\n  Now fully training best config for {full_train_epochs} epochs...")
    t0 = time.time()
    model, val_ndcg = train_model(
        config_dict=best_config,
        train_data=train_data,
        val_data=val_data,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        n_epochs=full_train_epochs,
        quick=False,
        verbose=True,
        model_type="lightgcn",
    )
    train_time = time.time() - t0

    print(f"  RandomSearch full training complete in {train_time:.0f}s — "
          f"Val NDCG@10: {val_ndcg:.4f}")

    return model, best_config


def evaluate_all_models(models_dict, test_data, train_data):
    """
    Evaluate all models on the test set and return results.

    Args:
        models_dict: dict of {"model_name": model_object}
        test_data: test dict
        train_data: train dict

    Returns:
        results: dict of {"model_name": {"ndcg": x, "recall": x, "hr": x}}
    """
    print("\n" + "=" * 60)
    print("  Final Test Set Evaluation")
    print("=" * 60)

    results = {}
    for name, model in models_dict.items():
        print(f"\n  Evaluating {name}...")
        t0 = time.time()
        metrics = evaluate(model, test_data, train_data, k=10)
        elapsed = time.time() - t0
        results[name] = metrics
        print(f"    NDCG@10:   {metrics['ndcg']:.4f}")
        print(f"    Recall@10: {metrics['recall']:.4f}")
        print(f"    HR@10:     {metrics['hr']:.4f}")
        print(f"    Time:      {elapsed:.1f}s")

    return results


def print_comparison_table(results):
    """
    Print a clean comparison table of all model results.

    Args:
        results: dict of {"model_name": {"ndcg": x, "recall": x, "hr": x}}
    """
    print("\n" + "=" * 70)
    print("  Model Comparison — Test Set Results")
    print("=" * 70)
    print(f"  {'Model':<20} {'NDCG@10':>10} {'Recall@10':>12} {'HR@10':>10}")
    print("  " + "-" * 54)

    # Find the best model for highlighting
    best_model = max(results, key=lambda m: results[m]["ndcg"])

    for name, metrics in results.items():
        marker = " ★" if name == best_model else ""
        print(f"  {name:<20} {metrics['ndcg']:>10.4f} {metrics['recall']:>12.4f} "
              f"{metrics['hr']:>10.4f}{marker}")

    print("  " + "-" * 54)

    # Show improvement of GA over default
    if "GA_LightGCN" in results and "LightGCN_Default" in results:
        ga = results["GA_LightGCN"]
        default = results["LightGCN_Default"]
        print(f"\n  GA_LightGCN vs LightGCN_Default improvement:")
        for metric in ["ndcg", "recall", "hr"]:
            if default[metric] > 0:
                pct = (ga[metric] - default[metric]) / default[metric] * 100
                print(f"    {metric.upper():>10}: {pct:+.2f}%")

    print("=" * 70)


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
    test_dict = data["test_dict"]

    # Quick test: train MF for 3 epochs only (full baselines run from main.py)
    print("\n*** Quick Baselines Test (3 epochs each) ***\n")

    # Test MF baseline
    mf_config = {"embedding_dim": 64, "learning_rate": 0.001}
    print("Training MF (3 epochs)...")
    mf_model, _ = train_model(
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

    # Test LightGCN default
    lgcn_config = {
        "embedding_dim": 64, "n_layers": 2,
        "learning_rate": 0.001, "dropout": 0.0,
    }
    print("\nTraining LightGCN_Default (3 epochs)...")
    lgcn_model, _ = train_model(
        config_dict=lgcn_config,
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

    # Quick evaluation
    models = {"MF": mf_model, "LightGCN_Default": lgcn_model}
    results = evaluate_all_models(models, test_dict, train_dict)
    print_comparison_table(results)

    print("\n✓ Baselines module verified!")
