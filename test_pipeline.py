"""
Quick end-to-end pipeline test with reduced parameters.
Uses: pop_size=4, n_generations=2, fitness_epochs=2, full_train_epochs=3
Saves to separate directories so it doesn't interfere with the real run.
"""

import os
import sys
import json
import time
import shutil
import torch

from data_preprocessing import preprocess, load_processed_data
from lightgcn import LightGCN, MatrixFactorization
from trainer import train_model
from evaluate import evaluate
from ga_optimizer1 import run_ga
from baselines import evaluate_all_models, print_comparison_table


DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(DATA_DIR, "test_run")
TEST_MODELS_DIR = os.path.join(TEST_DIR, "models")
TEST_CHECKPOINTS_DIR = os.path.join(TEST_DIR, "checkpoints")

# Reduced params for quick test
FULL_TRAIN_EPOCHS = 3
GA_PARAMS = {
    "population_size": 4,
    "n_generations": 2,
    "crossover_rate": 0.8,
    "mutation_rate": 0.15,
    "tournament_k": 2,
    "fitness_epochs": 2,
}


def main():
    total_start = time.time()

    # Clean previous test run
    if os.path.exists(TEST_DIR):
        shutil.rmtree(TEST_DIR)
    os.makedirs(TEST_MODELS_DIR, exist_ok=True)

    # STEP 1: Load data
    print("\n" + "=" * 60)
    print("  TEST STEP 1: Load Data")
    print("=" * 60)
    data = load_processed_data(DATA_DIR)
    n_users = data["n_users"]
    n_items = data["n_items"]
    edge_list = data["edge_list"]
    train_dict = data["train_dict"]
    val_dict = data["val_dict"]
    test_dict = data["test_dict"]

    # STEP 2: GA Optimization (mini)
    print("\n" + "=" * 60)
    print("  TEST STEP 2: GA Optimization (pop=4, gen=2)")
    print("=" * 60)
    best_chromo, best_config, fitness_history, all_history = run_ga(
        train_data=train_dict,
        val_data=val_dict,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        ga_params=GA_PARAMS,
        checkpoint_dir=TEST_CHECKPOINTS_DIR,
    )
    print(f"\n  GA Best Config: {best_config}")

    # STEP 3: Train GA model (3 epochs)
    print("\n" + "=" * 60)
    print("  TEST STEP 3: Train GA-Optimized LightGCN (3 epochs)")
    print("=" * 60)
    ga_model, ga_val = train_model(
        config_dict=best_config,
        train_data=train_dict, val_data=val_dict,
        edge_list=edge_list, n_users=n_users, n_items=n_items,
        n_epochs=FULL_TRAIN_EPOCHS, quick=False, verbose=True,
        model_type="lightgcn",
    )

    # STEP 4: Train baselines (3 epochs each)
    print("\n" + "=" * 60)
    print("  TEST STEP 4: Train Baselines (3 epochs each)")
    print("=" * 60)

    # MF
    print("\n  --- MF ---")
    mf_config = {"embedding_dim": 64, "learning_rate": 0.001}
    mf_model, _ = train_model(
        mf_config, train_dict, val_dict, edge_list, n_users, n_items,
        n_epochs=FULL_TRAIN_EPOCHS, quick=False, verbose=True, model_type="mf",
    )

    # LightGCN Default
    print("\n  --- LightGCN Default ---")
    lgcn_config = {"embedding_dim": 64, "n_layers": 2, "learning_rate": 0.001, "dropout": 0.0}
    lgcn_model, _ = train_model(
        lgcn_config, train_dict, val_dict, edge_list, n_users, n_items,
        n_epochs=FULL_TRAIN_EPOCHS, quick=False, verbose=True, model_type="lightgcn",
    )

    # RandomSearch (just 4 configs for speed)
    print("\n  --- RandomSearch (4 configs) ---")
    from ga_optimizer1 import random_search
    rs_config, rs_fitness = random_search(
        train_dict, val_dict, edge_list, n_users, n_items,
        n_configs=4, fitness_epochs=2,
    )
    rs_model, _ = train_model(
        rs_config, train_dict, val_dict, edge_list, n_users, n_items,
        n_epochs=FULL_TRAIN_EPOCHS, quick=False, verbose=True, model_type="lightgcn",
    )

    # STEP 5: Evaluate all
    print("\n" + "=" * 60)
    print("  TEST STEP 5: Evaluate All Models")
    print("=" * 60)
    models_dict = {
        "MF": mf_model,
        "LightGCN_Default": lgcn_model,
        "RandomSearch": rs_model,
        "GA_LightGCN": ga_model,
    }
    results = evaluate_all_models(models_dict, test_dict, train_dict)

    # STEP 6: Save results
    results_json = {
        "ga_best_config": best_config,
        "ga_fitness_history": fitness_history,
        "results": results,
    }
    results_path = os.path.join(TEST_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results_json, f, indent=2)

    # STEP 7: Print table
    print_comparison_table(results)

    elapsed = time.time() - total_start
    print(f"\n  Test pipeline completed in {elapsed / 60:.1f} minutes")
    print(f"  Results saved to {results_path}")

    # Cleanup
    print(f"\n  Test artifacts in {TEST_DIR} (safe to delete)")
    print("  ✓ End-to-end pipeline test PASSED!")


if __name__ == "__main__":
    main()
