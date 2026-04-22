"""
Genetic Algorithm Optimizer for LightGCN Hyperparameters
=========================================================
Pure Python GA (no external GA libraries).

Chromosome: list of 4 integer indices mapping to hyperparameter values.
  Gene 0: n_layers     → [1, 2, 3, 4]
  Gene 1: embedding_dim → [32, 64, 128, 256]
  Gene 2: learning_rate → [0.001, 0.003, 0.005, 0.01]
  Gene 3: dropout       → [0.0, 0.1, 0.2, 0.3]

GA operators: tournament selection, single-point crossover, uniform mutation.
Fitness: NDCG@10 on validation set after 5 quick-training epochs.
"""

import numpy as np
import time
import copy
import os
import pickle
import json
from trainer import train_model


# ============================================================
#  Search Space Definition
# ============================================================

SEARCH_SPACE = {
    "n_layers":      [1, 2, 3, 4],
    "embedding_dim": [32, 64, 128, 256],
    "learning_rate": [0.0005, 0.001, 0.003, 0.005],
    "dropout":       [0.0, 0.1, 0.2, 0.3],
}

GENE_NAMES = ["n_layers", "embedding_dim", "learning_rate", "dropout"]
GENE_SIZES = [len(SEARCH_SPACE[g]) for g in GENE_NAMES]  # [4, 4, 4, 4]
N_GENES = len(GENE_NAMES)  # 4

# GA Parameters
DEFAULT_GA_PARAMS = {
    "population_size": 16,
    "n_generations": 12,
    "crossover_rate": 0.8,
    "mutation_rate": 0.15,
    "tournament_k": 3,
    "fitness_epochs": 8,  # epochs per fitness evaluation
}


# ============================================================
#  Chromosome Operations
# ============================================================

def random_chromosome():
    """Create a random chromosome (list of gene indices)."""
    return [np.random.randint(0, size) for size in GENE_SIZES]


def decode_chromosome(chromosome):
    """
    Decode a chromosome into a config dict.

    Args:
        chromosome: list of 4 integers (gene indices)

    Returns:
        config: dict with keys n_layers, embedding_dim, learning_rate, dropout
    """
    config = {}
    for i, gene_name in enumerate(GENE_NAMES):
        config[gene_name] = SEARCH_SPACE[gene_name][chromosome[i]]
    return config


def chromosome_to_string(chromosome):
    """Human-readable string representation of a chromosome."""
    config = decode_chromosome(chromosome)
    return (f"layers={config['n_layers']}, dim={config['embedding_dim']}, "
            f"lr={config['learning_rate']}, dropout={config['dropout']}")


# ============================================================
#  Population Initialization
# ============================================================

def initialize_population(pop_size):
    """
    Create initial population of random chromosomes.

    Args:
        pop_size: number of individuals

    Returns:
        population: list of chromosomes
    """
    population = [random_chromosome() for _ in range(pop_size)]
    return population


# ============================================================
#  Fitness Evaluation
# ============================================================

def fitness(chromosome, train_data, val_data, edge_list, n_users, n_items,
            n_epochs=5):
    """
    Evaluate fitness of a chromosome by training a LightGCN model with the
    decoded hyperparameters for a few epochs and measuring NDCG@10 on the
    validation set (quick eval with 500 sampled users).

    Args:
        chromosome: list of 4 gene indices
        train_data: training dict
        val_data: validation dict
        edge_list: graph edge list
        n_users, n_items: dataset dimensions
        n_epochs: number of training epochs (default 5 for quick fitness)

    Returns:
        ndcg: NDCG@10 on validation set (float)
    """
    config = decode_chromosome(chromosome)

    model, val_ndcg = train_model(
        config_dict=config,
        train_data=train_data,
        val_data=val_data,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        n_epochs=n_epochs,
        quick=True,
        verbose=False,
        model_type="lightgcn",
    )

    return val_ndcg


# ============================================================
#  Selection
# ============================================================

def tournament_selection(population, fitness_scores, k=3):
    """
    Tournament selection: randomly pick k individuals, return the best one.

    Args:
        population: list of chromosomes
        fitness_scores: list of fitness values (same order as population)
        k: tournament size

    Returns:
        selected: a copy of the winning chromosome
    """
    pop_size = len(population)
    tournament_indices = np.random.choice(pop_size, size=k, replace=False)
    best_idx = tournament_indices[0]
    for idx in tournament_indices[1:]:
        if fitness_scores[idx] > fitness_scores[best_idx]:
            best_idx = idx
    return copy.deepcopy(population[best_idx])


# ============================================================
#  Crossover
# ============================================================

def single_point_crossover(parent1, parent2, crossover_rate=0.8):
    """
    Single-point crossover between two parents.

    With probability crossover_rate, pick a random crossover point and
    swap genes after that point. Otherwise, return copies of parents.

    Args:
        parent1, parent2: chromosomes (lists of gene indices)
        crossover_rate: probability of performing crossover

    Returns:
        child1, child2: offspring chromosomes
    """
    child1 = copy.deepcopy(parent1)
    child2 = copy.deepcopy(parent2)

    if np.random.random() < crossover_rate:
        # Crossover point: between gene positions 1 and N_GENES-1
        point = np.random.randint(1, N_GENES)  # 1, 2, or 3
        child1[point:] = parent2[point:]
        child2[point:] = parent1[point:]

    return child1, child2


# ============================================================
#  Mutation
# ============================================================

def mutate(chromosome, mutation_rate=0.15):
    """
    Mutation: with probability mutation_rate, randomly change one gene
    to a different value.

    Args:
        chromosome: list of gene indices (modified in-place)
        mutation_rate: probability of mutation

    Returns:
        chromosome: (possibly mutated) chromosome
    """
    if np.random.random() < mutation_rate:
        # Pick a random gene to mutate
        gene_idx = np.random.randint(0, N_GENES)
        # Pick a new value different from the current one
        current_val = chromosome[gene_idx]
        possible_vals = [v for v in range(GENE_SIZES[gene_idx]) if v != current_val]
        if possible_vals:
            chromosome[gene_idx] = np.random.choice(possible_vals)

    return chromosome


# ============================================================
#  Main GA Loop
# ============================================================

def _get_checkpoint_path(checkpoint_dir):
    """Get the checkpoint file path."""
    return os.path.join(checkpoint_dir, "ga_checkpoint.pkl")


def _save_checkpoint(checkpoint_dir, state):
    """Save GA state to checkpoint file."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = _get_checkpoint_path(checkpoint_dir)
    with open(path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  [CHECKPOINT] Saved to {path}")


def _load_checkpoint(checkpoint_dir):
    """Load GA state from checkpoint file if it exists."""
    path = _get_checkpoint_path(checkpoint_dir)
    if os.path.exists(path):
        with open(path, "rb") as f:
            state = pickle.load(f)
        print(f"  [CHECKPOINT] Loaded from {path}")
        return state
    return None


def run_ga(train_data, val_data, edge_list, n_users, n_items,
           ga_params=None, checkpoint_dir=None):
    """
    Run the full Genetic Algorithm optimization with checkpoint/resume support.

    Args:
        train_data: training dict
        val_data: validation dict
        edge_list: graph edge list
        n_users, n_items: dataset dimensions
        ga_params: dict overriding DEFAULT_GA_PARAMS (optional)
        checkpoint_dir: directory to save/load checkpoints (optional).
                        If None, defaults to data_dir/checkpoints/

    Returns:
        best_chromosome: best chromosome found
        best_config: decoded config dict of best chromosome
        fitness_history: list of best fitness per generation
        all_individuals_history: list of dicts for logging
    """
    params = {**DEFAULT_GA_PARAMS, **(ga_params or {})}
    pop_size = params["population_size"]
    n_generations = params["n_generations"]
    crossover_rate = params["crossover_rate"]
    mutation_rate = params["mutation_rate"]
    tournament_k = params["tournament_k"]
    fitness_epochs = params["fitness_epochs"]

    # Default checkpoint directory
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "checkpoints"
        )

    print("=" * 70)
    print("  Genetic Algorithm — LightGCN Hyperparameter Optimization")
    print("=" * 70)
    print(f"  Population size:  {pop_size}")
    print(f"  Generations:      {n_generations}")
    print(f"  Crossover rate:   {crossover_rate}")
    print(f"  Mutation rate:    {mutation_rate}")
    print(f"  Tournament k:     {tournament_k}")
    print(f"  Fitness epochs:   {fitness_epochs}")
    print(f"  Search space:     {np.prod(GENE_SIZES)} configurations")
    print(f"  Checkpoint dir:   {checkpoint_dir}")
    print("=" * 70)

    # Try to resume from checkpoint
    start_gen = 1
    checkpoint = _load_checkpoint(checkpoint_dir)

    if checkpoint is not None:
        start_gen = checkpoint["completed_generation"] + 1
        population = checkpoint["population"]
        fitness_history = checkpoint["fitness_history"]
        all_individuals_history = checkpoint["all_individuals_history"]
        global_best_fitness = checkpoint["global_best_fitness"]
        global_best_chromosome = checkpoint["global_best_chromosome"]
        print(f"  [RESUME] Resuming from generation {start_gen} "
              f"(completed {start_gen - 1}/{n_generations})")
        print(f"  [RESUME] Global best so far: NDCG@10={global_best_fitness:.4f}")

        if start_gen > n_generations:
            print(f"  [RESUME] All {n_generations} generations already completed!")
            best_config = decode_chromosome(global_best_chromosome)
            return (global_best_chromosome, best_config,
                    fitness_history, all_individuals_history)
    else:
        # Fresh start
        population = initialize_population(pop_size)
        fitness_history = []
        all_individuals_history = []
        global_best_fitness = -1.0
        global_best_chromosome = None

    for gen in range(start_gen, n_generations + 1):
        gen_start = time.time()
        print(f"\n--- Generation {gen}/{n_generations} ---")

        # Evaluate fitness of each individual
        fitness_scores = []
        for i, chromo in enumerate(population):
            config = decode_chromosome(chromo)
            t0 = time.time()
            fit = fitness(
                chromo, train_data, val_data, edge_list,
                n_users, n_items, n_epochs=fitness_epochs
            )
            t1 = time.time()
            fitness_scores.append(fit)

            # Log individual
            all_individuals_history.append({
                "generation": gen,
                "individual": i,
                "chromosome": chromo.copy(),
                "config": config,
                "fitness": fit,
                "time": round(t1 - t0, 1),
            })

            print(f"  [{i+1:2d}/{pop_size}] {chromosome_to_string(chromo)} "
                  f"→ NDCG@10={fit:.4f} ({t1-t0:.0f}s)")

        # Track generation statistics
        gen_best_idx = np.argmax(fitness_scores)
        gen_best_fitness = fitness_scores[gen_best_idx]
        gen_best_chromo = population[gen_best_idx]
        gen_avg_fitness = np.mean(fitness_scores)

        fitness_history.append(gen_best_fitness)

        if gen_best_fitness > global_best_fitness:
            global_best_fitness = gen_best_fitness
            global_best_chromosome = copy.deepcopy(gen_best_chromo)

        gen_elapsed = time.time() - gen_start
        print(f"\n  Gen {gen} Summary:")
        print(f"    Best:  {chromosome_to_string(gen_best_chromo)} "
              f"→ NDCG@10={gen_best_fitness:.4f}")
        print(f"    Avg:   NDCG@10={gen_avg_fitness:.4f}")
        print(f"    Global Best: NDCG@10={global_best_fitness:.4f}")
        print(f"    Time:  {gen_elapsed:.0f}s")

        # === Create next generation (even for last gen, so checkpoint is clean) ===
        new_population = []

        # Elitism: carry over the best individual
        new_population.append(copy.deepcopy(population[gen_best_idx]))

        # Fill the rest with selection, crossover, mutation
        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, fitness_scores, k=tournament_k)
            parent2 = tournament_selection(population, fitness_scores, k=tournament_k)

            child1, child2 = single_point_crossover(parent1, parent2, crossover_rate)

            child1 = mutate(child1, mutation_rate)
            child2 = mutate(child2, mutation_rate)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

        # Save checkpoint after each generation
        _save_checkpoint(checkpoint_dir, {
            "completed_generation": gen,
            "population": population,
            "fitness_history": fitness_history,
            "all_individuals_history": all_individuals_history,
            "global_best_fitness": global_best_fitness,
            "global_best_chromosome": global_best_chromosome,
            "params": params,
        })

    # Final results
    best_config = decode_chromosome(global_best_chromosome)

    print("\n" + "=" * 70)
    print("  GA Optimization Complete")
    print("=" * 70)
    print(f"  Best Chromosome: {global_best_chromosome}")
    print(f"  Best Config:")
    print(f"    n_layers:      {best_config['n_layers']}")
    print(f"    embedding_dim: {best_config['embedding_dim']}")
    print(f"    learning_rate: {best_config['learning_rate']}")
    print(f"    dropout:       {best_config['dropout']}")
    print(f"  Best Fitness (Val NDCG@10): {global_best_fitness:.4f}")
    print(f"  Fitness History: {[f'{f:.4f}' for f in fitness_history]}")
    print("=" * 70)

    return global_best_chromosome, best_config, fitness_history, all_individuals_history


# ============================================================
#  Random Search (for comparison baseline)
# ============================================================

def random_search(train_data, val_data, edge_list, n_users, n_items,
                  n_configs=20, fitness_epochs=5):
    """
    Random search baseline: sample n_configs random configurations,
    train each for fitness_epochs, pick the best.

    Args:
        train_data, val_data, edge_list, n_users, n_items: data
        n_configs: number of random configurations to try
        fitness_epochs: epochs per configuration

    Returns:
        best_config: best configuration found
        best_fitness: best NDCG@10
    """
    print("=" * 70)
    print(f"  Random Search — Evaluating {n_configs} random configurations")
    print("=" * 70)

    best_fitness = -1.0
    best_config = None

    for i in range(n_configs):
        chromo = random_chromosome()
        config = decode_chromosome(chromo)

        t0 = time.time()
        fit = fitness(
            chromo, train_data, val_data, edge_list,
            n_users, n_items, n_epochs=fitness_epochs
        )
        t1 = time.time()

        print(f"  [{i+1:2d}/{n_configs}] {chromosome_to_string(chromo)} "
              f"→ NDCG@10={fit:.4f} ({t1-t0:.0f}s)")

        if fit > best_fitness:
            best_fitness = fit
            best_config = config

    print(f"\n  Random Search Best: {best_config} → NDCG@10={best_fitness:.4f}")
    print("=" * 70)

    return best_config, best_fitness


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

    # === Quick GA test (2 generations, pop_size=4, 2 fitness epochs) ===
    print("\n*** Running QUICK GA test (2 gens, pop=4, 2 epochs) ***\n")

    test_params = {
        "population_size": 4,
        "n_generations": 2,
        "crossover_rate": 0.8,
        "mutation_rate": 0.15,
        "tournament_k": 2,
        "fitness_epochs": 2,
    }

    best_chromo, best_config, fit_history, all_history = run_ga(
        train_data=train_dict,
        val_data=val_dict,
        edge_list=edge_list,
        n_users=n_users,
        n_items=n_items,
        ga_params=test_params,
    )

    # Verify outputs
    print("\n--- Verification ---")
    print(f"Best chromosome type: {type(best_chromo)}, value: {best_chromo}")
    print(f"Best config: {best_config}")
    print(f"Fitness history length: {len(fit_history)}, values: {fit_history}")
    print(f"All individuals logged: {len(all_history)}")
    print(f"Sample individual: {all_history[0]}")

    # Test decode
    decoded = decode_chromosome(best_chromo)
    assert decoded == best_config, "Decode mismatch!"

    # Test chromosome operations
    print("\n--- Testing GA Operators ---")
    c1 = random_chromosome()
    c2 = random_chromosome()
    print(f"Parent 1: {c1} → {chromosome_to_string(c1)}")
    print(f"Parent 2: {c2} → {chromosome_to_string(c2)}")

    child1, child2 = single_point_crossover(c1, c2, crossover_rate=1.0)
    print(f"Child 1:  {child1} → {chromosome_to_string(child1)}")
    print(f"Child 2:  {child2} → {chromosome_to_string(child2)}")

    mutated = mutate(copy.deepcopy(c1), mutation_rate=1.0)
    print(f"Mutated:  {mutated} → {chromosome_to_string(mutated)}")

    print("\n✓ GA Optimizer module verified!")
