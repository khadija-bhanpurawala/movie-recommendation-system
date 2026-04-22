"""
Data Preprocessing for MovieLens-1M Dataset
=============================================
- Loads ratings.dat, movies.dat, users.dat
- Filters positive interactions (rating >= 4)
- Normalizes user/item IDs
- Builds bipartite graph adjacency list
- Splits data by timestamp into train/val/test (70/10/20)
- Saves processed data as .pkl
"""

import os
import pickle
import numpy as np
from collections import defaultdict


def load_ratings(data_dir):
    """
    Load ratings.dat file.
    Format: UserID::MovieID::Rating::Timestamp
    Returns list of (user_id, movie_id, rating, timestamp) tuples.
    """
    ratings = []
    filepath = os.path.join(data_dir, "ratings.dat")
    with open(filepath, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            user_id = int(parts[0])
            movie_id = int(parts[1])
            rating = float(parts[2])
            timestamp = int(parts[3])
            ratings.append((user_id, movie_id, rating, timestamp))
    print(f"[INFO] Loaded {len(ratings)} ratings from ratings.dat")
    return ratings


def load_movies(data_dir):
    """
    Load movies.dat file.
    Format: MovieID::Title::Genres
    Returns dict: {movie_id: {"title": str, "genres": str}}
    """
    movies = {}
    filepath = os.path.join(data_dir, "movies.dat")
    with open(filepath, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            movie_id = int(parts[0])
            title = parts[1]
            genres = parts[2]
            movies[movie_id] = {"title": title, "genres": genres}
    print(f"[INFO] Loaded {len(movies)} movies from movies.dat")
    return movies


def load_users(data_dir):
    """
    Load users.dat file.
    Format: UserID::Gender::Age::Occupation::Zip-code
    Returns dict: {user_id: {"gender": str, "age": int, "occupation": int, "zip": str}}
    """
    users = {}
    filepath = os.path.join(data_dir, "users.dat")
    with open(filepath, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            user_id = int(parts[0])
            gender = parts[1]
            age = int(parts[2])
            occupation = int(parts[3])
            zip_code = parts[4]
            users[user_id] = {
                "gender": gender,
                "age": age,
                "occupation": occupation,
                "zip": zip_code,
            }
    print(f"[INFO] Loaded {len(users)} users from users.dat")
    return users


def filter_positive_interactions(ratings, threshold=4):
    """
    Keep only ratings >= threshold as positive interactions.
    """
    positive = [(u, m, r, t) for u, m, r, t in ratings if r >= threshold]
    print(
        f"[INFO] Filtered to {len(positive)} positive interactions "
        f"(rating >= {threshold}) from {len(ratings)} total"
    )
    return positive


def build_id_mappings(positive_ratings):
    """
    Build mappings from original user/item IDs to normalized IDs.
    Users:  0  to  n_users - 1
    Items:  n_users  to  n_users + n_items - 1

    Returns:
        user2id: dict mapping original user_id -> normalized id
        item2id: dict mapping original movie_id -> normalized id
        id2user: dict mapping normalized id -> original user_id
        id2item: dict mapping normalized id -> original movie_id
        n_users: int
        n_items: int
    """
    unique_users = sorted(set(u for u, m, r, t in positive_ratings))
    unique_items = sorted(set(m for u, m, r, t in positive_ratings))

    n_users = len(unique_users)
    n_items = len(unique_items)

    # Users: 0 to n_users-1
    user2id = {uid: idx for idx, uid in enumerate(unique_users)}
    id2user = {idx: uid for uid, idx in user2id.items()}

    # Items: n_users to n_users+n_items-1
    item2id = {mid: idx + n_users for idx, mid in enumerate(unique_items)}
    id2item = {idx + n_users: mid for idx, mid in enumerate(unique_items)}

    print(f"[INFO] ID Mappings — Users: 0..{n_users - 1}, Items: {n_users}..{n_users + n_items - 1}")
    print(f"[INFO] n_users = {n_users}, n_items = {n_items}, total_nodes = {n_users + n_items}")

    return user2id, item2id, id2user, id2item, n_users, n_items


def split_by_timestamp(positive_ratings, user2id, item2id, train_ratio=0.7, val_ratio=0.1):
    """
    Sort each user's interactions by timestamp, then split:
      - First 70% → train
      - Next 10% → validation
      - Last 20% → test

    Returns:
        train_dict: {norm_user_id: [norm_item_ids]}
        val_dict:   {norm_user_id: [norm_item_ids]}
        test_dict:  {norm_user_id: [norm_item_ids]}
    """
    # Group interactions by original user ID
    user_interactions = defaultdict(list)
    for u, m, r, t in positive_ratings:
        user_interactions[u].append((m, t))

    train_dict = defaultdict(list)
    val_dict = defaultdict(list)
    test_dict = defaultdict(list)

    for user, interactions in user_interactions.items():
        # Sort by timestamp
        interactions.sort(key=lambda x: x[1])
        n = len(interactions)

        train_end = max(1, int(n * train_ratio))
        val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))

        norm_uid = user2id[user]

        train_items = [item2id[m] for m, t in interactions[:train_end]]
        val_items = [item2id[m] for m, t in interactions[train_end:val_end]]
        test_items = [item2id[m] for m, t in interactions[val_end:]]

        train_dict[norm_uid] = train_items
        if val_items:
            val_dict[norm_uid] = val_items
        if test_items:
            test_dict[norm_uid] = test_items

    total_train = sum(len(v) for v in train_dict.values())
    total_val = sum(len(v) for v in val_dict.values())
    total_test = sum(len(v) for v in test_dict.values())
    total = total_train + total_val + total_test

    print(f"[INFO] Split — Train: {total_train} ({total_train/total*100:.1f}%), "
          f"Val: {total_val} ({total_val/total*100:.1f}%), "
          f"Test: {total_test} ({total_test/total*100:.1f}%)")
    print(f"[INFO] Users with val data: {len(val_dict)}, with test data: {len(test_dict)}")

    return dict(train_dict), dict(val_dict), dict(test_dict)


def build_bipartite_graph(train_dict, n_users, n_items):
    """
    Build bipartite graph adjacency list from training interactions.
    Graph has edges: user <-> item (undirected)

    Returns:
        graph: {node_id: [neighbor_node_ids]}
        edge_list: list of (user_norm_id, item_norm_id) tuples
    """
    graph = defaultdict(list)
    edge_list = []

    for user, items in train_dict.items():
        for item in items:
            graph[user].append(item)
            graph[item].append(user)
            edge_list.append((user, item))

    n_edges = len(edge_list)
    print(f"[INFO] Bipartite graph — Nodes: {n_users + n_items}, "
          f"Edges: {n_edges} (undirected: {n_edges * 2})")

    return dict(graph), edge_list


def preprocess(data_dir, save_path=None):
    """
    Full preprocessing pipeline.
    Returns a dict with all processed data, and saves it as .pkl.
    """
    if save_path is None:
        save_path = os.path.join(data_dir, "processed_data.pkl")

    print("=" * 60)
    print("  MovieLens-1M Data Preprocessing")
    print("=" * 60)

    # Step 1: Load raw data
    print("\n[STEP 1] Loading raw data files...")
    ratings = load_ratings(data_dir)
    movies = load_movies(data_dir)
    users = load_users(data_dir)

    # Step 2: Filter positive interactions
    print("\n[STEP 2] Filtering positive interactions (rating >= 4)...")
    positive_ratings = filter_positive_interactions(ratings, threshold=4)

    # Step 3: Build ID mappings
    print("\n[STEP 3] Building normalized ID mappings...")
    user2id, item2id, id2user, id2item, n_users, n_items = build_id_mappings(positive_ratings)

    # Step 4: Split by timestamp
    print("\n[STEP 4] Splitting data by timestamp (70/10/20)...")
    train_dict, val_dict, test_dict = split_by_timestamp(
        positive_ratings, user2id, item2id,
        train_ratio=0.7, val_ratio=0.1
    )

    # Step 5: Build bipartite graph from training data
    print("\n[STEP 5] Building bipartite graph from training data...")
    graph, edge_list = build_bipartite_graph(train_dict, n_users, n_items)

    # Step 6: Build reverse mappings for original movie/user info lookup
    # item2id maps original_movie_id -> normalized_id
    # We also want normalized_item_id -> original_movie_id for recommendation display
    print("\n[STEP 6] Preparing metadata lookups...")

    # Create a mapping from normalized item id to movie info
    item_info = {}
    for orig_mid, norm_id in item2id.items():
        if orig_mid in movies:
            item_info[norm_id] = movies[orig_mid]

    # Create a mapping from normalized user id to user info
    user_info = {}
    for orig_uid, norm_id in user2id.items():
        if orig_uid in users:
            user_info[norm_id] = users[orig_uid]

    # Also build original_user_id -> normalized_user_id for API lookups
    orig_user2id = user2id  # already original -> normalized
    orig_item2id = item2id

    # Assemble processed data
    processed_data = {
        # Dimensions
        "n_users": n_users,
        "n_items": n_items,
        # ID mappings
        "user2id": user2id,       # original_user_id -> norm_id
        "item2id": item2id,       # original_movie_id -> norm_id
        "id2user": id2user,       # norm_id -> original_user_id
        "id2item": id2item,       # norm_id -> original_movie_id
        # Data splits (all in normalized IDs)
        "train_dict": train_dict,  # {norm_user: [norm_items]}
        "val_dict": val_dict,
        "test_dict": test_dict,
        # Graph
        "graph": graph,            # adjacency list
        "edge_list": edge_list,    # list of (norm_user, norm_item)
        # Metadata for display
        "movies": movies,          # {original_movie_id: {title, genres}}
        "users": users,            # {original_user_id: {gender, age, occupation, zip}}
        "item_info": item_info,    # {norm_item_id: {title, genres}}
        "user_info": user_info,    # {norm_user_id: {gender, age, occupation, zip}}
    }

    # Step 7: Save
    print(f"\n[STEP 7] Saving processed data to {save_path}...")
    with open(save_path, "wb") as f:
        pickle.dump(processed_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"[INFO] Saved! File size: {file_size_mb:.2f} MB")

    # Summary
    print("\n" + "=" * 60)
    print("  Preprocessing Complete — Summary")
    print("=" * 60)
    print(f"  Total ratings loaded:       {len(ratings)}")
    print(f"  Positive interactions:       {len(positive_ratings)}")
    print(f"  Unique users (with pos):     {n_users}")
    print(f"  Unique items (with pos):     {n_items}")
    print(f"  Training interactions:       {sum(len(v) for v in train_dict.values())}")
    print(f"  Validation interactions:     {sum(len(v) for v in val_dict.values())}")
    print(f"  Test interactions:           {sum(len(v) for v in test_dict.values())}")
    print(f"  Graph edges (directed):      {len(edge_list) * 2}")
    print(f"  Saved to:                    {save_path}")
    print("=" * 60)

    return processed_data


def load_processed_data(data_dir):
    """
    Load previously saved processed data from .pkl file.
    """
    save_path = os.path.join(data_dir, "processed_data.pkl")
    if not os.path.exists(save_path):
        raise FileNotFoundError(
            f"Processed data not found at {save_path}. "
            f"Run preprocess() first."
        )
    with open(save_path, "rb") as f:
        processed_data = pickle.load(f)
    print(f"[INFO] Loaded processed data from {save_path}")
    print(f"[INFO] n_users={processed_data['n_users']}, n_items={processed_data['n_items']}")
    return processed_data


if __name__ == "__main__":
    # Run preprocessing on the current directory (where the .dat files are)
    data_dir = os.path.dirname(os.path.abspath(__file__))
    processed = preprocess(data_dir)

    # Quick verification
    print("\n[VERIFY] Spot-checking processed data...")
    sample_user = list(processed["train_dict"].keys())[0]
    orig_uid = processed["id2user"][sample_user]
    train_items = processed["train_dict"][sample_user]
    print(f"  User norm_id={sample_user} (original={orig_uid})")
    print(f"  Training items: {len(train_items)}")
    if train_items:
        sample_item = train_items[0]
        orig_mid = processed["id2item"][sample_item]
        movie = processed["movies"].get(orig_mid, {})
        print(f"  First train item: norm_id={sample_item} (original={orig_mid})")
        print(f"  Movie: {movie.get('title', 'N/A')} — {movie.get('genres', 'N/A')}")
    print("\n✓ Data preprocessing complete and verified!")
