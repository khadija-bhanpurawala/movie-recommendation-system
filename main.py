"""
Inference-Only Flask API for LightGCN Recommendation System
=============================================================
Loads the pre-trained BEST_LightGCN.pt model and processed data,
then serves recommendation endpoints for the React frontend.

NO training, NO GA optimization — inference only.

Endpoints:
  GET  /api/health                         → backend health check
  GET  /api/test                           → simple test route
  GET  /api/recommend?user_id=<id>&k=10    → top-K recommendations
  GET  /api/user_info?user_id=<id>         → user profile + history
  GET  /api/movie/<movie_id>               → movie info
  GET  /api/results                        → metrics comparison (if available)
  GET  /api/ga_history                     → GA fitness history (if available)
  POST /api/compare_models                 → model comparison table (if available)
"""

import os
import json
import pickle
import torch
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from lightgcn import LightGCN

# ============================================================
#  Configuration
# ============================================================

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(DATA_DIR, "saved_models")
MODEL_FILE = os.path.join(MODELS_DIR, "BEST_LightGCN.pt")
RESULTS_PATH = os.path.join(DATA_DIR, "results.json")
GA_RESULTS_PATH = os.path.join(DATA_DIR, "ga_results.json")
PKL_PATH = os.path.join(DATA_DIR, "processed_data.pkl")

# Model hyperparameters (must match the saved checkpoint)
MODEL_PARAMS = {
    "n_layers": 3,
    "embedding_dim": 64,
    "dropout": 0.0,
}

# Age code mapping from MovieLens README
AGE_MAP = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+",
}

# Occupation code mapping from MovieLens README
OCCUPATION_MAP = {
    0: "other",
    1: "academic/educator",
    2: "artist",
    3: "clerical/admin",
    4: "college/grad student",
    5: "customer service",
    6: "doctor/health care",
    7: "executive/managerial",
    8: "farmer",
    9: "homemaker",
    10: "K-12 student",
    11: "lawyer",
    12: "programmer",
    13: "retired",
    14: "sales/marketing",
    15: "scientist",
    16: "self-employed",
    17: "technician/engineer",
    18: "tradesman/craftsman",
    19: "unemployed",
    20: "writer",
}


# ============================================================
#  Flask App Setup
# ============================================================

app = Flask(__name__)
CORS(app)

# Global state — populated on startup
model = None
data = None
results_data = None
ga_results_data = None


# ============================================================
#  Startup: Load Data & Model
# ============================================================

def load_everything():
    """Load processed data and the trained LightGCN model at startup."""
    global model, data, results_data, ga_results_data

    # ----------------------------------------------------------
    # 1. Load processed data from pickle
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("  Loading Processed Data")
    print("=" * 60)

    if not os.path.exists(PKL_PATH):
        raise FileNotFoundError(
            f"processed_data.pkl not found at {PKL_PATH}. "
            "Run data_preprocessing.py first."
        )

    with open(PKL_PATH, "rb") as f:
        data = pickle.load(f)

    n_users = data["n_users"]
    n_items = data["n_items"]
    edge_list = data["edge_list"]

    print(f"  ✓ Data loaded — n_users={n_users}, n_items={n_items}, "
          f"edges={len(edge_list)}")

    # ----------------------------------------------------------
    # 2. Load trained LightGCN model
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("  Loading Trained LightGCN Model")
    print("=" * 60)

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"Model checkpoint not found at {MODEL_FILE}. "
            "Ensure BEST_LightGCN.pt exists in saved_models/."
        )

    print(f"  Loading from: {MODEL_FILE}")
    checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)

    # Detect checkpoint format:
    #   - Raw state_dict (OrderedDict with tensor values) → keys like 'user_embedding.weight'
    #   - Wrapped dict → has a 'state_dict' key
    from collections import OrderedDict

    if isinstance(checkpoint, OrderedDict) and "user_embedding.weight" in checkpoint:
        # Raw state_dict — use dimensions from config as requested
        state_dict = checkpoint
        user_emb_shape = state_dict["user_embedding.weight"].shape
        item_emb_shape = state_dict["item_embedding.weight"].shape
        ckpt_n_users = user_emb_shape[0]
        ckpt_n_items = item_emb_shape[0]
        ckpt_dim = MODEL_PARAMS["embedding_dim"]
        ckpt_layers = MODEL_PARAMS["n_layers"]
        ckpt_dropout = MODEL_PARAMS["dropout"]
        print(f"  Checkpoint format: raw state_dict")
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        # Wrapped format
        state_dict = checkpoint["state_dict"]
        ckpt_n_users = checkpoint.get("n_users", n_users)
        ckpt_n_items = checkpoint.get("n_items", n_items)
        ckpt_dim = MODEL_PARAMS["embedding_dim"]
        ckpt_layers = MODEL_PARAMS["n_layers"]
        ckpt_dropout = MODEL_PARAMS["dropout"]
        print(f"  Checkpoint format: wrapped dict")
    else:
        raise ValueError("Unrecognized checkpoint format")

    print(f"  Config: dim={ckpt_dim}, layers={ckpt_layers}, dropout={ckpt_dropout}")
    print(f"  Users={ckpt_n_users}, Items={ckpt_n_items}")

    # Adjust state_dict embedding dimensions if needed to match requested params
    for key in list(state_dict.keys()):
        if "embedding.weight" in key and state_dict[key].shape[1] != ckpt_dim:
            orig_dim = state_dict[key].shape[1]
            if orig_dim > ckpt_dim:
                state_dict[key] = state_dict[key][:, :ckpt_dim]
            else:
                # Pad with zeros if too small
                pad_size = ckpt_dim - orig_dim
                padding = torch.zeros((state_dict[key].shape[0], pad_size), dtype=state_dict[key].dtype, device=state_dict[key].device)
                state_dict[key] = torch.cat([state_dict[key], padding], dim=1)
            print(f"  Adjusted {key} from {orig_dim} to {ckpt_dim}")

    # Initialize the model architecture
    model = LightGCN(
        n_users=ckpt_n_users,
        n_items=ckpt_n_items,
        edge_list=edge_list,
        embedding_dim=ckpt_dim,
        n_layers=ckpt_layers,
        dropout=ckpt_dropout,
    )

    # Load the trained weights
    model.load_state_dict(state_dict)

    # Set to evaluation mode (no dropout, no gradient tracking)
    model.eval()

    print(f"  ✓ Model loaded and set to eval mode")
    print(f"  ✓ Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ----------------------------------------------------------
    # 3. Load optional results files (for dashboard endpoints)
    # ----------------------------------------------------------
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r") as f:
            results_data = json.load(f)
        print(f"\n  ✓ results.json loaded")
    else:
        print(f"\n  ⚠ results.json not found (comparison endpoints will return empty)")
        results_data = {}

    if os.path.exists(GA_RESULTS_PATH):
        with open(GA_RESULTS_PATH, "r") as f:
            ga_results_data = json.load(f)
        print(f"  ✓ ga_results.json loaded")
    else:
        print(f"  ⚠ ga_results.json not found (GA history endpoint will return empty)")
        ga_results_data = {}

    print("\n" + "=" * 60)
    print("  ✓ Startup Complete — Ready to serve requests!")
    print("=" * 60)


# ============================================================
#  API Endpoints
# ============================================================

@app.route("/api/test", methods=["GET"])
def test_route():
    """Simple test route to verify backend is working."""
    return jsonify({
        "status": "ok",
        "message": "LightGCN Recommendation API is running!",
        "model_loaded": model is not None,
        "data_loaded": data is not None,
        "n_users": data["n_users"] if data else 0,
        "n_items": data["n_items"] if data else 0,
        "model_params": MODEL_PARAMS,
    })


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "data_loaded": data is not None,
        "results_available": bool(results_data),
        "ga_results_available": bool(ga_results_data),
    })


@app.route("/api/recommend", methods=["GET"])
def recommend():
    """
    GET /api/recommend?user_id=<id>&k=10
    Returns top-K recommended movies for a user.
    """
    user_id = request.args.get("user_id", type=int)
    k = request.args.get("k", default=10, type=int)

    if user_id is None:
        return jsonify({"error": "user_id parameter required"}), 400

    if model is None:
        return jsonify({"error": "Model not loaded."}), 503

    # Check if user exists
    user2id = data["user2id"]
    if user_id not in user2id:
        return jsonify({
            "error": f"User {user_id} not found. Valid range: 1-{max(user2id.keys())}"
        }), 404

    norm_uid = user2id[user_id]
    n_users = data["n_users"]
    n_items = data["n_items"]
    train_dict = data["train_dict"]

    # Get scores for all items (no gradient computation needed)
    with torch.no_grad():
        user_tensor = torch.LongTensor([norm_uid])
        scores = model.get_all_ratings(user_tensor).squeeze(0).numpy()

    # Mask out items the user already interacted with (training set)
    if norm_uid in train_dict:
        train_items = train_dict[norm_uid]
        for item in train_items:
            idx = item - n_users
            if 0 <= idx < n_items:
                scores[idx] = -np.inf

    # Get top-K item indices
    top_k_indices = np.argsort(-scores)[:k]

    # Build response with movie metadata
    recommendations = []
    for rank, item_idx in enumerate(top_k_indices):
        norm_item_id = item_idx + n_users
        orig_movie_id = data["id2item"].get(norm_item_id, None)
        movie_info = data["movies"].get(orig_movie_id, {}) if orig_movie_id else {}

        recommendations.append({
            "rank": rank + 1,
            "movie_id": orig_movie_id,
            "title": movie_info.get("title", "Unknown"),
            "genres": movie_info.get("genres", "Unknown"),
            "score": round(float(scores[item_idx]), 4),
        })

    return jsonify({
        "user_id": user_id,
        "k": k,
        "recommendations": recommendations,
    })


@app.route("/api/user_info", methods=["GET"])
def get_user_info():
    """
    GET /api/user_info?user_id=<id>
    Returns user profile and their training history (movies rated >= 4).
    """
    user_id = request.args.get("user_id", type=int)

    if user_id is None:
        return jsonify({"error": "user_id parameter required"}), 400

    # User profile
    users = data["users"]
    if user_id not in users:
        return jsonify({"error": f"User {user_id} not found."}), 404

    user = users[user_id]
    user_profile = {
        "user_id": user_id,
        "gender": "Male" if user["gender"] == "M" else "Female",
        "age": AGE_MAP.get(user["age"], str(user["age"])),
        "occupation": OCCUPATION_MAP.get(user["occupation"], "Unknown"),
        "zip": user["zip"],
    }

    # Training history (movies they rated >= 4)
    user2id = data["user2id"]
    norm_uid = user2id.get(user_id)
    history = []

    if norm_uid is not None and norm_uid in data["train_dict"]:
        train_items = data["train_dict"][norm_uid]
        for norm_item_id in train_items:
            orig_mid = data["id2item"].get(norm_item_id, None)
            movie = data["movies"].get(orig_mid, {}) if orig_mid else {}
            history.append({
                "movie_id": orig_mid,
                "title": movie.get("title", "Unknown"),
                "genres": movie.get("genres", "Unknown"),
            })

    return jsonify({
        "profile": user_profile,
        "history": history,
        "history_count": len(history),
    })


@app.route("/api/movie/<int:movie_id>", methods=["GET"])
def get_movie(movie_id):
    """
    GET /api/movie/<movie_id>
    Returns movie title and genres.
    """
    movies = data["movies"]
    if movie_id not in movies:
        return jsonify({"error": f"Movie {movie_id} not found."}), 404

    movie = movies[movie_id]
    return jsonify({
        "movie_id": movie_id,
        "title": movie["title"],
        "genres": movie["genres"],
    })


@app.route("/api/results", methods=["GET"])
def get_results():
    """
    GET /api/results
    Returns metrics comparison from results.json (if available).
    """
    if not results_data:
        return jsonify({"error": "Results not available. No results.json found."}), 503
    return jsonify(results_data)


@app.route("/api/ga_history", methods=["GET"])
def get_ga_history():
    """
    GET /api/ga_history
    Returns GA fitness history and best config (if available).
    """
    if not ga_results_data:
        return jsonify({"error": "GA results not available."}), 503

    response = {
        "best_config": ga_results_data.get("best_config", {}),
        "fitness_history": ga_results_data.get("fitness_history", []),
        "all_individuals": ga_results_data.get("all_individuals_history", []),
    }
    return jsonify(response)


@app.route("/api/compare_models", methods=["POST"])
def compare_models():
    """
    POST /api/compare_models
    Returns comparison table data for all models.
    """
    if not results_data:
        return jsonify({"error": "Results not available."}), 503

    model_results = results_data.get("results", {})

    comparison = []
    best_ndcg = max(
        (m["ndcg"] for m in model_results.values()), default=0
    )

    for name, metrics in model_results.items():
        row = {
            "model": name,
            "ndcg": round(metrics["ndcg"], 4),
            "recall": round(metrics["recall"], 4),
            "hr": round(metrics["hr"], 4),
            "is_best": metrics["ndcg"] == best_ndcg,
        }

        # Compute improvement over LightGCN_Default if available
        if "LightGCN_Default" in model_results and name != "LightGCN_Default":
            default = model_results["LightGCN_Default"]
            if default["ndcg"] > 0:
                row["ndcg_improvement"] = round(
                    (metrics["ndcg"] - default["ndcg"]) / default["ndcg"] * 100, 2
                )
                row["recall_improvement"] = round(
                    (metrics["recall"] - default["recall"]) / default["recall"] * 100, 2
                )
                row["hr_improvement"] = round(
                    (metrics["hr"] - default["hr"]) / default["hr"] * 100, 2
                )

        comparison.append(row)

    return jsonify({
        "comparison": comparison,
        "ga_best_config": results_data.get("ga_best_config", {}),
    })


# ============================================================
#  Main Entry Point
# ============================================================

if __name__ == "__main__":
    load_everything()
    print(f"\n🚀 Starting Flask server on http://127.0.0.1:5000")
    print(f"   Test endpoint:  http://127.0.0.1:5000/api/test")
    print(f"   Health check:   http://127.0.0.1:5000/api/health")
    print(f"   Recommend:      http://127.0.0.1:5000/api/recommend?user_id=1&k=10")
    app.run(host="127.0.0.1", port=5000, debug=False)
