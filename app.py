"""
Flask REST API for GNN Recommendation System
==============================================
Endpoints:
- GET  /api/recommend?user_id=<id>&k=10  → top-K recommendations
- GET  /api/results                       → metrics comparison
- GET  /api/ga_history                    → GA fitness history
- GET  /api/user_info?user_id=<id>        → user profile + training history
- GET  /api/movie/<movie_id>              → movie info
- POST /api/compare_models                → comparison table data
"""

import os
import json
import pickle
import torch
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from lightgcn import LightGCN
from data_preprocessing import load_processed_data


# ============================================================
#  Configuration
# ============================================================

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(DATA_DIR, "saved_models")
RESULTS_PATH = os.path.join(DATA_DIR, "results.json")
GA_RESULTS_PATH = os.path.join(DATA_DIR, "ga_results.json")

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
#  App Setup
# ============================================================

app = Flask(__name__)
CORS(app)

# Global state — loaded on startup
model = None
data = None
results_data = None
ga_results_data = None


def load_everything():
    """Load processed data and trained model on startup."""
    global model, data, results_data, ga_results_data

    # Load processed data
    print("[API] Loading processed data...")
    data = load_processed_data(DATA_DIR)

    # Load GA-optimized model
    model_path = os.path.join(MODELS_DIR, "GA_LightGCN.pt")
    if os.path.exists(model_path):
        print("[API] Loading GA-optimized LightGCN model...")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

        model = LightGCN(
            n_users=checkpoint["n_users"],
            n_items=checkpoint["n_items"],
            edge_list=data["edge_list"],
            embedding_dim=checkpoint["embedding_dim"],
            n_layers=checkpoint.get("n_layers", 2),
            dropout=checkpoint.get("dropout", 0.0),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        print(f"[API] Model loaded — dim={checkpoint['embedding_dim']}, "
              f"layers={checkpoint.get('n_layers', 2)}")
    else:
        print(f"[API] WARNING: Model not found at {model_path}")
        print("[API] API will run but /api/recommend will return errors.")

    # Load results
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r") as f:
            results_data = json.load(f)
        print("[API] Results loaded.")
    else:
        print("[API] WARNING: results.json not found.")
        results_data = {}

    # Load GA results
    if os.path.exists(GA_RESULTS_PATH):
        with open(GA_RESULTS_PATH, "r") as f:
            ga_results_data = json.load(f)
        print("[API] GA results loaded.")
    else:
        print("[API] WARNING: ga_results.json not found.")
        ga_results_data = {}

    print("[API] Startup complete!")


# ============================================================
#  API Endpoints
# ============================================================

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
        return jsonify({"error": "Model not loaded. Run main.py first."}), 503

    # Check if user exists
    user2id = data["user2id"]
    if user_id not in user2id:
        return jsonify({"error": f"User {user_id} not found. Valid range: 1-6040"}), 404

    norm_uid = user2id[user_id]
    n_users = data["n_users"]
    n_items = data["n_items"]
    train_dict = data["train_dict"]

    # Get scores for all items
    with torch.no_grad():
        user_tensor = torch.LongTensor([norm_uid])
        scores = model.get_all_ratings(user_tensor).squeeze(0).numpy()

    # Mask training items
    if norm_uid in train_dict:
        train_items = train_dict[norm_uid]
        for item in train_items:
            idx = item - n_users
            if 0 <= idx < n_items:
                scores[idx] = -np.inf

    # Get top-K
    top_k_indices = np.argsort(-scores)[:k]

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


@app.route("/api/results", methods=["GET"])
def get_results():
    """
    GET /api/results
    Returns metrics comparison from results.json.
    """
    if not results_data:
        return jsonify({"error": "Results not available. Run main.py first."}), 503
    return jsonify(results_data)


@app.route("/api/ga_history", methods=["GET"])
def get_ga_history():
    """
    GET /api/ga_history
    Returns GA fitness history and best config.
    """
    if not ga_results_data:
        return jsonify({"error": "GA results not available. Run main.py first."}), 503

    response = {
        "best_config": ga_results_data.get("best_config", {}),
        "fitness_history": ga_results_data.get("fitness_history", []),
        "all_individuals": ga_results_data.get("all_individuals_history", []),
    }
    return jsonify(response)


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


@app.route("/api/compare_models", methods=["POST"])
def compare_models():
    """
    POST /api/compare_models
    Returns comparison table data for all 4 models.
    """
    if not results_data:
        return jsonify({"error": "Results not available."}), 503

    model_results = results_data.get("results", {})

    # Build comparison data
    comparison = []
    best_ndcg = max(m["ndcg"] for m in model_results.values()) if model_results else 0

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
#  Health Check
# ============================================================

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


# ============================================================
#  Run
# ============================================================

if __name__ == "__main__":
    load_everything()
    print("\n[API] Starting Flask server on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
