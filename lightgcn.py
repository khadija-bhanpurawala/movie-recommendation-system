"""
LightGCN Model Implementation
===============================
A configurable LightGCN (Light Graph Convolution Network) in PyTorch.
- No feature transformation, no nonlinearity per layer (what makes it "light")
- Final embedding = mean of all layer embeddings (layer 0 = initial embeddings)
- Prediction via dot product
- BPR (Bayesian Personalized Ranking) loss
- Sparse normalized adjacency matrix: D^(-1/2) * A * D^(-1/2)
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.sparse import coo_matrix


class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, edge_list, embedding_dim=64,
                 n_layers=2, dropout=0.0, device=None):
        """
        Args:
            n_users: number of users
            n_items: number of items
            edge_list: list of (norm_user_id, norm_item_id) tuples
                       user IDs in [0, n_users-1], item IDs in [n_users, n_users+n_items-1]
            embedding_dim: dimension of user/item embeddings
            n_layers: number of GCN propagation layers
            dropout: dropout rate applied to adjacency during training
            device: torch device (cpu or cuda)
        """
        super(LightGCN, self).__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.n_nodes = n_users + n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.device = device if device is not None else torch.device("cpu")

        # Learnable embedding tables
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        # Initialize embeddings with Xavier uniform
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        # Build and store the sparse normalized adjacency matrix
        self.adj_matrix = self._build_sparse_adj(edge_list).to(self.device)

        self.to(self.device)

    def _build_sparse_adj(self, edge_list):
        """
        Build the normalized adjacency matrix: D^(-1/2) * A * D^(-1/2)

        A is the bipartite adjacency matrix of shape (n_nodes x n_nodes):
            A = | 0     R   |
                | R^T   0   |
        where R is the user-item interaction matrix.

        We construct A as a sparse COO tensor, compute degree matrix D,
        then normalize: D^(-1/2) * A * D^(-1/2).
        """
        n = self.n_nodes

        # Build symmetric edge list (user->item and item->user)
        rows = []
        cols = []
        for u, i in edge_list:
            rows.append(u)
            cols.append(i)
            rows.append(i)
            cols.append(u)

        rows = np.array(rows, dtype=np.int64)
        cols = np.array(cols, dtype=np.int64)
        values = np.ones(len(rows), dtype=np.float32)

        # Build scipy sparse matrix to compute degree normalization
        adj_scipy = coo_matrix((values, (rows, cols)), shape=(n, n))

        # Compute D^(-1/2)
        degrees = np.array(adj_scipy.sum(axis=1)).flatten()  # shape (n,)
        d_inv_sqrt = np.power(degrees, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0

        # Normalize: D^(-1/2) * A * D^(-1/2)
        # For each edge (i, j): norm_value = d_inv_sqrt[i] * A[i,j] * d_inv_sqrt[j]
        norm_values = d_inv_sqrt[rows] * values * d_inv_sqrt[cols]

        # Convert to PyTorch sparse tensor
        indices = torch.LongTensor(np.stack([rows, cols]))
        values_tensor = torch.FloatTensor(norm_values)
        adj_sparse = torch.sparse_coo_tensor(indices, values_tensor, (n, n))

        # Coalesce for efficient operations
        adj_sparse = adj_sparse.coalesce()

        print(f"[LightGCN] Built sparse adj matrix: {n}x{n}, "
              f"nnz={adj_sparse._nnz()}, "
              f"layers={self.n_layers}, dim={self.embedding_dim}")

        return adj_sparse

    def _sparse_dropout(self, adj, dropout_rate):
        """
        Apply dropout to sparse adjacency matrix during training.
        Randomly zeros out entries and rescales remaining ones.
        """
        if dropout_rate <= 0.0:
            return adj

        indices = adj.indices()
        values = adj.values()

        # Create dropout mask
        mask = torch.bernoulli(torch.ones_like(values) * (1 - dropout_rate)).bool()

        # Apply mask and rescale
        new_indices = indices[:, mask]
        new_values = values[mask] / (1 - dropout_rate)

        new_adj = torch.sparse_coo_tensor(
            new_indices, new_values, adj.size()
        ).coalesce()

        return new_adj

    def compute_all_embeddings(self):
        """
        Perform LightGCN forward propagation to get final embeddings.

        Steps:
        1. Concatenate user and item initial embeddings → E^(0)
        2. For each layer l: E^(l) = Adj_norm * E^(l-1)  (no weights, no activation)
        3. Final embedding = mean(E^(0), E^(1), ..., E^(L))
        4. Split back into user and item embeddings

        Returns:
            user_final: (n_users, embedding_dim)
            item_final: (n_items, embedding_dim)
        """
        # Concatenate initial embeddings: [user_emb ; item_emb]
        # Users: indices 0..n_users-1, Items: indices n_users..n_nodes-1
        all_emb = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ], dim=0)  # (n_nodes, embedding_dim)

        # Collect embeddings from all layers (including layer 0)
        emb_list = [all_emb]

        # Apply sparse dropout during training
        adj = self.adj_matrix
        if self.training and self.dropout > 0:
            adj = self._sparse_dropout(adj, self.dropout)

        # Layer propagation
        for layer in range(self.n_layers):
            all_emb = torch.sparse.mm(adj, all_emb)
            emb_list.append(all_emb)

        # Layer combination: mean of all layer embeddings
        stacked = torch.stack(emb_list, dim=0)  # (n_layers+1, n_nodes, emb_dim)
        final_emb = stacked.mean(dim=0)  # (n_nodes, embedding_dim)

        # Split into user and item embeddings
        user_final = final_emb[:self.n_users]
        item_final = final_emb[self.n_users:]

        return user_final, item_final

    def get_user_embedding(self, user_ids):
        """
        Get final embeddings for specific users after GCN propagation.

        Args:
            user_ids: tensor of user indices (0-indexed, in [0, n_users-1])

        Returns:
            embeddings: (len(user_ids), embedding_dim)
        """
        user_final, _ = self.compute_all_embeddings()
        return user_final[user_ids]

    def get_item_embedding(self, item_ids):
        """
        Get final embeddings for specific items after GCN propagation.

        Args:
            item_ids: tensor of item indices (normalized, in [n_users, n_users+n_items-1])
                      Will be shifted to 0-indexed for lookup.

        Returns:
            embeddings: (len(item_ids), embedding_dim)
        """
        _, item_final = self.compute_all_embeddings()
        # item_ids are in [n_users, n_users+n_items-1], shift to 0-indexed
        item_indices = item_ids - self.n_users
        return item_final[item_indices]

    def predict(self, user_ids, item_ids):
        """
        Compute prediction scores for given user-item pairs.
        Score = dot product of user and item final embeddings.

        Args:
            user_ids: tensor of user indices (0-indexed)
            item_ids: tensor of item indices (normalized, includes n_users offset)

        Returns:
            scores: (batch_size,) tensor of prediction scores
        """
        user_final, item_final = self.compute_all_embeddings()
        user_emb = user_final[user_ids]  # (batch, dim)
        item_emb = item_final[item_ids - self.n_users]  # (batch, dim)
        scores = (user_emb * item_emb).sum(dim=1)
        return scores

    def bpr_loss(self, users, pos_items, neg_items):
        """
        Bayesian Personalized Ranking loss.

        BPR encourages: score(user, pos_item) > score(user, neg_item)
        Loss = -mean(log(sigmoid(score_pos - score_neg))) + reg_loss

        Args:
            users: tensor of user indices (0-indexed)
            pos_items: tensor of positive item indices (with n_users offset)
            neg_items: tensor of negative item indices (with n_users offset)

        Returns:
            total_loss: scalar BPR loss + L2 regularization
        """
        user_final, item_final = self.compute_all_embeddings()

        # Get embeddings
        user_emb = user_final[users]
        pos_emb = item_final[pos_items - self.n_users]
        neg_emb = item_final[neg_items - self.n_users]

        # BPR scores
        pos_scores = (user_emb * pos_emb).sum(dim=1)
        neg_scores = (user_emb * neg_emb).sum(dim=1)

        # BPR loss: -log(sigmoid(pos - neg))
        bpr = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()

        # L2 regularization on the initial (not propagated) embeddings
        reg_loss = (1 / 2) * (
            self.user_embedding.weight[users].norm(2).pow(2) +
            self.item_embedding.weight[pos_items - self.n_users].norm(2).pow(2) +
            self.item_embedding.weight[neg_items - self.n_users].norm(2).pow(2)
        ) / len(users)

        reg_weight = 1e-4
        total_loss = bpr + reg_weight * reg_loss

        return total_loss

    def get_all_ratings(self, user_ids):
        """
        Get prediction scores for given users against ALL items.
        Used during evaluation for top-K recommendation.

        Args:
            user_ids: tensor of user indices (0-indexed)

        Returns:
            scores: (len(user_ids), n_items) tensor
        """
        user_final, item_final = self.compute_all_embeddings()
        user_emb = user_final[user_ids]  # (batch, dim)
        # item_final is already (n_items, dim)
        scores = torch.matmul(user_emb, item_final.t())  # (batch, n_items)
        return scores

    def forward(self, users, pos_items, neg_items):
        """
        Forward pass computes BPR loss for training.
        """
        return self.bpr_loss(users, pos_items, neg_items)


class MatrixFactorization(nn.Module):
    """
    Basic Matrix Factorization baseline with BPR loss.
    No graph structure — just user and item embeddings with dot product.
    """
    def __init__(self, n_users, n_items, embedding_dim=64, device=None):
        super(MatrixFactorization, self).__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.device = device if device is not None else torch.device("cpu")

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        self.to(self.device)

    def predict(self, user_ids, item_ids):
        """
        Args:
            user_ids: 0-indexed user IDs
            item_ids: normalized item IDs (includes n_users offset)
        """
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids - self.n_users)
        return (user_emb * item_emb).sum(dim=1)

    def bpr_loss(self, users, pos_items, neg_items):
        user_emb = self.user_embedding(users)
        pos_emb = self.item_embedding(pos_items - self.n_users)
        neg_emb = self.item_embedding(neg_items - self.n_users)

        pos_scores = (user_emb * pos_emb).sum(dim=1)
        neg_scores = (user_emb * neg_emb).sum(dim=1)

        bpr = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()

        reg_loss = (1 / 2) * (
            user_emb.norm(2).pow(2) +
            pos_emb.norm(2).pow(2) +
            neg_emb.norm(2).pow(2)
        ) / len(users)

        return bpr + 1e-4 * reg_loss

    def get_all_ratings(self, user_ids):
        user_emb = self.user_embedding(user_ids)
        scores = torch.matmul(user_emb, self.item_embedding.weight.t())
        return scores

    def forward(self, users, pos_items, neg_items):
        return self.bpr_loss(users, pos_items, neg_items)


if __name__ == "__main__":
    import os
    import pickle

    # Load processed data to test the model
    data_dir = os.path.dirname(os.path.abspath(__file__))
    pkl_path = os.path.join(data_dir, "processed_data.pkl")

    print("Loading processed data...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    n_users = data["n_users"]
    n_items = data["n_items"]
    edge_list = data["edge_list"]
    train_dict = data["train_dict"]

    print(f"\nn_users={n_users}, n_items={n_items}, edges={len(edge_list)}")

    # Test LightGCN
    print("\n--- Testing LightGCN ---")
    model = LightGCN(
        n_users=n_users,
        n_items=n_items,
        edge_list=edge_list,
        embedding_dim=64,
        n_layers=2,
        dropout=0.1
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass with a small batch
    sample_users = list(train_dict.keys())[:4]
    sample_user_tensors = torch.LongTensor(sample_users)

    # Get user embeddings
    model.eval()
    with torch.no_grad():
        user_embs = model.get_user_embedding(sample_user_tensors)
        print(f"User embeddings shape: {user_embs.shape}")

        # Get item embeddings for first user's items
        first_user_items = train_dict[sample_users[0]][:3]
        item_tensors = torch.LongTensor(first_user_items)
        item_embs = model.get_item_embedding(item_tensors)
        print(f"Item embeddings shape: {item_embs.shape}")

        # Test predict
        u_repeat = torch.LongTensor([sample_users[0]] * 3)
        scores = model.predict(u_repeat, item_tensors)
        print(f"Prediction scores: {scores}")

        # Test get_all_ratings
        all_scores = model.get_all_ratings(sample_user_tensors)
        print(f"All ratings shape: {all_scores.shape}")

    # Test BPR loss (training mode)
    model.train()
    users_batch = torch.LongTensor([sample_users[0]] * 3)
    pos_batch = torch.LongTensor(train_dict[sample_users[0]][:3])
    # Random negative items
    neg_batch = torch.LongTensor(
        np.random.randint(n_users, n_users + n_items, size=3)
    )
    loss = model.bpr_loss(users_batch, pos_batch, neg_batch)
    print(f"BPR loss: {loss.item():.4f}")

    # Test MatrixFactorization baseline
    print("\n--- Testing MatrixFactorization ---")
    mf = MatrixFactorization(n_users, n_items, embedding_dim=64)
    print(f"MF parameters: {sum(p.numel() for p in mf.parameters()):,}")

    mf.eval()
    with torch.no_grad():
        mf_scores = mf.get_all_ratings(sample_user_tensors)
        print(f"MF all ratings shape: {mf_scores.shape}")

    mf.train()
    mf_loss = mf.bpr_loss(users_batch, pos_batch, neg_batch)
    print(f"MF BPR loss: {mf_loss.item():.4f}")

    print("\n✓ LightGCN and MatrixFactorization models verified!")
