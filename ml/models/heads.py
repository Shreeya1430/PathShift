"""Classification & Multiple Instance Learning heads for frozen foundation-model features.

Implements:
1. Linear Probe (PyTorch & scikit-learn L2 logistic regression helpers).
2. Residual Bottleneck Adapter (lightweight tuning on top of frozen foundation-model embeddings).
3. Gated Attention-MIL (Ilse et al., ICML 2018) producing slide-level probabilities AND
   exact interpretable per-patch attention weights a_k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ResidualAdapterClassifier(nn.Module):
    """Lightweight Residual Bottleneck Adapter on frozen patch embeddings.

    Architecture:
        h' = h + scale * W_up(Dropout(GELU(W_down(LayerNorm(h)))))
        logit = W_cls(LayerNorm(h'))
    """

    def __init__(
        self,
        in_dim: int,
        bottleneck_dim: int = 128,
        dropout: float = 0.25,
        init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, in_dim)
        self.res_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        self.norm2 = nn.LayerNorm(in_dim)
        self.head = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def adapt(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        delta = self.up(self.drop(self.act(self.down(h))))
        return self.norm2(x + self.res_scale * delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.adapt(x)).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GatedAttentionMIL(nn.Module):
    """Gated Attention-based Multiple Instance Learning (Ilse et al., ICML 2018).

    Given a slide bag H in R^{K x D}:
        a_k = softmax_k( w^T ( tanh(V h_k) * sigmoid(U h_k) ) )
        z   = sum_k a_k * phi(h_k)
        logit = classifier(z)
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        attn_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn_v = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 1)
        self.instance_head = nn.Linear(hidden_dim, 1)

    def forward(self, bag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on a single bag tensor of shape [K, D].

        Returns:
            slide_logit: scalar tensor
            attn_weights: [K] simplex weights summing to 1
            instance_logits: [K] per-patch auxiliary logits
        """
        h = self.proj(bag)
        gated = self.attn_v(h) * self.attn_u(h)
        attn_scores = self.attn_w(gated).squeeze(-1)  # [K]
        attn_weights = F.softmax(attn_scores, dim=0)
        z = torch.sum(attn_weights.unsqueeze(-1) * h, dim=0)  # [H]
        slide_logit = self.classifier(z).squeeze(-1)
        instance_logits = self.instance_head(h).squeeze(-1)
        return slide_logit, attn_weights, instance_logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


@dataclass
class LinearProbeBundle:
    scaler: StandardScaler
    clf: LogisticRegression

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return self.clf.predict_proba(Xs)[:, 1]

    def to_dict(self) -> Dict[str, object]:
        return {
            "type": "linear_probe",
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "coef": self.clf.coef_.tolist(),
            "intercept": self.clf.intercept_.tolist(),
        }


def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    C: float = 0.5,
    max_iter: int = 1000,
) -> LinearProbeBundle:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train)
    clf = LogisticRegression(
        C=C,
        max_iter=max_iter,
        class_weight="balanced",
        random_state=seed,
        solver="lbfgs",
    )
    clf.fit(Xs, y_train)
    return LinearProbeBundle(scaler=scaler, clf=clf)


def train_adapter_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    bottleneck_dim: int = 128,
    epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    dropout: float = 0.25,
) -> Tuple[ResidualAdapterClassifier, Dict[str, float]]:
    set_seed(seed)
    device = torch.device("cpu")
    in_dim = int(X_train.shape[1])

    # Standardize features inside training split only (zero leakage)
    mu = X_train.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(X_train.std(axis=0, keepdims=True), 1e-5).astype(np.float32)
    Xn = ((X_train - mu) / sd).astype(np.float32)

    X_t = torch.from_numpy(Xn)
    y_t = torch.from_numpy(y_train.astype(np.float32))

    # Class balancing positive weight
    n_pos = max(float(y_train.sum()), 1.0)
    n_neg = max(float(len(y_train) - n_pos), 1.0)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    model = ResidualAdapterClassifier(in_dim=in_dim, bottleneck_dim=bottleneck_dim, dropout=dropout).to(device)
    # Attach normalization stats as buffers so checkpoints are self-contained
    model.register_buffer("feat_mean", torch.from_numpy(mu.squeeze(0)))
    model.register_buffer("feat_std", torch.from_numpy(sd.squeeze(0)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n = len(X_train)
    gen = torch.Generator().manual_seed(seed)
    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_t[idx], y_t[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        scheduler.step()
        last_loss = epoch_loss / max(steps, 1)

    model.eval()
    return model, {"final_loss": round(last_loss, 5), "trainable_params": model.count_parameters()}


@torch.no_grad()
def predict_adapter(model: ResidualAdapterClassifier, X: np.ndarray) -> np.ndarray:
    model.eval()
    mu = getattr(model, "feat_mean", None)
    sd = getattr(model, "feat_std", None)
    xt = torch.from_numpy(X.astype(np.float32))
    if mu is not None and sd is not None:
        xt = (xt - mu) / sd
    probs = torch.sigmoid(model(xt)).numpy()
    return probs


def train_attention_mil(
    bags_train: List[Tuple[np.ndarray, int, Optional[np.ndarray]]],
    seed: int = 42,
    hidden_dim: int = 256,
    attn_dim: int = 128,
    epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    aux_instance_weight: float = 0.35,
) -> Tuple[GatedAttentionMIL, Dict[str, object]]:
    """Train Gated Attention-MIL over slide bags.

    Each item in bags_train is (patch_features [K, D], slide_label {0,1}, optional patch_labels [K]).
    """
    set_seed(seed)
    all_feats = np.concatenate([b[0] for b in bags_train], axis=0)
    in_dim = int(all_feats.shape[1])
    mu = all_feats.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(all_feats.std(axis=0, keepdims=True), 1e-5).astype(np.float32)

    norm_bags = [
        (
            torch.from_numpy(((x - mu) / sd).astype(np.float32)),
            torch.tensor(float(y_s), dtype=torch.float32),
            torch.from_numpy(y_p.astype(np.float32)) if y_p is not None else None,
        )
        for x, y_s, y_p in bags_train
    ]

    model = GatedAttentionMIL(in_dim=in_dim, hidden_dim=hidden_dim, attn_dim=attn_dim)
    model.register_buffer("feat_mean", torch.from_numpy(mu.squeeze(0)))
    model.register_buffer("feat_std", torch.from_numpy(sd.squeeze(0)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_pos = max(sum(float(b[1]) for b in bags_train), 1.0)
    n_neg = max(len(bags_train) - n_pos, 1.0)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    slide_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    inst_crit = nn.BCEWithLogitsLoss()

    rng = np.random.default_rng(seed)
    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(norm_bags))
        epoch_loss = 0.0
        for idx in order:
            xb, y_s, y_p = norm_bags[int(idx)]
            optimizer.zero_grad()
            slide_logit, _, inst_logits = model(xb)
            loss = slide_crit(slide_logit.unsqueeze(0), y_s.unsqueeze(0))
            if y_p is not None and aux_instance_weight > 0:
                loss = loss + aux_instance_weight * inst_crit(inst_logits, y_p)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
        scheduler.step()
        last_loss = epoch_loss / max(len(norm_bags), 1)

    model.eval()
    return model, {"final_loss": round(last_loss, 5), "trainable_params": model.count_parameters()}


@torch.no_grad()
def predict_attention_mil(
    model: GatedAttentionMIL, bag_feats: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run Attention-MIL inference on a single slide bag.

    Returns (slide_tumor_prob, attn_weights [K], patch_probs [K]).
    """
    model.eval()
    xt = torch.from_numpy(bag_feats.astype(np.float32))
    mu = getattr(model, "feat_mean", None)
    sd = getattr(model, "feat_std", None)
    if mu is not None and sd is not None:
        xt = (xt - mu) / sd
    slide_logit, attn_w, inst_logits = model(xt)
    return (
        float(torch.sigmoid(slide_logit).item()),
        attn_w.numpy(),
        torch.sigmoid(inst_logits).numpy(),
    )
