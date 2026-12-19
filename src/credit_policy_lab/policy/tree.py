"""Interpretable depth-limited *policy tree* learned directly for the decision problem.

A regression tree on CATEs answers "what is the effect?"; a policy tree answers "what should we do?".
Each leaf is assigned a single action, and splits are chosen to maximise the DR-estimated value of
the induced deterministic policy:

    V(node) = max_a  mean_{i in node} psi_a(x_i)
    gain    = n_L * V(L) + n_R * V(R) - n * V(node)

where ``psi_a`` are the AIPW/DR scores (unbiased for E[Y(a)] - E[Y(0)] under overlap, up to the
behaviour propensities' accuracy). The result is a short, auditable rule set ("credit score <= 640
and utilisation > 0.55 -> hold") that a credit-policy committee can sign off on, unlike a raw
uplift model whose recommendations cannot be explained.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from credit_policy_lab.simulator.constants import A_HOLD, ACTION_NAMES, N_ACTIONS


def policy_dr_scores(y: np.ndarray, a: np.ndarray, mu: np.ndarray, e: np.ndarray) -> np.ndarray:
    """(n, 3) DR value scores: psi[:, a] estimates E[Y(a)] on the row's own distribution."""
    psi = np.zeros((len(y), N_ACTIONS))
    for k in range(N_ACTIONS):
        w = (a == k) / np.clip(e[:, k], 1e-6, None)
        psi[:, k] = mu[:, k] + w * (y - mu[:, k])
    return psi


@dataclass
class Node:
    n: int
    action: int
    value: float            # mean psi of assigned action in this node
    value_by_action: np.ndarray
    feature: int | None = None
    threshold: float | None = None
    left: Node | None = None
    right: Node | None = None
    depth: int = 0
    eligible: np.ndarray | None = None  # global eligibility mask (n, 3), None = all allowed

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _best_action(psi: np.ndarray, idx: np.ndarray, eligible: np.ndarray | None) -> tuple[int, float, np.ndarray]:
    vals = psi[idx].mean(axis=0)
    if eligible is not None:
        allowed = eligible[idx].all(axis=0)  # action allowed only if legal for every member
        vals_sel = np.where(allowed, vals, -np.inf)
        vals_sel[A_HOLD] = 0.0
    else:
        vals_sel = vals.copy()
        vals_sel[A_HOLD] = 0.0
    a = int(vals_sel.argmax())
    return a, float(vals_sel[a]), vals


class DRPolicyTree:
    def __init__(self, feature_names: list[str], max_depth: int = 3, min_leaf: int = 1500,
                 n_thresholds: int = 16, seed: int = 0):
        self.feature_names = list(feature_names)
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_thresholds = n_thresholds
        self.seed = seed
        self.root: Node | None = None
        self._eligible: np.ndarray | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, psi: np.ndarray, eligible: np.ndarray | None = None) -> DRPolicyTree:
        self._eligible = eligible
        order = np.arange(len(X))
        self.root = self._grow(X, psi, order, depth=0)
        return self

    def _grow(self, X: np.ndarray, psi: np.ndarray, idx: np.ndarray, depth: int) -> Node:
        a, v, vals = _best_action(psi, idx, self._eligible)
        node = Node(n=len(idx), action=a, value=v, value_by_action=vals, depth=depth)
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
            return node
        best = None
        for f in range(X.shape[1]):
            x = X[idx, f]
            qs = np.quantile(x, np.linspace(0.05, 0.95, self.n_thresholds))
            for thr in np.unique(qs):
                go_left = x <= thr
                n_l = int(go_left.sum())
                if n_l < self.min_leaf or len(idx) - n_l < self.min_leaf:
                    continue
                il, ir = idx[go_left], idx[~go_left]
                al, vl, _ = _best_action(psi, il, self._eligible)
                ar, vr, _ = _best_action(psi, ir, self._eligible)
                gain = (n_l * vl + (len(idx) - n_l) * vr) / len(idx) - v
                if best is None or gain > best[0]:
                    best = (gain, f, float(thr), il, ir, al, vl, ar, vr)
        if best is None or best[0] <= 1e-4:
            return node
        _, f, thr, il, ir, al, vl, ar, vr = best
        node.feature, node.threshold = f, thr
        node.left = Node(n=len(il), action=al, value=vl, value_by_action=_best_action(psi, il, self._eligible)[2], depth=depth + 1)
        node.right = Node(n=len(ir), action=ar, value=vr, value_by_action=_best_action(psi, ir, self._eligible)[2], depth=depth + 1)
        if depth + 1 < self.max_depth:
            node.left = self._grow(X, psi, il, depth + 1)
            node.right = self._grow(X, psi, ir, depth + 1)
        return node

    # ------------------------------------------------------------------ predict
    def _leaf(self, x: np.ndarray) -> Node:
        assert self.root is not None
        node = self.root
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right  # type: ignore[index]
        return node

    def predict_action(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._leaf(x).action for x in X], dtype=int)

    def dr_value(self, X: np.ndarray, psi: np.ndarray) -> float:
        """DR estimate of the tree's policy value (absolute, i.e. E[Y(pi)])."""
        return float(psi[np.arange(len(X)), self.predict_action(X)].mean())

    def leaves(self) -> list[tuple[list[str], Node]]:
        out: list[tuple[list[str], Node]] = []

        def walk(node: Node, conds: list[str]):
            if node.is_leaf:
                out.append((conds, node))
                return
            name = self.feature_names[node.feature]  # type: ignore[index]
            walk(node.left, conds + [f"{name} <= {node.threshold:.3g}"])  # type: ignore[arg-type]
            walk(node.right, conds + [f"{name} > {node.threshold:.3g}"])  # type: ignore[arg-type]

        assert self.root is not None
        walk(self.root, [])
        return out

    def rules_table(self, total_n: int | None = None) -> list[dict]:
        n_total = total_n or (self.root.n if self.root else 1)
        rows = []
        for conds, leaf in self.leaves():
            rows.append(
                {
                    "rule": " AND ".join(conds) if conds else "(all accounts)",
                    "action": ACTION_NAMES[leaf.action],
                    "n": leaf.n,
                    "share": leaf.n / n_total,
                    "dr_value_hold": float(leaf.value_by_action[A_HOLD]),
                    "dr_value_cli": float(leaf.value_by_action[1]),
                    "dr_value_promo": float(leaf.value_by_action[2]),
                }
            )
        return rows

    def to_dict(self) -> dict:
        def ser(node: Node) -> dict:
            d = {"n": node.n, "action": node.action, "value": node.value, "depth": node.depth}
            if not node.is_leaf:
                d["feature"] = self.feature_names[node.feature]  # type: ignore[index]
                d["threshold"] = node.threshold
                d["left"], d["right"] = ser(node.left), ser(node.right)  # type: ignore[arg-type]
            return d

        assert self.root is not None
        return {"max_depth": self.max_depth, "min_leaf": self.min_leaf, "tree": ser(self.root)}


def node_dict_leaf_prediction(tree_dict: dict, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Evaluate a serialised tree (from ``to_dict``) on a raw feature matrix."""
    pos = {f: k for k, f in enumerate(feature_names)}

    def pred(x: np.ndarray, node: dict) -> int:
        while "feature" in node:
            node = node["left"] if x[pos[node["feature"]]] <= node["threshold"] else node["right"]
        return int(node["action"])

    return np.array([pred(x, tree_dict["tree"]) for x in X], dtype=int)


@dataclass
class LeafStat:
    conds: list[str]
    n: int
    action: int
    values: dict[int, float] = field(default_factory=dict)
