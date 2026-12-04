"""NetworkX-backed weighted trust graph with edge weights bounded in [0, 1]."""

from __future__ import annotations

import networkx as nx


def _clamp_trust(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _edge_key(source_id: str, target_id: str) -> tuple[str, str]:
    return (source_id, target_id) if source_id <= target_id else (target_id, source_id)


class TrustNetwork:
    """Undirected weighted graph storing interpersonal trust edges in [0, 1]."""

    def __init__(self, growth_rate_smoothing_alpha: float = 0.3) -> None:
        """Initialize an empty NetworkX trust graph and smoothed growth-rate tracker."""
        self.graph: nx.Graph = nx.Graph()
        self.growth_rate_smoothing_alpha = growth_rate_smoothing_alpha
        self._growth_rates: dict[tuple[str, str], float] = {}

    def _record_delta(self, source_id: str, target_id: str, delta: float) -> None:
        key = _edge_key(source_id, target_id)
        prev_rate = self._growth_rates.get(key, 0.0)
        alpha = self.growth_rate_smoothing_alpha
        self._growth_rates[key] = alpha * delta + (1.0 - alpha) * prev_rate

    def set_trust(self, source_id: str, target_id: str, weight: float) -> float:
        """Set or update the trust weight between two entities, clamped to [0, 1]."""
        clamped = _clamp_trust(weight)
        self.graph.add_edge(source_id, target_id, weight=clamped)
        key = _edge_key(source_id, target_id)
        self._growth_rates.setdefault(key, 0.0)
        return clamped

    def get_trust(self, source_id: str, target_id: str, default: float = 0.0) -> float:
        """Return the trust weight between two entities, or default if no edge exists."""
        if not self.graph.has_edge(source_id, target_id):
            return default
        data = self.graph.get_edge_data(source_id, target_id)
        return float(data["weight"]) if data is not None else default

    def update_trust(self, source_id: str, target_id: str, delta: float) -> float:
        """Adjust a trust edge by delta, clamping to [0, 1], and update growth rate."""
        prev = self.get_trust(source_id, target_id, default=0.0)
        updated = _clamp_trust(prev + delta)
        self.graph.add_edge(source_id, target_id, weight=updated)
        self._record_delta(source_id, target_id, updated - prev)
        return updated

    def apply_logistic_growth(self, source_id: str, target_id: str, r: float) -> float:
        """Apply logistic trust growth T(t+1) = T(t) + r * T(t) * (1 - T(t))."""
        prev = self.get_trust(source_id, target_id, default=0.0)
        delta = r * prev * (1.0 - prev)
        return self.update_trust(source_id, target_id, delta)

    def apply_decay(self, source_id: str, target_id: str, decay: float) -> float:
        """Decay trust linearly by `decay`, bounded at 0.0, and update growth rate."""
        return self.update_trust(source_id, target_id, -abs(decay))

    def trust_growth_rate(self, agent_id: str, child_id: str = "child") -> float:
        """Return the smoothed per-step trust delta between child and agent_id."""
        return self._growth_rates.get(_edge_key(child_id, agent_id), 0.0)

    def all_child_trusts(self, child_id: str = "child") -> dict[str, float]:
        """Return a mapping of neighbor agent_id -> trust weight for the child node."""
        if child_id not in self.graph:
            return {}
        return {
            str(neighbor): float(self.graph[child_id][neighbor]["weight"])
            for neighbor in sorted(self.graph.neighbors(child_id))
        }

    def remove_agent(self, agent_id: str) -> None:
        """Remove an agent node and its associated growth-rate tracking entries."""
        if agent_id in self.graph:
            self.graph.remove_node(agent_id)
        stale_keys = [k for k in self._growth_rates if agent_id in k]
        for k in stale_keys:
            del self._growth_rates[k]
