from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional
import numpy as np

from .channel import PropagationModel
from .geometry import Scene
from .node import BaseNode


class RoutingMetricType(str, Enum):
    BALANCED = "balanced"
    MIN_HOPS = "min_hops"
    DISTANCE_FIRST = "distance_first"
    BASIC_FLOODING = "basic_flooding"
    MANAGED_FLOODING = "managed_flooding"


class RoutingStrategy(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    def is_flooding(self) -> bool:
        return False

    @abstractmethod
    def compute_topology(
        self,
        nodes: list[BaseNode],
        scene: Scene,
        channel: PropagationModel,
    ) -> tuple[np.ndarray, np.ndarray]:
        pass

    @abstractmethod
    def get_route(
        self,
        source_id: int,
        parents: np.ndarray,
        direct_links: np.ndarray,
    ) -> Optional[list[int]]:
        pass


class StarRoutingStrategy(RoutingStrategy):
    @property
    def name(self) -> str:
        return "star"

    def compute_topology(
        self,
        nodes: list[BaseNode],
        scene: Scene,
        channel: PropagationModel,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(nodes)
        parents = np.full(n, -1, dtype=int)
        direct_links = np.zeros(n, dtype=bool)
        gw = nodes[0]

        for i in range(1, n):
            ok, _ = channel.is_link_ok(nodes[i].position, gw.position, nodes[i].radio, scene)
            direct_links[i] = ok
            if ok:
                parents[i] = 0

        return parents, direct_links

    def get_route(
        self,
        source_id: int,
        parents: np.ndarray,
        direct_links: np.ndarray,
    ) -> Optional[list[int]]:
        if direct_links[source_id]:
            return [source_id, 0]
        return None


class MeshDijkstraRoutingStrategy(RoutingStrategy):
    def __init__(
        self,
        metric: RoutingMetricType = RoutingMetricType.BALANCED,
        field_size: float = 6.0,
    ) -> None:
        self.metric = metric
        self.field_size = field_size

    @property
    def name(self) -> str:
        return "mesh"

    def compute_topology(
        self,
        nodes: list[BaseNode],
        scene: Scene,
        channel: PropagationModel,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(nodes)
        costs = np.full(n, np.inf)
        costs[0] = 0.0
        parent = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)

        positions = [node.position for node in nodes]
        radios = [node.radio for node in nodes]

        pos_coords = np.array([[p.x, p.y] for p in positions], dtype=float)
        dist_matrix = np.linalg.norm(pos_coords[:, None, :] - pos_coords[None, :, :], axis=-1)

        shadow_sigma = getattr(channel, "shadow_sigma_db", 0.0)
        shadow_noise = np.random.normal(0.0, shadow_sigma, (n, n)) if shadow_sigma > 0 else np.zeros((n, n))

        link_cache: dict[tuple[int, int], tuple[bool, float]] = {}

        def get_link(u_idx: int, v_idx: int) -> tuple[bool, float]:
            key = (u_idx, v_idx)
            if key not in link_cache:
                link_cache[key] = channel.is_link_ok(
                    positions[u_idx],
                    positions[v_idx],
                    radios[u_idx],
                    scene,
                    shadow_noise_db=float(shadow_noise[u_idx, v_idx]),
                )
            return link_cache[key]

        direct_links = np.zeros(n, dtype=bool)
        for i in range(1, n):
            direct_links[i] = get_link(i, 0)[0]

        for _ in range(n):
            candidates = np.where(~visited)[0]
            if len(candidates) == 0:
                break
            u = candidates[np.argmin(costs[candidates])]
            if costs[u] == np.inf:
                break
            visited[u] = True

            for v in range(n):
                if v == u or visited[v]:
                    continue
                ok, rssi = get_link(u, v)
                if not ok:
                    continue

                hop_penalty = 1.0
                dist = float(dist_matrix[u, v])
                distance_penalty = dist / max(self.field_size, 1e-6)

                if self.metric in (RoutingMetricType.MIN_HOPS, "min_hops"):
                    edge_cost = hop_penalty
                elif self.metric in (RoutingMetricType.DISTANCE_FIRST, "distance_first"):
                    edge_cost = hop_penalty + (2.0 * distance_penalty)
                else:
                    sensitivity = radios[u].receiver_sensitivity_dbm
                    quality_penalty = max(0.0, (sensitivity + 20.0 - rssi) / 20.0)
                    edge_cost = hop_penalty + distance_penalty + quality_penalty

                if costs[u] + edge_cost < costs[v]:
                    costs[v] = costs[u] + edge_cost
                    parent[v] = u

        for idx, node in enumerate(nodes):
            node.gateway_rank = float(costs[idx])

        return parent, direct_links

    def get_route(
        self,
        source_id: int,
        parents: np.ndarray,
        direct_links: np.ndarray,
    ) -> Optional[list[int]]:
        if parents[source_id] == -1:
            return None

        route = [source_id]
        cur = source_id
        visited = {source_id}

        while cur != 0:
            cur = int(parents[cur])
            if cur in visited or cur == -1:
                return None
            visited.add(cur)
            route.append(cur)

        return route


class BasicFloodingStrategy(RoutingStrategy):
    def __init__(self, max_hops: int = 6) -> None:
        self.max_hops = max_hops

    @property
    def name(self) -> str:
        return "basic_flooding"

    @property
    def is_flooding(self) -> bool:
        return True

    def compute_topology(
        self,
        nodes: list[BaseNode],
        scene: Scene,
        channel: PropagationModel,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(nodes)
        ranks = np.full(n, np.inf)
        ranks[0] = 0.0
        parent = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)
        direct_links = np.zeros(n, dtype=bool)

        for i in range(1, n):
            ok, rssi = channel.is_link_ok(nodes[i].position, nodes[0].position, nodes[i].radio, scene)
            direct_links[i] = ok
            if ok:
                nodes[i].gateway_rssi = rssi

        for _ in range(n):
            candidates = np.where(~visited)[0]
            if len(candidates) == 0:
                break
            u = candidates[np.argmin(ranks[candidates])]
            if ranks[u] == np.inf:
                break
            visited[u] = True

            for v in range(n):
                if v == u or visited[v]:
                    continue
                ok, rssi = channel.is_link_ok(nodes[v].position, nodes[u].position, nodes[v].radio, scene)
                if not ok:
                    continue
                sensitivity = nodes[v].radio.receiver_sensitivity_dbm
                rssi_penalty = max(0.0, (sensitivity + 30.0 - rssi) / 25.0)
                step_rank = 1.0 + rssi_penalty
                if ranks[u] + step_rank < ranks[v]:
                    ranks[v] = ranks[u] + step_rank
                    parent[v] = u
                    nodes[v].gateway_rssi = rssi

        for idx, node in enumerate(nodes):
            node.gateway_rank = float(ranks[idx])

        return parent, direct_links

    def get_route(
        self,
        source_id: int,
        parents: np.ndarray,
        direct_links: np.ndarray,
    ) -> Optional[list[int]]:
        if parents[source_id] == -1:
            return None
        return [source_id, 0]

    def should_relay(
        self,
        node: BaseNode,
        sender_rank: float,
        rssi_dbm: float,
        snr_db: float,
        rssi_snr_enabled: bool = False,
        battery_threshold_enabled: bool = False,
        battery_threshold_pct: float = 20.0,
    ) -> bool:
        if battery_threshold_enabled and node.battery_percent < battery_threshold_pct:
            return False
        if rssi_snr_enabled and node.gateway_rank >= sender_rank:
            return False
        return True


class ManagedFloodingStrategy(BasicFloodingStrategy):
    def __init__(
        self,
        max_hops: int = 6,
        rssi_snr_enabled: bool = True,
        battery_threshold_enabled: bool = True,
        battery_threshold_pct: float = 20.0,
    ) -> None:
        super().__init__(max_hops=max_hops)
        self.rssi_snr_enabled = rssi_snr_enabled
        self.battery_threshold_enabled = battery_threshold_enabled
        self.battery_threshold_pct = battery_threshold_pct

    @property
    def name(self) -> str:
        return "managed_flooding"

    def should_relay(
        self,
        node: BaseNode,
        sender_rank: float,
        rssi_dbm: float,
        snr_db: float,
        rssi_snr_enabled: Optional[bool] = None,
        battery_threshold_enabled: Optional[bool] = None,
        battery_threshold_pct: Optional[float] = None,
    ) -> bool:
        use_rssi_snr = self.rssi_snr_enabled if rssi_snr_enabled is None else rssi_snr_enabled
        use_battery = self.battery_threshold_enabled if battery_threshold_enabled is None else battery_threshold_enabled
        min_bat = self.battery_threshold_pct if battery_threshold_pct is None else battery_threshold_pct

        if use_battery and node.battery_percent < min_bat:
            return False

        if use_rssi_snr:
            if not np.isfinite(node.gateway_rank) or node.gateway_rank >= sender_rank - 0.05:
                return False
            if rssi_dbm < node.radio.receiver_sensitivity_dbm or snr_db < node.radio.snr_threshold_db:
                return False

        return True
