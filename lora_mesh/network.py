from typing import Optional, Sequence, Union
import numpy as np

from .channel import LogDistanceChannelModel, PropagationModel
from .geometry import Point2D, Scene
from .node import BaseNode, DeviceNode, GatewayNode
from .routing import MeshDijkstraRoutingStrategy, RoutingStrategy


class LoRaNetwork:
    def __init__(
        self,
        scene: Optional[Scene] = None,
        channel: Optional[PropagationModel] = None,
        routing: Optional[RoutingStrategy] = None,
        gateway: Optional[GatewayNode] = None,
    ) -> None:
        self.scene = scene or Scene()
        self.channel = channel or LogDistanceChannelModel()
        self.routing = routing or MeshDijkstraRoutingStrategy(field_size=self.scene.field_size)
        self.gateway = gateway or GatewayNode(0, self.scene.gateway_pos)

        self.nodes: list[BaseNode] = [self.gateway]
        self.parents: np.ndarray = np.array([-1], dtype=int)
        self.direct_links: np.ndarray = np.array([True], dtype=bool)

    def set_gateway_position(self, pos: Union[Point2D, Sequence[float], np.ndarray]) -> None:
        if isinstance(pos, Point2D):
            self.gateway.position = pos
        else:
            self.gateway.position = Point2D(float(pos[0]), float(pos[1]))
        self.scene.gateway_pos = self.gateway.position

    def add_device(self, device: DeviceNode) -> None:
        self.nodes.append(device)

    def clear_devices(self) -> None:
        self.nodes = [self.gateway]
        self.parents = np.array([-1], dtype=int)
        self.direct_links = np.array([True], dtype=bool)

    def populate_nodes(self, positions: Sequence[Union[Point2D, Sequence[float], np.ndarray]]) -> None:
        self.clear_devices()
        for idx, pos in enumerate(positions, start=1):
            if isinstance(pos, Point2D):
                pt = pos
            else:
                pt = Point2D(float(pos[0]), float(pos[1]))
            dev = DeviceNode(node_id=idx, position=pt)
            self.add_device(dev)
        self.update_topology()

    def update_topology(self) -> tuple[np.ndarray, np.ndarray]:
        self.parents, self.direct_links = self.routing.compute_topology(
            self.nodes, self.scene, self.channel
        )
        return self.parents, self.direct_links

    def get_route(self, source_id: int) -> Optional[list[int]]:
        return self.routing.get_route(source_id, self.parents, self.direct_links)

    def step_mobility(self, dt: float) -> None:
        for node in self.nodes[1:]:
            node.step_mobility(dt, self.scene)
        self.update_topology()

    def get_positions_matrix(self) -> np.ndarray:
        return np.array([[n.position.x, n.position.y] for n in self.nodes], dtype=float)

    def get_connected_count(self) -> int:
        if len(self.nodes) <= 1:
            return 0
        if self.routing.name == "star":
            return int(np.sum(self.direct_links[1:]))
        return int(np.sum(self.parents[1:] != -1))

    def export_state_dict(self) -> dict:
        return {
            "gateway": self.gateway.to_dict(),
            "nodes": [node.to_dict() for node in self.nodes[1:]],
            "obstacles": [obs.to_dict() for obs in self.scene.obstacles],
            "field_size": self.scene.field_size,
            "routing": self.routing.name,
            "parents": self.parents.tolist(),
            "direct_links": self.direct_links.tolist(),
            "connected_nodes": self.get_connected_count(),
            "total_devices": len(self.nodes) - 1,
        }
