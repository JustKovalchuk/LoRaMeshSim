from dataclasses import dataclass
from typing import Optional, Sequence, Union
import numpy as np

from lora_mesh.geometry import Geometry, ObstacleType, Point2D, Scene

Obstacle = tuple[float, float, float, float]


@dataclass
class SceneConfig:
    field_size: float
    obstacles_count: int
    nodes_count: int
    obstacle_type: Union[str, ObstacleType] = ObstacleType.MIXED
    node_profile: str = "uniform"

    def __init__(
        self,
        field_size: float,
        obstacles_count: int,
        nodes_count: int,
        obstacle_type: Optional[Union[str, ObstacleType]] = None,
        node_profile: str = "uniform",
        type: Optional[Union[str, ObstacleType]] = None,
        obstacle_profile: Optional[Union[str, ObstacleType]] = None,
    ) -> None:
        self.field_size = field_size
        self.obstacles_count = obstacles_count
        self.nodes_count = nodes_count
        self.node_profile = node_profile
        self.obstacle_type = (
            obstacle_type
            or type
            or obstacle_profile
            or ObstacleType.MIXED
        )

    @property
    def obstacle_profile(self) -> Union[str, ObstacleType]:
        return self.obstacle_type

    @obstacle_profile.setter
    def obstacle_profile(self, val: Union[str, ObstacleType]) -> None:
        self.obstacle_type = val

    @property
    def type(self) -> Union[str, ObstacleType]:
        return self.obstacle_type

    @type.setter
    def type(self, val: Union[str, ObstacleType]) -> None:
        self.obstacle_type = val


class SceneBuilder:
    def __init__(self, gateway_pos: Union[np.ndarray, Sequence[float]]) -> None:
        self.gateway_pos = np.array(gateway_pos, dtype=float)
        self.scene = Scene(gateway_pos=Point2D.from_numpy(self.gateway_pos))
        self.obstacles: list[Obstacle] = []
        self.nodes: np.ndarray = np.array([])

    def update_gateway(self, gateway_pos: Union[np.ndarray, Sequence[float]]) -> None:
        self.gateway_pos = np.array(gateway_pos, dtype=float)
        self.scene.update_gateway(self.gateway_pos)

    def is_point_in_obstacle(self, x: float, y: float) -> bool:
        return self.scene.is_point_in_obstacle(x, y)

    def is_blocked(self, p1: Sequence[float], p2: Sequence[float]) -> bool:
        return self.scene.is_blocked(p1, p2)

    def generate_obstacles(self, cfg: SceneConfig) -> list[Obstacle]:
        self.scene.field_size = cfg.field_size
        obs_type = getattr(cfg, "obstacle_type", getattr(cfg, "type", getattr(cfg, "obstacle_profile", ObstacleType.MIXED)))
        self.scene.generate_obstacles(cfg.obstacles_count, obs_type)
        self.obstacles = self.scene.get_obstacles_as_tuples()
        return self.obstacles

    def generate_nodes(self, cfg: SceneConfig) -> np.ndarray:
        self.scene.field_size = cfg.field_size
        nodes = self.scene.generate_nodes(cfg.nodes_count, cfg.node_profile)
        self.nodes = np.array([p.as_numpy() for p in nodes], dtype=float)
        return self.nodes
