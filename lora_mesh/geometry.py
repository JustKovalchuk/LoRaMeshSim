from dataclasses import dataclass
from enum import Enum
import math
import random
from typing import Optional, Sequence, Union
import numpy as np


@dataclass
class Point2D:
    x: float
    y: float

    def __add__(self, other: "Point2D") -> "Point2D":
        return Point2D(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Point2D") -> "Point2D":
        return Point2D(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Point2D":
        return Point2D(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> "Point2D":
        return Point2D(self.x * scalar, self.y * scalar)

    def distance_to(self, other: "Point2D") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def as_numpy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    @classmethod
    def from_numpy(cls, arr: Union[np.ndarray, Sequence[float]]) -> "Point2D":
        return cls(float(arr[0]), float(arr[1]))


class Geometry:
    @staticmethod
    def _ccw(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> bool:
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    @staticmethod
    def segments_intersect(
        a: Sequence[float],
        b: Sequence[float],
        c: Sequence[float],
        d: Sequence[float],
    ) -> bool:
        ccw = Geometry._ccw
        return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)

    @staticmethod
    def line_intersects_rect(
        p1: Sequence[float],
        p2: Sequence[float],
        rect: tuple[float, float, float, float],
    ) -> bool:
        rx, ry, rw, rh = rect
        p1x, p1y = p1[0], p1[1]
        p2x, p2y = p2[0], p2[1]

        if min(p1x, p2x) > rx + rw or max(p1x, p2x) < rx:
            return False
        if min(p1y, p2y) > ry + rh or max(p1y, p2y) < ry:
            return False

        rect_lines = (
            ((rx, ry), (rx + rw, ry)),
            ((rx + rw, ry), (rx + rw, ry + rh)),
            ((rx + rw, ry + rh), (rx, ry + rh)),
            ((rx, ry + rh), (rx, ry)),
        )
        return any(Geometry.segments_intersect((p1x, p1y), (p2x, p2y), r1, r2) for r1, r2 in rect_lines)

    @staticmethod
    def rects_overlap(
        r1: tuple[float, float, float, float],
        r2: tuple[float, float, float, float],
    ) -> bool:
        return not (
            r1[0] + r1[2] < r2[0]
            or r1[0] > r2[0] + r2[2]
            or r1[1] + r1[3] < r2[1]
            or r1[1] > r2[1] + r2[3]
        )


class ObstacleType(str, Enum):
    BUILDINGS = "buildings"
    WALLS = "walls"
    MIXED = "mixed"


@dataclass
class Obstacle:
    x: float
    y: float
    width: float
    height: float

    def contains_point(self, p: Point2D) -> bool:
        return self.x <= p.x <= self.x + self.width and self.y <= p.y <= self.y + self.height

    def intersects_line(self, p1: Point2D, p2: Point2D) -> bool:
        return Geometry.line_intersects_rect(p1.as_tuple(), p2.as_tuple(), self.to_rect())

    def to_rect(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "w": self.width, "h": self.height}

    @classmethod
    def from_tuple(cls, rect: tuple[float, float, float, float]) -> "Obstacle":
        return cls(rect[0], rect[1], rect[2], rect[3])


class Scene:
    def __init__(self, field_size: float = 6.0, gateway_pos: Point2D = Point2D(0.0, 0.0)) -> None:
        self.field_size = field_size
        self.gateway_pos = gateway_pos
        self.obstacles: list[Obstacle] = []

    def update_gateway(self, gateway_pos: Union[Point2D, Sequence[float], np.ndarray]) -> None:
        if isinstance(gateway_pos, Point2D):
            self.gateway_pos = gateway_pos
        else:
            self.gateway_pos = Point2D(float(gateway_pos[0]), float(gateway_pos[1]))

    def clear(self) -> None:
        self.obstacles.clear()

    def clear_obstacles(self) -> None:
        self.obstacles.clear()

    def add_obstacle(self, obstacle: Obstacle) -> None:
        self.obstacles.append(obstacle)

    def is_point_in_obstacle(self, p: Union[Point2D, Sequence[float]], y: Optional[float] = None) -> bool:
        if y is not None:
            pt = Point2D(float(p), float(y))
        elif isinstance(p, Point2D):
            pt = p
        else:
            pt = Point2D(float(p[0]), float(p[1]))
        return any(obs.contains_point(pt) for obs in self.obstacles)

    def is_blocked(self, p1: Union[Point2D, Sequence[float]], p2: Union[Point2D, Sequence[float]]) -> bool:
        t1 = p1.as_tuple() if isinstance(p1, Point2D) else (float(p1[0]), float(p1[1]))
        t2 = p2.as_tuple() if isinstance(p2, Point2D) else (float(p2[0]), float(p2[1]))
        return any(Geometry.line_intersects_rect(t1, t2, obs.to_rect()) for obs in self.obstacles)

    def is_blocked_tuples(self, p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        return any(Geometry.line_intersects_rect(p1, p2, obs.to_rect()) for obs in self.obstacles)

    def get_obstacles_as_tuples(self) -> list[tuple[float, float, float, float]]:
        return [obs.to_rect() for obs in self.obstacles]

    def _sample_obstacle(self, obstacle_type: Union[str, ObstacleType]) -> Obstacle:
        f = self.field_size
        type_str = obstacle_type.value if isinstance(obstacle_type, ObstacleType) else str(obstacle_type)
        if type_str == ObstacleType.BUILDINGS.value:
            w = random.uniform(f * 0.06, f * 0.12)
            h = random.uniform(f * 0.06, f * 0.12)
        elif type_str == ObstacleType.WALLS.value:
            if random.random() > 0.5:
                w = random.uniform(f * 0.15, f * 0.45)
                h = 0.05
            else:
                w = 0.05
                h = random.uniform(f * 0.15, f * 0.45)
        else:
            obs_choice = random.randint(0, 1)
            if obs_choice == 0:
                w = random.uniform(f * 0.05, f * 0.1)
                h = random.uniform(f * 0.05, f * 0.1)
            elif random.random() > 0.5:
                w = random.uniform(f * 0.1, f * 0.4)
                h = 0.05
            else:
                w = 0.05
                h = random.uniform(f * 0.1, f * 0.4)

        x = random.uniform(-f / 2, f / 2 - w)
        y = random.uniform(-f / 2, f / 2 - h)
        return Obstacle(x, y, w, h)

    def generate_obstacles(self, count: int, obstacle_type: Union[str, ObstacleType] = ObstacleType.MIXED) -> list[Obstacle]:
        self.clear()
        gw_rect = (self.gateway_pos.x - 0.3, self.gateway_pos.y - 0.3, 0.6, 0.6)
        attempts = 0

        while len(self.obstacles) < count and attempts < 1000:
            attempts += 1
            cand = self._sample_obstacle(obstacle_type)
            if Geometry.rects_overlap(cand.to_rect(), gw_rect):
                continue
            padded = (cand.x - 0.1, cand.y - 0.1, cand.width + 0.2, cand.height + 0.2)
            if any(Geometry.rects_overlap(padded, obs.to_rect()) for obs in self.obstacles):
                continue
            self.obstacles.append(cand)

        return self.obstacles

    def generate_nodes_uniform(self, count: int) -> list[Point2D]:
        nodes: list[Point2D] = []
        attempts = 0
        bound = self.field_size / 2.0
        while len(nodes) < count and attempts < count * 100:
            attempts += 1
            cand = Point2D(random.uniform(-bound, bound), random.uniform(-bound, bound))
            if not self.is_point_in_obstacle(cand):
                nodes.append(cand)
        return nodes

    def generate_nodes_clustered(self, count: int) -> list[Point2D]:
        bound = self.field_size / 2.0
        n_clusters = max(2, count // 10)
        centers = [
            Point2D(random.uniform(-bound, bound), random.uniform(-bound, bound))
            for _ in range(n_clusters)
        ]

        nodes: list[Point2D] = []
        attempts = 0
        while len(nodes) < count and attempts < count * 200:
            attempts += 1
            center = random.choice(centers)
            cand = Point2D(
                float(np.clip(random.gauss(center.x, self.field_size * 0.08), -bound, bound)),
                float(np.clip(random.gauss(center.y, self.field_size * 0.08), -bound, bound)),
            )
            if not self.is_point_in_obstacle(cand):
                nodes.append(cand)
        return nodes

    def generate_nodes(self, count: int, profile: str = "uniform") -> list[Point2D]:
        if profile == "clustered":
            return self.generate_nodes_clustered(count)
        return self.generate_nodes_uniform(count)
