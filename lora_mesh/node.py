from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
import random
from typing import Optional
import numpy as np

from .geometry import Point2D, Scene
from .phy import LoRaRadioProfile


class NodeRole(str, Enum):
    GATEWAY = "gateway"
    DEVICE = "device"


@dataclass
class NodeMetrics:
    packets_generated: int = 0
    packets_delivered: int = 0
    packets_relayed: int = 0
    retries_count: int = 0
    energy_consumed: float = 0.0
    delays: list[float] = field(default_factory=list)

    @property
    def pdr(self) -> float:
        if self.packets_generated == 0:
            return 0.0
        return (self.packets_delivered / self.packets_generated) * 100.0

    @property
    def avg_delay(self) -> float:
        if not self.delays:
            return 0.0
        return float(np.mean(self.delays))

    def reset(self) -> None:
        self.packets_generated = 0
        self.packets_delivered = 0
        self.packets_relayed = 0
        self.retries_count = 0
        self.energy_consumed = 0.0
        self.delays.clear()


class MobilityModel(ABC):
    @abstractmethod
    def step(self, node: "BaseNode", dt: float, scene: Scene) -> None:
        pass


class StationaryMobility(MobilityModel):
    def step(self, node: "BaseNode", dt: float, scene: Scene) -> None:
        pass


class RandomWaypointMobility(MobilityModel):
    def __init__(self, speed: float = 0.004) -> None:
        self.speed = speed

    def step(self, node: "BaseNode", dt: float, scene: Scene) -> None:
        bound = scene.field_size / 2.0
        old_pos = Point2D(node.position.x, node.position.y)

        node.position.x += node.velocity.x * dt
        node.position.y += node.velocity.y * dt

        if node.position.x > bound:
            node.position.x = bound
            node.velocity.x *= -1.0
        elif node.position.x < -bound:
            node.position.x = -bound
            node.velocity.x *= -1.0

        if node.position.y > bound:
            node.position.y = bound
            node.velocity.y *= -1.0
        elif node.position.y < -bound:
            node.position.y = -bound
            node.velocity.y *= -1.0

        if scene.is_point_in_obstacle(node.position):
            node.position = old_pos
            node.velocity.x *= -1.0
            node.velocity.y *= -1.0


class BaseNode:
    def __init__(
        self,
        node_id: int,
        position: Point2D,
        role: NodeRole = NodeRole.DEVICE,
        radio: Optional[LoRaRadioProfile] = None,
        mobility: Optional[MobilityModel] = None,
    ) -> None:
        self.node_id = node_id
        self.position = position
        self.velocity = Point2D(0.0, 0.0)
        self.role = role
        self.radio = radio or LoRaRadioProfile()
        self.mobility = mobility or StationaryMobility()
        self.metrics = NodeMetrics()

    def set_random_velocity(self, speed: float) -> None:
        ang = random.uniform(0.0, 2.0 * math.pi)
        self.velocity = Point2D(math.cos(ang) * speed, math.sin(ang) * speed)

    def step_mobility(self, dt: float, scene: Scene) -> None:
        self.mobility.step(self, dt, scene)

    def record_tx(self, energy: float) -> None:
        self.metrics.energy_consumed += energy

    def record_rx(self, energy: float) -> None:
        self.metrics.energy_consumed += energy

    def record_relay(self, energy: float) -> None:
        self.metrics.packets_relayed += 1
        self.metrics.energy_consumed += energy

    def record_packet(self, delivered: bool, delay: Optional[float] = None, attempts: int = 1) -> None:
        self.metrics.packets_generated += 1
        self.metrics.retries_count += max(0, attempts - 1)
        if delivered:
            self.metrics.packets_delivered += 1
            if delay is not None:
                self.metrics.delays.append(delay)

    def to_dict(self) -> dict:
        return {
            "id": self.node_id,
            "role": self.role.value,
            "x": self.position.x,
            "y": self.position.y,
            "vx": self.velocity.x,
            "vy": self.velocity.y,
            "pdr": self.metrics.pdr,
            "energy": self.metrics.energy_consumed,
            "relayed": self.metrics.packets_relayed,
        }


Node = BaseNode


class GatewayNode(BaseNode):
    def __init__(
        self,
        node_id: int = 0,
        position: Optional[Point2D] = None,
        radio: Optional[LoRaRadioProfile] = None,
    ) -> None:
        pos = position or Point2D(0.0, 0.0)
        super().__init__(
            node_id=node_id,
            position=pos,
            role=NodeRole.GATEWAY,
            radio=radio,
            mobility=StationaryMobility(),
        )


class DeviceNode(BaseNode):
    def __init__(
        self,
        node_id: int,
        position: Point2D,
        radio: Optional[LoRaRadioProfile] = None,
        mobility: Optional[MobilityModel] = None,
    ) -> None:
        super().__init__(
            node_id=node_id,
            position=position,
            role=NodeRole.DEVICE,
            radio=radio,
            mobility=mobility or StationaryMobility(),
        )
