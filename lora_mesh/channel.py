from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import math
import random
from typing import Optional, Union

from .geometry import Point2D, Scene
from .phy import LoRaRadioProfile


class PropagationModel(ABC):
    @abstractmethod
    def compute_rssi_snr(
        self,
        tx_pos: Point2D,
        rx_pos: Point2D,
        tx_power_dbm: float,
        scene: Scene,
        shadow_noise_db: Optional[float] = None,
    ) -> tuple[float, float]:
        pass

    @abstractmethod
    def is_link_ok(
        self,
        tx_pos: Point2D,
        rx_pos: Point2D,
        radio: LoRaRadioProfile,
        scene: Scene,
        shadow_noise_db: Optional[float] = None,
    ) -> tuple[bool, float]:
        pass


@dataclass
class LogDistanceChannelModel(PropagationModel):
    l0_db: float = 40.0
    path_loss_exp: float = 2.8
    shadow_sigma_db: float = 2.0
    noise_floor_dbm: float = -121.0
    obstacle_extra_loss_db: float = 18.0
    hard_obstacle_block: bool = False

    def compute_rssi_snr(
        self,
        tx_pos: Point2D,
        rx_pos: Point2D,
        tx_power_dbm: float,
        scene: Scene,
        shadow_noise_db: Optional[float] = None,
    ) -> tuple[float, float]:
        d_km = max(tx_pos.distance_to(rx_pos), 0.001)
        shadow_db = random.gauss(0.0, self.shadow_sigma_db) if shadow_noise_db is None else shadow_noise_db
        loss_db = self.l0_db + 10.0 * self.path_loss_exp * math.log10(d_km * 1000.0) + shadow_db

        if scene.is_blocked(tx_pos, rx_pos) and not self.hard_obstacle_block:
            loss_db += self.obstacle_extra_loss_db

        rssi_dbm = tx_power_dbm - loss_db
        snr_db = rssi_dbm - self.noise_floor_dbm
        return rssi_dbm, snr_db

    def is_link_ok(
        self,
        tx_pos: Point2D,
        rx_pos: Point2D,
        radio: LoRaRadioProfile,
        scene: Scene,
        shadow_noise_db: Optional[float] = None,
    ) -> tuple[bool, float]:
        if self.hard_obstacle_block and scene.is_blocked(tx_pos, rx_pos):
            return False, -200.0

        rssi_dbm, snr_db = self.compute_rssi_snr(
            tx_pos, rx_pos, radio.current_tx_power, scene, shadow_noise_db
        )
        ok = (
            rssi_dbm >= radio.receiver_sensitivity_dbm
            and snr_db >= radio.snr_threshold_db
        )
        return ok, rssi_dbm


@dataclass
class DistanceRadiusChannelModel(PropagationModel):
    distance_radius_km: float = 2.0

    def compute_rssi_snr(
        self,
        tx_pos: Point2D,
        rx_pos: Point2D,
        tx_power_dbm: float,
        scene: Scene,
        shadow_noise_db: Optional[float] = None,
    ) -> tuple[float, float]:
        dist = tx_pos.distance_to(rx_pos)
        rssi = -100.0 if dist <= self.distance_radius_km else -150.0
        snr = 10.0 if dist <= self.distance_radius_km else -20.0
        return rssi, snr

    def is_link_ok(
        self,
        tx_pos: Point2D,
        rx_pos: Point2D,
        radio: LoRaRadioProfile,
        scene: Scene,
        shadow_noise_db: Optional[float] = None,
    ) -> tuple[bool, float]:
        dist_km = tx_pos.distance_to(rx_pos)
        ok = dist_km <= self.distance_radius_km and not scene.is_blocked(tx_pos, rx_pos)
        return ok, -100.0


class ScenarioType(str, Enum):
    IDEAL = "ideal"
    NOISY = "noisy"
    DENSE = "dense"
    BLOCKED = "blocked"


@dataclass
class EnvironmentScenario:
    name: str
    noise_floor_dbm: float
    shadow_sigma_db: float
    obstacle_extra_loss_db: float
    hard_obstacle_block: bool
    interval_multiplier: float = 1.0

    @classmethod
    def create(cls, name: Union[str, ScenarioType]) -> "EnvironmentScenario":
        try:
            scenario_key = ScenarioType(name)
        except ValueError:
            return cls(
                name=str(name),
                noise_floor_dbm=-118.0,
                shadow_sigma_db=3.0,
                obstacle_extra_loss_db=22.0,
                hard_obstacle_block=False,
                interval_multiplier=1.0,
            )
        return SCENARIO_PRESETS[scenario_key]

    def apply_to_model(self, model: LogDistanceChannelModel) -> None:
        model.noise_floor_dbm = self.noise_floor_dbm
        model.shadow_sigma_db = self.shadow_sigma_db
        model.obstacle_extra_loss_db = self.obstacle_extra_loss_db
        model.hard_obstacle_block = self.hard_obstacle_block


SCENARIO_PRESETS: dict[ScenarioType, EnvironmentScenario] = {
    ScenarioType.IDEAL: EnvironmentScenario("ideal", -121.0, 2.0, 18.0, False, 1.0),
    ScenarioType.NOISY: EnvironmentScenario("noisy", -114.0, 4.0, 24.0, False, 1.0),
    ScenarioType.DENSE: EnvironmentScenario("dense", -118.0, 3.0, 22.0, False, 0.6),
    ScenarioType.BLOCKED: EnvironmentScenario("blocked", -120.0, 2.5, 20.0, True, 1.0),
}


class SignalTracker:
    def __init__(self, capture_threshold_db: float = 6.0) -> None:
        self.capture_threshold_db = capture_threshold_db
        self.active_signals: dict[int, list[dict]] = {}
        self.total_collisions: int = 0
        self.node_collisions: dict[int, int] = {}

    def clear(self) -> None:
        self.active_signals.clear()
        self.total_collisions = 0
        self.node_collisions.clear()

    def is_channel_busy(
        self,
        node_id: int,
        current_time: float,
        min_rssi_dbm: Optional[float] = None,
    ) -> bool:
        active = self.active_signals.get(node_id, [])
        if not active:
            return False
        alive = [s for s in active if s["end"] > current_time]
        self.active_signals[node_id] = alive
        for sig in alive:
            if min_rssi_dbm is None or sig["rssi"] >= min_rssi_dbm:
                return True
        return False

    def register_signal(self, receiver_id: int, signal: dict, current_time: float) -> None:
        active = self.active_signals.setdefault(receiver_id, [])
        active = [s for s in active if s["end"] > current_time]

        collision_occurred = False
        for other in active:
            if other.get("sender") == signal.get("sender"):
                continue
            diff = signal["rssi"] - other["rssi"]
            if diff >= self.capture_threshold_db:
                if not other["captured"] and not other["collided"]:
                    collision_occurred = True
                other["captured"] = True
            elif -diff >= self.capture_threshold_db:
                if not signal["captured"] and not signal["collided"]:
                    collision_occurred = True
                signal["captured"] = True
            else:
                if not signal["collided"] or not other["collided"]:
                    collision_occurred = True
                signal["collided"] = True
                other["collided"] = True

        if collision_occurred:
            self.total_collisions += 1
            self.node_collisions[receiver_id] = self.node_collisions.get(receiver_id, 0) + 1

        active.append(signal)
        self.active_signals[receiver_id] = active
