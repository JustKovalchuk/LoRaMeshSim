from dataclasses import dataclass, field
import math
import random
from typing import Any, Callable, Optional, Sequence, Union
import numpy as np
import simpy

from .adapters.base import NetworkSnapshot, VisualAdapter
from .channel import (
    DistanceRadiusChannelModel,
    EnvironmentScenario,
    LogDistanceChannelModel,
    PropagationModel,
    ScenarioType,
    SignalTracker,
)
from .geometry import Point2D, Scene
from .network import LoRaNetwork
from .node import GatewayNode
from .phy import LoRaRadioProfile
from .routing import MeshDijkstraRoutingStrategy, StarRoutingStrategy


class SimulationConfig:
    def __init__(
        self,
        radio: Optional[LoRaRadioProfile] = None,
        l0_db: float = 40.0,
        path_loss_exp: float = 2.8,
        distance_radius_km: float = 2.0,
        link_model: str = "realistic",
        routing_model: str = "balanced",
        packet_interval_s: float = 60.0,
        packets_per_node: int = 30,
        max_retries: int = 2,
        mobility_speed: float = 0.004,
        mobility_step_s: float = 3.0,
        routing_update_s: float = 3.0,
        field_size: float = 6.0,
        unit_mode: str = "Joules",
        mobility_enabled: bool = False,
        v_supply: float = 3.3,
        tx_currents: Optional[dict[int, float]] = None,
        current_tx_power: int = 17,
        i_rx_lna_on: float = 0.0115,
        sf: int = 9,
        bw: int = 125000,
        cr: int = 1,
        payload_len: int = 20,
        preamble_len: int = 8,
        receiver_sensitivity_dbm: float = -137.0,
        snr_threshold_db: float = -7.5,
        capture_threshold_db: float = 6.0,
        **extra_kwargs: Any,
    ) -> None:
        self.radio = radio or LoRaRadioProfile(
            v_supply=v_supply,
            tx_currents=tx_currents if tx_currents is not None else {20: 0.120, 17: 0.087, 13: 0.029, 7: 0.020},
            current_tx_power=current_tx_power,
            i_rx_lna_on=i_rx_lna_on,
            sf=sf,
            bw=bw,
            cr=cr,
            payload_len=payload_len,
            preamble_len=preamble_len,
            receiver_sensitivity_dbm=receiver_sensitivity_dbm,
            snr_threshold_db=snr_threshold_db,
            capture_threshold_db=capture_threshold_db,
        )
        self.l0_db = l0_db
        self.path_loss_exp = path_loss_exp
        self.distance_radius_km = distance_radius_km
        self.link_model = link_model
        self.routing_model = routing_model
        self.packet_interval_s = packet_interval_s
        self.packets_per_node = packets_per_node
        self.max_retries = max_retries
        self.mobility_speed = mobility_speed
        self.mobility_step_s = mobility_step_s
        self.routing_update_s = routing_update_s
        self.field_size = field_size
        self.unit_mode = unit_mode
        self.mobility_enabled = mobility_enabled

    @property
    def sf(self) -> int:
        return self.radio.sf

    @sf.setter
    def sf(self, value: int) -> None:
        self.radio.sf = value

    @property
    def bw(self) -> int:
        return self.radio.bw

    @bw.setter
    def bw(self, value: int) -> None:
        self.radio.bw = value

    @property
    def cr(self) -> int:
        return self.radio.cr

    @cr.setter
    def cr(self, value: int) -> None:
        self.radio.cr = value

    @property
    def current_tx_power(self) -> int:
        return self.radio.current_tx_power

    @current_tx_power.setter
    def current_tx_power(self, value: int) -> None:
        self.radio.current_tx_power = value

    @property
    def receiver_sensitivity_dbm(self) -> float:
        return self.radio.receiver_sensitivity_dbm

    @receiver_sensitivity_dbm.setter
    def receiver_sensitivity_dbm(self, value: float) -> None:
        self.radio.receiver_sensitivity_dbm = value

    @property
    def v_supply(self) -> float:
        return self.radio.v_supply

    @v_supply.setter
    def v_supply(self, value: float) -> None:
        self.radio.v_supply = value

    @property
    def tx_currents(self) -> dict[int, float]:
        return self.radio.tx_currents

    @tx_currents.setter
    def tx_currents(self, value: dict[int, float]) -> None:
        self.radio.tx_currents = value

    @property
    def i_rx_lna_on(self) -> float:
        return self.radio.i_rx_lna_on

    @i_rx_lna_on.setter
    def i_rx_lna_on(self, value: float) -> None:
        self.radio.i_rx_lna_on = value

    @property
    def payload_len(self) -> int:
        return self.radio.payload_len

    @payload_len.setter
    def payload_len(self, value: int) -> None:
        self.radio.payload_len = value

    @property
    def preamble_len(self) -> int:
        return self.radio.preamble_len

    @preamble_len.setter
    def preamble_len(self, value: int) -> None:
        self.radio.preamble_len = value

    @property
    def snr_threshold_db(self) -> float:
        return self.radio.snr_threshold_db

    @snr_threshold_db.setter
    def snr_threshold_db(self, value: float) -> None:
        self.radio.snr_threshold_db = value

    @property
    def capture_threshold_db(self) -> float:
        return self.radio.capture_threshold_db

    @capture_threshold_db.setter
    def capture_threshold_db(self, value: float) -> None:
        self.radio.capture_threshold_db = value

    def to_radio_profile(self) -> LoRaRadioProfile:
        return self.radio


class LoRaSimulationEngine:
    def __init__(
        self,
        config: SimulationConfig,
        gateway_pos: Union[Point2D, np.ndarray, Sequence[float]],
        nodes: Union[np.ndarray, Sequence[Any]],
        scene: Optional[Scene] = None,
        is_blocked_cb: Optional[Callable[[Any, Any], bool]] = None,
        is_point_in_obstacle_cb: Optional[Callable[[float, float], bool]] = None,
    ) -> None:
        self.cfg = config
        self.radio = self.cfg.to_radio_profile()

        if isinstance(gateway_pos, Point2D):
            self.gateway_pos = gateway_pos.as_numpy()
        else:
            self.gateway_pos = np.array(gateway_pos, dtype=float)

        if len(nodes) > 0 and isinstance(nodes[0], Point2D):
            self.nodes = np.array([p.as_numpy() for p in nodes], dtype=float)
        else:
            self.nodes = np.array(nodes, dtype=float)

        if scene is not None:
            self.scene = scene
        elif is_blocked_cb is not None and hasattr(is_blocked_cb, "__self__") and hasattr(is_blocked_cb.__self__, "scene"):
            self.scene = is_blocked_cb.__self__.scene
        else:
            self.scene = Scene(
                field_size=self.cfg.field_size,
                gateway_pos=Point2D.from_numpy(self.gateway_pos),
            )

        self.is_blocked_cb = is_blocked_cb
        self.is_point_in_obstacle_cb = is_point_in_obstacle_cb
        self.is_blocked = self._is_blocked
        self.is_point_in_obstacle = self._is_point_in_obstacle
        self._cached_obstacles = [
            {"x": o[0], "y": o[1], "w": o[2], "h": o[3]}
            for o in self.scene.get_obstacles_as_tuples()
        ]

        self.base_packet_interval_s = max(0.1, self.cfg.packet_interval_s)
        self.packet_interval_s = self.base_packet_interval_s
        self.signal_tracker = SignalTracker(self.cfg.capture_threshold_db)
        self.observers: list[VisualAdapter] = []

        self.trace: list[NetworkSnapshot] = []
        self.trace_limit = 0
        self.cached_toa = self.calculate_toa()
        self.cached_tx_e, self.cached_rx_e = self.energy_units()

        self.apply_scenario(ScenarioType.IDEAL)

    def add_observer(self, observer: VisualAdapter) -> None:
        self.observers.append(observer)

    def _is_blocked(self, p1: Any, p2: Any) -> bool:
        if self.is_blocked_cb is not None:
            return self.is_blocked_cb(p1, p2)
        pt1 = p1 if isinstance(p1, Point2D) else Point2D.from_numpy(p1)
        pt2 = p2 if isinstance(p2, Point2D) else Point2D.from_numpy(p2)
        return self.scene.is_blocked(pt1, pt2)

    def _is_point_in_obstacle(self, x: float, y: float) -> bool:
        if self.is_point_in_obstacle_cb is not None:
            return self.is_point_in_obstacle_cb(x, y)
        return self.scene.is_point_in_obstacle(x, y)

    def _capture_snapshot(self, event_name: str, details: Optional[dict] = None) -> None:
        if self.trace_limit <= 0 and not self.observers:
            return

        copy_arrays = event_name in ("start", "mobility", "end")
        snap = NetworkSnapshot.create(
            time=float(self.env.now),
            event=event_name,
            positions=self.positions,
            parent=self.parent,
            direct_links=self.direct_links,
            details=details or {},
            obstacles=self._cached_obstacles,
            success_packets=int(self.metrics["success_packets"]),
            total_packets=int(self.metrics["total_packets"]),
            copy_arrays=copy_arrays,
        )

        if self.trace_limit > 0 and len(self.trace) < self.trace_limit:
            self.trace.append(snap)

        for obs in self.observers:
            obs.on_frame(snap)

    def calculate_toa(self, crc_enabled: bool = True, implicit_header: bool = False) -> float:
        return self.radio.calculate_toa(crc_enabled=crc_enabled, implicit_header=implicit_header)

    def apply_scenario(self, scenario_name: Union[str, ScenarioType]) -> None:
        self.scenario = EnvironmentScenario.create(scenario_name)
        self.noise_floor_dbm = self.scenario.noise_floor_dbm
        self.shadow_sigma_db = self.scenario.shadow_sigma_db
        self.obstacle_extra_loss_db = self.scenario.obstacle_extra_loss_db
        self.hard_obstacle_block = self.scenario.hard_obstacle_block
        self.packet_interval_s = self.base_packet_interval_s * self.scenario.interval_multiplier
        if self.scenario.name == ScenarioType.DENSE.value:
            self.packet_interval_s = max(0.8, self.packet_interval_s)

        if self.cfg.link_model == "distance":
            self.channel: PropagationModel = DistanceRadiusChannelModel(self.cfg.distance_radius_km)
        else:
            channel_model = LogDistanceChannelModel(
                l0_db=self.cfg.l0_db,
                path_loss_exp=self.cfg.path_loss_exp,
            )
            self.scenario.apply_to_model(channel_model)
            self.channel = channel_model

    def compute_rssi_snr(self, p_tx: np.ndarray, p_rx: np.ndarray) -> tuple[float, float]:
        pt1 = Point2D.from_numpy(p_tx)
        pt2 = Point2D.from_numpy(p_rx)
        return self.channel.compute_rssi_snr(pt1, pt2, self.cfg.current_tx_power, self.scene)

    def link_ok(self, p_tx: np.ndarray, p_rx: np.ndarray) -> tuple[bool, float]:
        pt1 = Point2D.from_numpy(p_tx)
        pt2 = Point2D.from_numpy(p_rx)
        return self.channel.is_link_ok(pt1, pt2, self.radio, self.scene)

    def build_mesh_parent(self, positions: np.ndarray) -> np.ndarray:
        return self.network.parents

    def update_topology(self) -> None:
        self.parent, self.direct_links = self.network.update_topology()
        self.positions = self.network.get_positions_matrix()

    def sample_velocities(self, n_nodes: int) -> np.ndarray:
        velocities = np.zeros((n_nodes, 2), dtype=float)
        for i in range(1, n_nodes):
            ang = random.uniform(0.0, 2.0 * math.pi)
            speed = self.cfg.mobility_speed
            velocities[i] = np.array([math.cos(ang) * speed, math.sin(ang) * speed])
        return velocities

    def energy_units(self) -> tuple[float, float]:
        t_packet = self.calculate_toa()
        tx_e = self.radio.calculate_tx_energy(
            duration_s=t_packet,
            tx_power_dbm=self.cfg.current_tx_power,
            unit=self.cfg.unit_mode,
        )
        rx_e = self.radio.calculate_rx_energy(
            duration_s=t_packet,
            unit=self.cfg.unit_mode,
        )
        return tx_e, rx_e

    def get_route(self, src: int) -> Optional[list[int]]:
        return self.network.get_route(src)

    def transmit_route(self, route: list[int], src: int, packet_id: int):
        tx_e, rx_e = self.cached_tx_e, self.cached_rx_e
        toa = self.cached_toa

        for hop_idx in range(len(route) - 1):
            sender = route[hop_idx]
            receiver = route[hop_idx + 1]
            ok, rssi = self.link_ok(self.positions[sender], self.positions[receiver])
            self.metrics["energy"][sender] += tx_e
            if sender != src:
                self.metrics["relay_load"][sender] += 1
                self.network.nodes[sender].record_relay(tx_e)
            else:
                self.network.nodes[sender].record_tx(tx_e)

            if not ok:
                return False

            if self.cfg.link_model == "distance":
                yield self.env.timeout(toa)
                self.metrics["energy"][receiver] += rx_e
                self.network.nodes[receiver].record_rx(rx_e)
                continue

            signal = {
                "id": (src, packet_id, hop_idx, self.env.now),
                "end": self.env.now + toa,
                "rssi": rssi,
                "collided": False,
                "captured": False,
            }
            self.signal_tracker.register_signal(receiver, signal, self.env.now)
            yield self.env.timeout(toa)
            self.metrics["energy"][receiver] += rx_e
            self.network.nodes[receiver].record_rx(rx_e)
            if signal["collided"] or signal["captured"]:
                return False
        return True

    def node_process(self, node_id: int):
        for packet_id in range(self.cfg.packets_per_node):
            yield self.env.timeout(random.uniform(0.0, self.packet_interval_s))
            delivered = False
            start = self.env.now
            attempts = 0
            while attempts < self.cfg.max_retries + 1 and not delivered:
                attempts += 1
                route = self.get_route(node_id)
                if route is None:
                    break
                delivered = yield self.env.process(self.transmit_route(route, node_id, packet_id))
                if not delivered:
                    yield self.env.timeout(0.1)

            self.metrics["total_packets"] += 1
            self.metrics["retry_hist"].append(attempts - 1)
            delay = self.env.now - start
            if delivered:
                self.metrics["success_packets"] += 1
                self.metrics["delays"].append(delay)

            self.network.nodes[node_id].record_packet(delivered, delay if delivered else None, attempts)

            self._capture_snapshot(
                "packet",
                {
                    "node_id": int(node_id),
                    "packet_id": int(packet_id),
                    "delivered": bool(delivered),
                    "attempts": int(attempts),
                    "delay_s": float(delay),
                    "mode": self.mode,
                },
            )

    def mobility_process(self):
        while True:
            dt = self.cfg.mobility_step_s
            yield self.env.timeout(dt)
            self.network.step_mobility(dt)
            self.parent = self.network.parents
            self.direct_links = self.network.direct_links
            self.positions = self.network.get_positions_matrix()
            self._capture_snapshot("mobility")

    def simulate(
        self,
        mode: str,
        scenario_name: Union[str, ScenarioType],
        collect_trace: bool = False,
        max_trace_steps: int = 500,
        velocities: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        self.apply_scenario(scenario_name)
        self.mode = mode
        self.env = simpy.Environment()
        self.signal_tracker.clear()
        self.trace = []
        self.trace_limit = max_trace_steps if collect_trace else 0

        self.cached_toa = self.calculate_toa()
        self.cached_tx_e, self.cached_rx_e = self.energy_units()

        routing = (
            StarRoutingStrategy()
            if mode == "star"
            else MeshDijkstraRoutingStrategy(
                metric=self.cfg.routing_model,
                field_size=self.cfg.field_size,
            )
        )

        gw = GatewayNode(0, Point2D.from_numpy(self.gateway_pos), radio=self.radio)
        self.network = LoRaNetwork(
            scene=self.scene,
            channel=self.channel,
            routing=routing,
            gateway=gw,
        )
        self.network.populate_nodes(self.nodes)

        n_nodes = len(self.network.nodes)
        if velocities is not None:
            self.velocities = np.array(velocities, dtype=float).copy()
        else:
            self.velocities = self.sample_velocities(n_nodes)

        for i in range(1, n_nodes):
            self.network.nodes[i].velocity = Point2D(float(self.velocities[i, 0]), float(self.velocities[i, 1]))
            if self.cfg.mobility_enabled:
                self.network.nodes[i].set_random_velocity(self.cfg.mobility_speed)

        self.update_topology()
        self.metrics = {
            "total_packets": 0,
            "success_packets": 0,
            "delays": [],
            "retry_hist": [],
            "energy": np.zeros(n_nodes),
            "relay_load": np.zeros(n_nodes),
        }

        if self.observers:
            initial_info = {
                "mode": mode,
                "scenario": self.scenario.name,
                "n_nodes": n_nodes,
                "field_size": self.cfg.field_size,
            }
            for obs in self.observers:
                obs.on_simulation_start(initial_info)

        self._capture_snapshot("start")

        if self.cfg.mobility_enabled:
            self.env.process(self.mobility_process())
        for node_id in range(1, n_nodes):
            self.env.process(self.node_process(node_id))

        sim_horizon = self.cfg.packets_per_node * self.packet_interval_s + 15.0
        self.env.run(until=max(10.0, sim_horizon))
        self.update_topology()
        self._capture_snapshot("end")

        connected = self.network.get_connected_count()
        pdr = (self.metrics["success_packets"] / max(1, self.metrics["total_packets"])) * 100.0
        avg_delay = float(np.mean(self.metrics["delays"])) if self.metrics["delays"] else 0.0
        avg_retry = float(np.mean(self.metrics["retry_hist"])) if self.metrics["retry_hist"] else 0.0

        results = {
            "pdr": pdr,
            "avg_delay": avg_delay,
            "avg_retry": avg_retry,
            "energy": self.metrics["energy"],
            "relay_load": self.metrics["relay_load"],
            "connected_nodes": connected,
            "parent": self.parent.copy(),
            "positions": self.positions.copy(),
            "direct_links": self.direct_links.copy(),
            "trace": self.trace,
        }

        if self.observers:
            for obs in self.observers:
                obs.on_simulation_end(results)

        return results
