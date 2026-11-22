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
from .routing import (
    BasicFloodingStrategy,
    ManagedFloodingStrategy,
    MeshDijkstraRoutingStrategy,
    StarRoutingStrategy,
)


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
        i_rx_lna_on: float = 0.0053,
        i_cad: float = 0.0046,
        i_idle: float = 0.0006,
        i_sleep: float = 0.00000016,
        cad_symbols: float = 2.0,
        cad_check_interval_s: float = 0.10,
        sf: int = 9,
        bw: int = 125000,
        cr: int = 1,
        payload_len: int = 20,
        preamble_len: int = 8,
        receiver_sensitivity_dbm: float = -131.0,
        snr_threshold_db: float = -7.5,
        capture_threshold_db: float = 6.0,
        cad_lbt_enabled: bool = True,
        cad_duty_cycling_enabled: bool = True,
        random_backoff_enabled: bool = True,
        duty_cycle_enabled: bool = False,
        duty_cycle_limit: float = 0.01,
        rssi_snr_routing_enabled: bool = True,
        battery_threshold_enabled: bool = True,
        battery_threshold_pct: float = 20.0,
        battery_capacity: float = 10.0,
        duplicate_suppression_enabled: bool = True,
        max_flood_hops: int = 5,
        **extra_kwargs: Any,
    ) -> None:
        self.radio = radio or LoRaRadioProfile(
            v_supply=v_supply,
            tx_currents=tx_currents if tx_currents is not None else {
                22: 0.118,
                20: 0.088,
                17: 0.058,
                14: 0.045,
                10: 0.032,
            },
            current_tx_power=current_tx_power,
            i_rx_lna_on=i_rx_lna_on,
            i_cad=i_cad,
            i_idle=i_idle,
            i_sleep=i_sleep,
            cad_symbols=cad_symbols,
            cad_check_interval_s=cad_check_interval_s,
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
        self.cad_lbt_enabled = cad_lbt_enabled
        self.cad_duty_cycling_enabled = cad_duty_cycling_enabled
        self.random_backoff_enabled = random_backoff_enabled
        self.duty_cycle_enabled = duty_cycle_enabled
        self.duty_cycle_limit = max(0.0001, min(1.0, duty_cycle_limit))
        self.rssi_snr_routing_enabled = rssi_snr_routing_enabled
        self.battery_threshold_enabled = battery_threshold_enabled
        self.battery_threshold_pct = battery_threshold_pct
        self.battery_capacity = battery_capacity
        self.duplicate_suppression_enabled = duplicate_suppression_enabled
        self.max_flood_hops = max_flood_hops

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
        self._rebuild_link_tables()

    def _rebuild_link_tables(self) -> None:
        n = len(self.positions)
        self._base_rssi = np.full((n, n), -200.0, dtype=float)
        self._link_blocked = np.zeros((n, n), dtype=bool)
        self._potential_neighbors: list[list[int]] = [[] for _ in range(n)]

        if n <= 1:
            return

        diff = self.positions[:, None, :] - self.positions[None, :, :]
        dist_matrix = np.maximum(np.linalg.norm(diff, axis=-1), 0.001)

        if self.cfg.link_model == "distance":
            for u in range(n):
                for v in range(u + 1, n):
                    blocked = self._is_blocked(self.positions[u], self.positions[v])
                    self._link_blocked[u, v] = blocked
                    self._link_blocked[v, u] = blocked
                    ok = dist_matrix[u, v] <= self.cfg.distance_radius_km and not blocked
                    rssi = -100.0 if ok else -150.0
                    self._base_rssi[u, v] = rssi
                    self._base_rssi[v, u] = rssi
                    if ok:
                        self._potential_neighbors[u].append(v)
                        self._potential_neighbors[v].append(u)
            return

        l0 = getattr(self.channel, "l0_db", self.cfg.l0_db)
        ple = getattr(self.channel, "path_loss_exp", self.cfg.path_loss_exp)
        obs_loss = getattr(self.channel, "obstacle_extra_loss_db", self.obstacle_extra_loss_db)
        hard_block = getattr(self.channel, "hard_obstacle_block", self.hard_obstacle_block)
        tx_pwr = self.cfg.current_tx_power
        cutoff = min(self.radio.receiver_sensitivity_dbm, self.noise_floor_dbm + self.radio.snr_threshold_db) - (
            3.5 * self.shadow_sigma_db + 2.0
        )

        for u in range(n):
            for v in range(u + 1, n):
                blocked = self._is_blocked(self.positions[u], self.positions[v])
                self._link_blocked[u, v] = blocked
                self._link_blocked[v, u] = blocked
                if hard_block and blocked:
                    continue
                d_km = float(dist_matrix[u, v])
                loss = l0 + 10.0 * ple * math.log10(d_km * 1000.0)
                if blocked:
                    loss += obs_loss
                rssi = tx_pwr - loss
                self._base_rssi[u, v] = rssi
                self._base_rssi[v, u] = rssi
                if rssi >= cutoff:
                    self._potential_neighbors[u].append(v)
                    self._potential_neighbors[v].append(u)

    def _fast_link_eval(self, u: int, v: int) -> tuple[bool, float, float]:
        if self.cfg.link_model == "distance":
            rssi = float(self._base_rssi[u, v])
            ok = rssi >= -110.0
            snr = 10.0 if ok else -20.0
            return ok, rssi, snr

        base = float(self._base_rssi[u, v])
        if base <= -190.0:
            return False, -200.0, -80.0
        shadow = random.gauss(0.0, self.shadow_sigma_db) if self.shadow_sigma_db > 0 else 0.0
        rssi = base - shadow
        snr = rssi - self.noise_floor_dbm
        ok = rssi >= self.radio.receiver_sensitivity_dbm and snr >= self.radio.snr_threshold_db
        return ok, rssi, snr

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

    def _check_duty_cycle(self, node_id: int, toa: float, is_relay: bool):
        if not self.cfg.duty_cycle_enabled:
            return True

        node = self.network.nodes[node_id]
        now = float(self.env.now)
        wait_s = node.next_available_tx_time - now
        if wait_s > 0.0:
            node.metrics.duty_cycle_delays_count += 1
            self.metrics["duty_cycle_delays"] += 1
            if is_relay and wait_s > 2.5:
                self.metrics["duty_cycle_drops"] += 1
                return False
            yield self.env.timeout(min(wait_s, 3.0))

        now_after = float(self.env.now)
        cooldown = toa * ((1.0 - self.cfg.duty_cycle_limit) / max(1e-5, self.cfg.duty_cycle_limit))
        effective_cooldown = min(cooldown * 0.15, 6.0)
        node.next_available_tx_time = max(node.next_available_tx_time, now_after) + effective_cooldown
        return True

    def _perform_cad_lbt(self, sender: int, toa: float, use_cad: bool, use_backoff: bool):
        if not use_cad:
            return True

        t_cad = self.radio.cad_duration
        cad_e = self.cached_cad_e
        effective_sens = max(
            self.radio.receiver_sensitivity_dbm,
            self.noise_floor_dbm + self.radio.snr_threshold_db,
        )
        cad_thresh = effective_sens - self.radio.cad_snr_margin_db

        for attempt in range(12):
            busy_start = self.signal_tracker.is_channel_busy(
                sender, float(self.env.now), min_rssi_dbm=cad_thresh
            )
            yield self.env.timeout(t_cad)
            busy_end = self.signal_tracker.is_channel_busy(
                sender, float(self.env.now), min_rssi_dbm=cad_thresh
            )
            busy = busy_start or busy_end
            self.metrics["energy"][sender] += cad_e
            self.metrics["cad_checks"] += 1
            self.network.nodes[sender].record_cad(cad_e, t_cad, busy=busy)

            if not busy:
                return True

            self.metrics["cad_busy"] += 1
            if use_backoff:
                scale = min(3.0, 1.0 + 0.30 * attempt)
                yield self.env.timeout(random.uniform(0.35 * toa, 1.25 * toa * scale))
            else:
                break
        return True

    def _register_broadcast_in_air(
        self,
        sender: int,
        src: int,
        packet_id: int,
        hop_idx: int,
        toa: float,
    ) -> dict[int, tuple[dict, float, float]]:
        now = float(self.env.now)
        end_time = now + toa
        rx_signals: dict[int, tuple[dict, float, float]] = {}

        for nb in self._potential_neighbors[sender]:
            ok, rssi, snr = self._fast_link_eval(sender, nb)
            if not ok:
                continue
            sig = {
                "id": (src, packet_id, hop_idx, sender, now),
                "sender": sender,
                "src": src,
                "packet_id": packet_id,
                "end": end_time,
                "rssi": rssi,
                "snr": snr,
                "collided": False,
                "captured": False,
            }
            self.signal_tracker.register_signal(nb, sig, now)
            rx_signals[nb] = (sig, rssi, snr)

        return rx_signals

    def transmit_route(self, route: list[int], src: int, packet_id: int):
        tx_e, rx_e = self.cached_tx_e, self.cached_rx_e
        toa = self.cached_toa
        use_cad = self.cfg.cad_lbt_enabled if self.mode != "star" else False
        use_backoff = self.cfg.random_backoff_enabled

        for hop_idx in range(len(route) - 1):
            sender = route[hop_idx]
            receiver = route[hop_idx + 1]
            is_relay = sender != src

            if is_relay and self.cfg.battery_threshold_enabled:
                if self.network.nodes[sender].battery_percent < self.cfg.battery_threshold_pct:
                    return False

            dc_ok = yield self.env.process(self._check_duty_cycle(sender, toa, is_relay))
            if not dc_ok:
                return False

            if is_relay and use_backoff:
                yield self.env.timeout(random.uniform(0.01 * toa, 0.25 * toa))

            yield self.env.process(self._perform_cad_lbt(sender, toa, use_cad, use_backoff))

            self.metrics["energy"][sender] += tx_e
            self.metrics["total_transmissions"] += 1
            if is_relay:
                self.metrics["relay_load"][sender] += 1
                self.network.nodes[sender].record_relay(tx_e, toa)
            else:
                self.network.nodes[sender].record_tx(tx_e, toa)

            if self.cfg.link_model == "distance":
                ok, _, _ = self._fast_link_eval(sender, receiver)
                if not ok:
                    return False
                yield self.env.timeout(toa)
                self.metrics["energy"][receiver] += rx_e
                self.network.nodes[receiver].record_rx(rx_e, toa)
                continue

            rx_signals = self._register_broadcast_in_air(sender, src, packet_id, hop_idx, toa)
            yield self.env.timeout(toa)

            if receiver not in rx_signals:
                return False

            sig, _, _ = rx_signals[receiver]
            self.metrics["energy"][receiver] += rx_e
            self.network.nodes[receiver].record_rx(rx_e, toa)
            if sig["collided"] or sig["captured"]:
                self.network.nodes[receiver].metrics.collisions_count += 1
                self.metrics["collisions"] += 1
                return False
        return True

    def transmit_flooding(self, src: int, packet_id: int, is_managed: bool):
        cad_e = self.cached_cad_e
        t_cad = self.radio.cad_duration
        t_sym = self.radio.symbol_time

        force_baseline = self.mode == "basic_flooding"
        use_cad_lbt = False if force_baseline else self.cfg.cad_lbt_enabled
        use_cad_duty = False if force_baseline else self.cfg.cad_duty_cycling_enabled
        use_backoff = False if force_baseline else self.cfg.random_backoff_enabled
        use_rssi_snr = False if (force_baseline or not is_managed) else self.cfg.rssi_snr_routing_enabled
        use_battery = False if force_baseline else self.cfg.battery_threshold_enabled
        use_dup_supp = False if (force_baseline or not is_managed) else self.cfg.duplicate_suppression_enabled

        if use_cad_duty:
            wor_pre = self.radio.wor_preamble_len
            toa = self.radio.calculate_toa(preamble_len=wor_pre)
            tx_e = self.radio.calculate_tx_energy(
                duration_s=toa,
                tx_power_dbm=self.cfg.current_tx_power,
                unit=self.cfg.unit_mode,
            )
            payload_t = self.radio.calculate_payload_symbols() * t_sym
            half_pre_t = 0.5 * (wor_pre + 4.25) * t_sym
            rx_active_t = half_pre_t + payload_t
            rx_e = self.radio.calculate_rx_energy(duration_s=rx_active_t, unit=self.cfg.unit_mode)
            dup_hdr_t = half_pre_t + 12.0 * t_sym
            dup_hdr_e = self.radio.calculate_rx_energy(duration_s=dup_hdr_t, unit=self.cfg.unit_mode)
        else:
            toa = self.cached_toa
            tx_e, rx_e = self.cached_tx_e, self.cached_rx_e
            rx_active_t = toa
            dup_hdr_t = 0.5 * toa
            dup_hdr_e = 0.5 * rx_e

        state = {
            "delivered": False,
            "delivery_time": None,
            "best_relayed_rank": float(self.network.nodes[src].gateway_rank),
            "transmitted_nodes": set(),
            "scheduled_nodes": {src},
            "active_branches": 0,
        }
        done_event = self.env.event()

        def _flood_branch(sender: int, hop_idx: int, wait_delay: float, parent_rank: float):
            try:
                is_relay = sender != src
                if wait_delay > 0.0:
                    yield self.env.timeout(wait_delay)

                if is_relay:
                    if use_dup_supp and (
                        state["delivered"]
                        or state["best_relayed_rank"] <= self.network.nodes[sender].gateway_rank + 0.05
                    ):
                        self.metrics["suppressed_relays"] += 1
                        self.network.nodes[sender].metrics.suppressed_relays_count += 1
                        return

                    if use_battery and self.network.nodes[sender].battery_percent < self.cfg.battery_threshold_pct:
                        return

                dc_ok = yield self.env.process(self._check_duty_cycle(sender, toa, is_relay))
                if not dc_ok:
                    return

                cad_ok = yield self.env.process(self._perform_cad_lbt(sender, toa, use_cad_lbt, use_backoff))
                if not cad_ok:
                    return

                if is_relay and use_dup_supp and (
                    state["delivered"]
                    or state["best_relayed_rank"] <= self.network.nodes[sender].gateway_rank + 0.05
                ):
                    self.metrics["suppressed_relays"] += 1
                    self.network.nodes[sender].metrics.suppressed_relays_count += 1
                    return

                state["transmitted_nodes"].add(sender)
                sender_rank = float(self.network.nodes[sender].gateway_rank)
                if sender_rank < state["best_relayed_rank"]:
                    state["best_relayed_rank"] = sender_rank

                self.metrics["energy"][sender] += tx_e
                self.metrics["total_transmissions"] += 1
                if is_relay:
                    self.metrics["relay_load"][sender] += 1
                    self.network.nodes[sender].record_relay(tx_e, toa)
                    if state["delivered"]:
                        self.metrics["redundant_relays"] += 1
                else:
                    self.network.nodes[sender].record_tx(tx_e, toa)

                rx_signals = self._register_broadcast_in_air(sender, src, packet_id, hop_idx, toa)
                yield self.env.timeout(toa)

                forward_candidates: list[tuple[float, int, float, float]] = []
                tx_collided = False

                for nb, (sig, rssi, snr) in rx_signals.items():
                    if nb == 0:
                        if sig["collided"] or sig["captured"]:
                            self.network.nodes[0].metrics.collisions_count += 1
                            tx_collided = True
                        else:
                            if not state["delivered"]:
                                state["delivered"] = True
                                state["delivery_time"] = float(self.env.now)
                        continue

                    nb_node = self.network.nodes[nb]
                    if sig["collided"] or sig["captured"]:
                        if nb not in state["scheduled_nodes"]:
                            nb_rank_check = float(nb_node.gateway_rank)
                            if not use_rssi_snr or (np.isfinite(nb_rank_check) and nb_rank_check < sender_rank - 0.05):
                                nb_node.metrics.collisions_count += 1
                                tx_collided = True
                        if use_cad_duty:
                            self.metrics["energy"][nb] += cad_e + rx_e
                            nb_node.record_cad(cad_e, t_cad, busy=True)
                            self.metrics["cad_checks"] += 1
                            self.metrics["cad_busy"] += 1
                        else:
                            self.metrics["energy"][nb] += rx_e
                        nb_node.record_rx(rx_e, rx_active_t)
                        continue

                    if nb in state["scheduled_nodes"]:
                        if use_cad_duty:
                            self.metrics["energy"][nb] += cad_e + dup_hdr_e
                            nb_node.record_cad(cad_e, t_cad, busy=True)
                            nb_node.record_rx(dup_hdr_e, dup_hdr_t)
                            self.metrics["cad_checks"] += 1
                            self.metrics["cad_busy"] += 1
                        else:
                            self.metrics["energy"][nb] += dup_hdr_e
                            nb_node.record_rx(dup_hdr_e, dup_hdr_t)
                        if sender_rank < state["best_relayed_rank"]:
                            state["best_relayed_rank"] = sender_rank
                        continue

                    if use_cad_duty:
                        self.metrics["energy"][nb] += cad_e + rx_e
                        nb_node.record_cad(cad_e, t_cad, busy=True)
                        self.metrics["cad_checks"] += 1
                        self.metrics["cad_busy"] += 1
                    else:
                        self.metrics["energy"][nb] += rx_e
                    nb_node.record_rx(rx_e, rx_active_t)

                    if hop_idx + 1 >= self.cfg.max_flood_hops:
                        continue

                    if use_battery and nb_node.battery_percent < self.cfg.battery_threshold_pct:
                        continue

                    nb_rank = float(nb_node.gateway_rank)
                    if use_rssi_snr:
                        if not np.isfinite(nb_rank) or nb_rank >= sender_rank - 0.05:
                            continue

                    forward_candidates.append((nb_rank, nb, rssi, snr))

                if tx_collided:
                    self.metrics["collisions"] += 1

                if use_dup_supp and state["delivered"]:
                    return

                forward_candidates.sort(key=lambda item: (item[0], -item[3]))
                if use_rssi_snr:
                    forward_candidates = forward_candidates[:2]

                for rank_order, (nb_rank, nb, rssi, snr) in enumerate(forward_candidates):
                    if nb in state["scheduled_nodes"]:
                        continue
                    state["scheduled_nodes"].add(nb)

                    if use_backoff:
                        snr_factor = max(0.0, min(1.0, (15.0 - snr) / 25.0))
                        if rank_order == 0:
                            delay = snr_factor * (0.12 * toa) + random.uniform(0.01 * toa, 0.15 * toa)
                        else:
                            delay = (
                                rank_order * (toa * 1.25)
                                + snr_factor * (0.25 * toa)
                                + random.uniform(0.10 * toa, 0.45 * toa)
                            )
                    else:
                        delay = random.uniform(0.002, 0.018)

                    state["active_branches"] += 1
                    self.env.process(_flood_branch(nb, hop_idx + 1, delay, sender_rank))
            finally:
                state["active_branches"] -= 1
                if state["active_branches"] <= 0 and not done_event.triggered:
                    done_event.succeed()

        state["active_branches"] = 1
        init_jitter = random.uniform(0.0, 0.35 * toa) if (is_managed and use_backoff) else 0.0
        self.env.process(_flood_branch(src, 0, init_jitter, float(self.network.nodes[src].gateway_rank)))
        yield done_event
        return bool(state["delivered"])

    def node_process(self, node_id: int):
        is_flooding = getattr(self.network.routing, "is_flooding", False)
        is_managed = self.network.routing.name == "managed_flooding"

        for packet_id in range(self.cfg.packets_per_node):
            yield self.env.timeout(random.uniform(0.2 * self.packet_interval_s, self.packet_interval_s))
            delivered = False
            start = self.env.now
            attempts = 0
            if is_flooding:
                max_tries = 2 if is_managed else 1
            else:
                max_tries = self.cfg.max_retries + 1

            while attempts < max_tries and not delivered:
                attempts += 1
                route = self.get_route(node_id)
                if route is None and not is_flooding:
                    break
                if is_flooding:
                    delivered = yield self.env.process(
                        self.transmit_flooding(node_id, packet_id * 10 + attempts, is_managed=is_managed)
                    )
                else:
                    delivered = yield self.env.process(self.transmit_route(route, node_id, packet_id))
                if not delivered and attempts < max_tries:
                    backoff_retry = (
                        random.uniform(1.2, 3.5) if self.cfg.random_backoff_enabled else 0.1
                    )
                    yield self.env.timeout(backoff_retry)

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
            self._rebuild_link_tables()
            self._capture_snapshot("mobility")

    def _finalize_background_energy(self, sim_duration: float) -> None:
        n_nodes = len(self.network.nodes)
        t_cad = self.radio.cad_duration
        t_check = max(0.05, self.radio.cad_check_interval_s)
        is_star = self.mode == "star"
        use_cad_duty = self.cfg.cad_duty_cycling_enabled and (self.mode != "basic_flooding")

        for i in range(1, n_nodes):
            node = self.network.nodes[i]
            active_t = node.metrics.tx_time + node.metrics.rx_time + node.metrics.cad_time
            remaining_t = max(0.0, sim_duration - active_t)

            if is_star:
                sleep_e = self.radio.calculate_sleep_energy(remaining_t, unit=self.cfg.unit_mode)
                node.record_sleep_idle(sleep_e, remaining_t)
                self.metrics["energy"][i] += sleep_e
            elif use_cad_duty:
                n_checks = remaining_t / t_check
                periodic_cad_t = min(remaining_t, n_checks * t_cad)
                sleep_t = max(0.0, remaining_t - periodic_cad_t)
                cad_bg_e = self.radio.calculate_cad_energy(periodic_cad_t, unit=self.cfg.unit_mode)
                sleep_e = self.radio.calculate_sleep_energy(sleep_t, unit=self.cfg.unit_mode)
                node.metrics.cad_time += periodic_cad_t
                node.metrics.cad_checks_count += int(n_checks)
                node.record_sleep_idle(sleep_e, sleep_t)
                self.metrics["cad_checks"] += int(n_checks)
                self.metrics["energy"][i] += cad_bg_e + sleep_e
            else:
                listen_t = remaining_t
                rx_bg_e = self.radio.calculate_rx_energy(listen_t, unit=self.cfg.unit_mode)
                node.record_rx(rx_bg_e, listen_t)
                self.metrics["energy"][i] += rx_bg_e

    def _resolve_routing_strategy(self, mode: str):
        if mode == "star":
            return StarRoutingStrategy()
        if mode == "basic_flooding" or (mode == "mesh" and self.cfg.routing_model == "basic_flooding"):
            return BasicFloodingStrategy(max_hops=self.cfg.max_flood_hops)
        if mode == "managed_flooding" or (mode == "mesh" and self.cfg.routing_model == "managed_flooding"):
            return ManagedFloodingStrategy(
                max_hops=self.cfg.max_flood_hops,
                rssi_snr_enabled=self.cfg.rssi_snr_routing_enabled,
                battery_threshold_enabled=self.cfg.battery_threshold_enabled,
                battery_threshold_pct=self.cfg.battery_threshold_pct,
            )
        return MeshDijkstraRoutingStrategy(
            metric=self.cfg.routing_model,
            field_size=self.cfg.field_size,
        )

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
        self.cached_cad_e = self.radio.calculate_cad_energy(unit=self.cfg.unit_mode)

        routing = self._resolve_routing_strategy(mode)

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
            self.network.nodes[i].battery_capacity = self.cfg.battery_capacity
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
            "collisions": 0,
            "total_transmissions": 0,
            "redundant_relays": 0,
            "suppressed_relays": 0,
            "cad_checks": 0,
            "cad_busy": 0,
            "duty_cycle_delays": 0,
            "duty_cycle_drops": 0,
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
        actual_horizon = max(10.0, sim_horizon)
        self.env.run(until=actual_horizon)
        self._finalize_background_energy(actual_horizon)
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
            "collisions": int(self.metrics["collisions"]),
            "total_transmissions": int(self.metrics["total_transmissions"]),
            "redundant_relays": int(self.metrics["redundant_relays"]),
            "suppressed_relays": int(self.metrics["suppressed_relays"]),
            "cad_checks": int(self.metrics["cad_checks"]),
            "cad_busy": int(self.metrics["cad_busy"]),
            "duty_cycle_delays": int(self.metrics["duty_cycle_delays"]),
            "duty_cycle_drops": int(self.metrics["duty_cycle_drops"]),
            "battery_pct": np.array([n.battery_percent for n in self.network.nodes], dtype=float),
        }

        if self.observers:
            for obs in self.observers:
                obs.on_simulation_end(results)

        return results
