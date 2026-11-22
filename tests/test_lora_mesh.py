import unittest
import numpy as np

from lora_mesh import (
    DeviceNode,
    EnvironmentScenario,
    GatewayNode,
    Geometry,
    LoRaNetwork,
    LoRaRadioProfile,
    LoRaSimulationEngine,
    LogDistanceChannelModel,
    Obstacle,
    ObstacleType,
    Point2D,
    ScenarioType,
    Scene,
    SimulationConfig,
)
from lora_mesh.adapters import NetworkSnapshot, WebVisualAdapter
from scene_builder import SceneBuilder, SceneConfig


class TestLoRaMeshOOP(unittest.TestCase):
    def test_phy_toa_and_energy(self) -> None:
        phy = LoRaRadioProfile(sf=9, bw=125000, cr=1, payload_len=20, preamble_len=8)
        toa = phy.calculate_toa()
        self.assertGreater(toa, 0.05)
        self.assertLess(toa, 0.3)

        e_joules = phy.calculate_tx_energy(unit="Joules")
        self.assertGreater(e_joules, 0.0)

        e_mah = phy.calculate_tx_energy(unit="mAh")
        self.assertGreater(e_mah, 0.0)

    def test_geometry_and_scene(self) -> None:
        p1 = Point2D(0.0, 0.0)
        p2 = Point2D(3.0, 4.0)
        self.assertAlmostEqual(p1.distance_to(p2), 5.0)

        scene = Scene(field_size=6.0, gateway_pos=p1)
        obs = Obstacle(-1.0, -1.0, 2.0, 2.0)
        scene.add_obstacle(obs)

        self.assertTrue(scene.is_point_in_obstacle(Point2D(0.0, 0.0)))
        self.assertTrue(scene.is_point_in_obstacle(0.0, 0.0))
        self.assertFalse(scene.is_point_in_obstacle(Point2D(2.0, 2.0)))
        self.assertTrue(scene.is_blocked(Point2D(-2.0, 0.0), Point2D(2.0, 0.0)))
        self.assertTrue(scene.is_blocked((-2.0, 0.0), (2.0, 0.0)))
        self.assertFalse(scene.is_blocked(Point2D(-2.0, 3.0), Point2D(2.0, 3.0)))

        generated = scene.generate_obstacles(3, ObstacleType.BUILDINGS)
        self.assertEqual(len(generated), 3)

    def test_scene_builder_facade(self) -> None:
        sb = SceneBuilder(np.array([0.0, 0.0]))
        cfg = SceneConfig(field_size=6.0, obstacles_count=2, nodes_count=5, obstacle_type="walls")
        self.assertEqual(cfg.obstacle_type, "walls")
        self.assertEqual(cfg.type, "walls")

        cfg_type = SceneConfig(field_size=6.0, obstacles_count=2, nodes_count=5, type="walls")
        self.assertEqual(cfg_type.obstacle_type, "walls")

        obstacles = sb.generate_obstacles(cfg)
        self.assertEqual(len(obstacles), 2)
        nodes = sb.generate_nodes(cfg)
        self.assertEqual(len(nodes), 5)
        self.assertIsInstance(nodes, np.ndarray)

    def test_scenario_presets_and_enum(self) -> None:
        scen_ideal = EnvironmentScenario.create(ScenarioType.IDEAL)
        self.assertEqual(scen_ideal.name, "ideal")

        scen_str = EnvironmentScenario.create("dense")
        self.assertEqual(scen_str.name, "dense")
        self.assertEqual(scen_str.interval_multiplier, 0.6)

    def test_channel_propagation(self) -> None:
        scene = Scene(field_size=6.0)
        channel = LogDistanceChannelModel(noise_floor_dbm=-120.0)
        tx = Point2D(0.0, 0.0)
        rx = Point2D(0.5, 0.0)

        rssi, snr = channel.compute_rssi_snr(tx, rx, 17.0, scene)
        self.assertGreater(rssi, -120.0)
        self.assertGreater(snr, 0.0)

        radio = LoRaRadioProfile()
        ok, _ = channel.is_link_ok(tx, rx, radio, scene)
        self.assertTrue(ok)

    def test_nodes_and_network(self) -> None:
        gw = GatewayNode(0, Point2D(0.0, 0.0))
        d1 = DeviceNode(1, Point2D(1.0, 0.0))
        d2 = DeviceNode(2, Point2D(2.0, 0.0))

        net = LoRaNetwork(gateway=gw)
        net.add_device(d1)
        net.add_device(d2)

        parents, direct = net.update_topology()
        self.assertEqual(len(parents), 3)
        self.assertEqual(len(direct), 3)

        route = net.get_route(2)
        self.assertIsNotNone(route)
        self.assertEqual(route[-1], 0)

        state = net.export_state_dict()
        self.assertIn("gateway", state)
        self.assertIn("nodes", state)
        self.assertEqual(len(state["nodes"]), 2)

    def test_simulation_engine_and_adapters(self) -> None:
        cfg = SimulationConfig(
            field_size=4.0,
            packets_per_node=3,
            packet_interval_s=1.0,
            mobility_enabled=False,
        )
        gw = [0.0, 0.0]
        nodes = [[0.5, 0.0], [1.0, 0.0]]

        engine = LoRaSimulationEngine(
            config=cfg,
            gateway_pos=gw,
            nodes=nodes,
        )

        web_adapter = WebVisualAdapter()
        engine.add_observer(web_adapter)

        res = engine.simulate(mode="mesh", scenario_name=ScenarioType.IDEAL, collect_trace=True, max_trace_steps=50)
        self.assertIn("pdr", res)
        self.assertIn("trace", res)
        self.assertGreater(len(web_adapter.snapshots), 0)

        trace_dict = web_adapter.get_trace_dict()
        self.assertIn("frames", trace_dict)
        self.assertGreater(len(trace_dict["frames"]), 0)

        first_snap = res["trace"][0]
        self.assertIsInstance(first_snap, NetworkSnapshot)
        self.assertEqual(first_snap["event"], "start")
        self.assertIsNotNone(first_snap.get("positions"))

        # Verify node domain metrics were updated
        self.assertGreater(engine.network.nodes[1].metrics.packets_generated, 0)
        self.assertGreater(engine.network.nodes[1].metrics.energy_consumed, 0.0)

    def test_simulation_config_composition_and_properties(self) -> None:
        custom_radio = LoRaRadioProfile(sf=11, bw=250000, cr=3, current_tx_power=14)
        cfg_composed = SimulationConfig(radio=custom_radio, field_size=10.0)
        self.assertEqual(cfg_composed.sf, 11)
        self.assertEqual(cfg_composed.bw, 250000)
        self.assertEqual(cfg_composed.cr, 3)
        self.assertEqual(cfg_composed.current_tx_power, 14)

        cfg_composed.sf = 12
        self.assertEqual(cfg_composed.sf, 12)
        self.assertEqual(custom_radio.sf, 12)

        cfg_flat = SimulationConfig(sf=8, bw=125000, current_tx_power=20)
        self.assertEqual(cfg_flat.sf, 8)
        self.assertEqual(cfg_flat.radio.current_tx_power, 20)

    def test_geometry_aabb_and_ccw(self) -> None:
        rect = (0.0, 0.0, 2.0, 2.0)
        # Far outside - rejected by AABB
        self.assertFalse(Geometry.line_intersects_rect((5.0, 5.0), (10.0, 10.0), rect))
        # Crossing the rect
        self.assertTrue(Geometry.line_intersects_rect((-1.0, 1.0), (3.0, 1.0), rect))


if __name__ == "__main__":
    unittest.main()
