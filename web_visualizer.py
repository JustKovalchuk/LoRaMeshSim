import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from lora_mesh import (
    LoRaSimulationEngine,
    Point2D,
    Scene,
    SimulationConfig,
)
from lora_mesh.adapters import WebVisualAdapter


def run_web_visualization(
    scenario: str = "ideal",
    topology: str = "mesh",
    nodes_count: int = 25,
    obstacles_count: int = 4,
    field_size: float = 6.0,
    port: int = 8080,
    open_browser: bool = True,
) -> None:
    gateway_pos = Point2D(0.0, 0.0)
    scene = Scene(field_size=field_size, gateway_pos=gateway_pos)
    scene.generate_obstacles(obstacles_count, "mixed")
    node_points = scene.generate_nodes(nodes_count, "uniform")

    cfg = SimulationConfig(
        field_size=field_size,
        packets_per_node=20,
        mobility_enabled=True,
        mobility_speed=0.004,
        routing_model="balanced",
    )

    engine = LoRaSimulationEngine(
        config=cfg,
        gateway_pos=gateway_pos,
        nodes=node_points,
        scene=scene,
    )

    web_adapter = WebVisualAdapter()
    engine.add_observer(web_adapter)

    engine.simulate(
        mode=topology,
        scenario_name=scenario,
        collect_trace=True,
        max_trace_steps=1200,
    )

    web_adapter.serve(port=port, open_browser=open_browser)


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRa Mesh Web Visualizer")
    parser.add_argument("--scenario", choices=["ideal", "noisy", "dense", "blocked"], default="ideal")
    parser.add_argument("--topology", choices=["mesh", "star"], default="mesh")
    parser.add_argument("--nodes", type=int, default=25)
    parser.add_argument("--obstacles", type=int, default=4)
    parser.add_argument("--field-size", type=float, default=6.0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")

    args = parser.parse_args()
    run_web_visualization(
        scenario=args.scenario,
        topology=args.topology,
        nodes_count=args.nodes,
        obstacles_count=args.obstacles,
        field_size=args.field_size,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
