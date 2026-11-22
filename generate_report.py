"""
generate_report.py — Автоматичний запуск симуляцій та побудова графіків
для магістерської роботи (Розділ 3):
  • Порівняльний аналіз: Зірка (LoRaWAN) vs Базовий хвильовий (Basic Flooding)
    vs Оптимізований керований флудинг (Managed Flooding + CAD/CSMA)
  • Масштабування від 10 до 100 вузлів у відкритому просторі та щільній забудові

Генерує 5 файлів у папці report_figures/:
  fig3_6_ideal_pdr.png     — PDR: Відкритий простір (Ideal)
  fig3_7_noisy_pdr.png     — PDR: Зашумлене середовище (Noisy)
  fig3_8_dense_pdr.png     — PDR: Щільна забудова (Dense NLoS)
  fig3_9_energy.png        — Енергоспоживання мережі до 100 вузлів
  fig3_10_collisions.png   — Кількість колізій у радіоефірі до 100 вузлів
"""

import argparse
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from scene_builder import SceneBuilder, SceneConfig
from simulation_core import LoRaSimulationEngine, SimulationConfig

OUTPUT_DIR = "report_figures"

NODE_COUNTS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

DEFAULT_RUNS = 5
DEFAULT_PACKETS = 20

GATEWAY_POS = np.array([0.0, 0.0])

BASE_PHY = dict(
    v_supply=3.3,
    tx_currents={22: 0.118, 20: 0.088, 17: 0.058, 14: 0.045, 10: 0.032},
    current_tx_power=17,
    i_rx_lna_on=0.0053,
    i_cad=0.0046,
    i_idle=0.0006,
    i_sleep=0.00000016,
    sf=9,
    bw=125000,
    cr=1,
    payload_len=20,
    preamble_len=8,
    receiver_sensitivity_dbm=-131.0,
    snr_threshold_db=-7.5,
    capture_threshold_db=6.0,
    l0_db=40.0,
    path_loss_exp=2.8,
    distance_radius_km=2.0,
    field_size=6.0,
    link_model="realistic",
    routing_model="managed_flooding",
    packet_interval_s=60.0,
    max_retries=2,
    mobility_speed=0.004,
    mobility_step_s=3.0,
    routing_update_s=3.0,
    unit_mode="mAh",
    mobility_enabled=False,
)

SCENARIO_DEFS = {
    "ideal": ("ideal", 0, "mixed"),
    "noisy": ("noisy", 8, "mixed"),
    "dense": ("dense", 16, "mixed"),
}

STAR_COLOR = "#1565C0"
FLOOD_COLOR = "#D84315"
MANAGED_COLOR = "#2E7D32"

STAR_LABEL = "Зірка (LoRaWAN)"
FLOOD_LABEL = "Базовий хвильовий (Basic Flooding)"
MANAGED_LABEL = "Оптимізований (Managed Flooding + CAD)"

PLOT_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "lines.linewidth": 2.2,
    "lines.markersize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def make_config(packets_per_node: int, switches: dict) -> SimulationConfig:
    return SimulationConfig(**{**BASE_PHY, "packets_per_node": packets_per_node, **switches})


def run_single(scenario_key: str, n_nodes: int, packets_per_node: int, switches: dict):
    scenario_name, obstacles_count, obstacle_type = SCENARIO_DEFS[scenario_key]

    scene = SceneBuilder(GATEWAY_POS)
    scene_cfg = SceneConfig(
        field_size=BASE_PHY["field_size"],
        obstacles_count=obstacles_count,
        nodes_count=n_nodes,
        obstacle_type=obstacle_type,
        node_profile="uniform",
    )
    scene.generate_obstacles(scene_cfg)
    nodes = scene.generate_nodes(scene_cfg)

    if len(nodes) < 2:
        return None

    cfg = make_config(packets_per_node, switches)
    engine = LoRaSimulationEngine(
        config=cfg,
        gateway_pos=GATEWAY_POS,
        nodes=nodes,
        scene=scene.scene if hasattr(scene, "scene") else scene,
    )

    n_total = len(nodes) + 1
    velocities = engine.sample_velocities(n_total)

    star = engine.simulate("star", scenario_name, velocities=velocities.copy())
    flood = engine.simulate("basic_flooding", scenario_name, velocities=velocities.copy())
    managed = engine.simulate("managed_flooding", scenario_name, velocities=velocities.copy())

    return {
        "star_pdr": star["pdr"],
        "flood_pdr": flood["pdr"],
        "managed_pdr": managed["pdr"],
        "star_energy": float(np.sum(star["energy"][1:])),
        "flood_energy": float(np.sum(flood["energy"][1:])),
        "managed_energy": float(np.sum(managed["energy"][1:])),
        "star_collisions": int(star.get("collisions", 0)),
        "flood_collisions": int(flood.get("collisions", 0)),
        "managed_collisions": int(managed.get("collisions", 0)),
    }


def collect_scenario_data(scenario_key: str, runs: int, packets: int, switches: dict) -> dict:
    keys = [
        "star_pdr", "flood_pdr", "managed_pdr",
        "star_energy", "flood_energy", "managed_energy",
        "star_collisions", "flood_collisions", "managed_collisions",
    ]
    records: dict = {}
    for k in keys:
        records[k] = []
        records[f"{k}_std"] = []

    total_runs = len(NODE_COUNTS) * runs

    for ni, n in enumerate(NODE_COUNTS):
        bucket = {k: [] for k in keys}

        for r in range(runs):
            done = ni * runs + r + 1
            print(
                f"  [{scenario_key.upper()}] вузлів={n:3d}  "
                f"запуск {r + 1}/{runs}  ({done}/{total_runs})",
                end="",
                flush=True,
            )
            t0 = time.monotonic()
            result = run_single(scenario_key, n, packets, switches)
            elapsed = time.monotonic() - t0

            if result is None:
                print(f"  [!] пропущено ({elapsed:.1f}с)")
                continue

            for k in keys:
                bucket[k].append(result[k])

            print(
                f"  Star={result['star_pdr']:.1f}%  "
                f"Basic={result['flood_pdr']:.1f}%  "
                f"Managed={result['managed_pdr']:.1f}%  "
                f"Кол(B/M)={result['flood_collisions']}/{result['managed_collisions']}  "
                f"({elapsed:.1f}с)"
            )

        for k in keys:
            vals = bucket[k]
            records[k].append(float(np.mean(vals)) if vals else 0.0)
            records[f"{k}_std"].append(float(np.std(vals)) if vals else 0.0)

    return {k: np.array(v) for k, v in records.items()}


def _apply_pdr_axes(ax, title: str):
    ax.set_title(title, pad=10)
    ax.set_xlabel("Кількість вузлів")
    ax.set_ylabel("Коефіцієнт доставки пакетів PDR (%)")
    ax.set_xlim(NODE_COUNTS[0] - 2, NODE_COUNTS[-1] + 2)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.legend(loc="lower left")


def plot_pdr(data: dict, scenario_key: str, fig_label: str, out_path: str):
    scenario_ua = {
        "ideal": "Відкритий простір (Ideal)",
        "noisy": "Зашумлене середовище (Noisy)",
        "dense": "Щільна міська забудова (Dense NLoS)",
    }
    title = (
        f"Залежність PDR від кількості вузлів\n"
        f"Сценарій: {scenario_ua.get(scenario_key, scenario_key)}"
    )

    x = np.array(NODE_COUNTS)

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(8.5, 5.2))

        for prefix, color, marker, label in [
            ("star", STAR_COLOR, "^--", STAR_LABEL),
            ("flood", FLOOD_COLOR, "o-", FLOOD_LABEL),
            ("managed", MANAGED_COLOR, "s-", MANAGED_LABEL),
        ]:
            mean = data[f"{prefix}_pdr"]
            std = data[f"{prefix}_pdr_std"]
            ax.plot(x, mean, marker, color=color, label=label, zorder=3)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12)

        _apply_pdr_axes(ax, title)
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    print(f"  [OK] Збережено: {out_path}")


def plot_energy(all_data: dict, out_path: str):
    title = (
        "Порівняння загального енергоспоживання мережі\n"
        "залежно від кількості вузлів (Базовий хвильовий vs Керований флудинг + CAD)"
    )

    x = np.array(NODE_COUNTS)
    ref_key = "dense" if "dense" in all_data else list(all_data.keys())[0]
    data = all_data[ref_key]

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9, 5.2))

        for prefix, color, style, label in [
            ("flood", FLOOD_COLOR, "o-", f"{FLOOD_LABEL}"),
            ("managed", MANAGED_COLOR, "s-", f"{MANAGED_LABEL}"),
            ("star", STAR_COLOR, "^--", f"{STAR_LABEL}"),
        ]:
            mean = data[f"{prefix}_energy"]
            std = data[f"{prefix}_energy_std"]
            ax.plot(x, mean, style, color=color, label=label, zorder=3)
            ax.fill_between(x, np.maximum(0, mean - std), mean + std, color=color, alpha=0.12)

        ax.set_title(title, pad=10)
        ax.set_xlabel("Кількість вузлів")
        ax.set_ylabel("Загальне споживання енергії (мА·год)")
        ax.set_xlim(NODE_COUNTS[0] - 2, NODE_COUNTS[-1] + 2)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
        ax.legend(loc="upper left")

        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    print(f"  [OK] Збережено: {out_path}")


def plot_collisions(all_data: dict, out_path: str):
    title = (
        "Кількість колізій у радіоефірі залежно від масштабу мережі\n"
        "(Вплив механізму CAD + випадкової затримки та керованого флудингу)"
    )

    x = np.array(NODE_COUNTS)
    ref_key = "dense" if "dense" in all_data else list(all_data.keys())[0]
    data = all_data[ref_key]

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9, 5.2))

        for prefix, color, style, label in [
            ("flood", FLOOD_COLOR, "o-", FLOOD_LABEL),
            ("managed", MANAGED_COLOR, "s-", MANAGED_LABEL),
            ("star", STAR_COLOR, "^--", STAR_LABEL),
        ]:
            mean = data[f"{prefix}_collisions"]
            std = data[f"{prefix}_collisions_std"]
            ax.plot(x, mean, style, color=color, label=label, zorder=3)
            ax.fill_between(x, np.maximum(0, mean - std), mean + std, color=color, alpha=0.12)

        ax.set_title(title, pad=10)
        ax.set_xlabel("Кількість вузлів")
        ax.set_ylabel("Кількість колізій за сеанс симуляції")
        ax.set_xlim(NODE_COUNTS[0] - 2, NODE_COUNTS[-1] + 2)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
        ax.legend(loc="upper left")

        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    print(f"  [OK] Збережено: {out_path}")


def print_summary(all_data: dict):
    sep = "-" * 96
    print()
    print(sep)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ СИМУЛЯЦІЇ (Магістерська робота)")
    print(sep)
    print(
        f"{'Сценарій':<8} {'Вузлів':>6}  "
        f"{'PDR Star':>9}  "
        f"{'PDR Basic':>10}  "
        f"{'PDR Managed':>12}  "
        f"{'Кол.(Basic/Mng)':>16}  "
        f"{'Енерг.(Basic/Mng) мАг':>22}"
    )
    print(sep)

    for scenario_key, data in all_data.items():
        for i, n in enumerate(NODE_COUNTS):
            sp = data["star_pdr"][i]
            bp = data["flood_pdr"][i]
            mp = data["managed_pdr"][i]
            bc = data["flood_collisions"][i]
            mc = data["managed_collisions"][i]
            be = data["flood_energy"][i]
            me = data["managed_energy"][i]
            print(
                f"{scenario_key.upper():<8} {n:>6}  "
                f"{sp:>8.1f}%  "
                f"{bp:>9.1f}%  "
                f"{mp:>11.1f}%  "
                f"{bc:>7.0f} / {mc:<6.0f}  "
                f"{be:>9.2f} / {me:<9.2f}"
            )
        print()
    print(sep)


def main():
    parser = argparse.ArgumentParser(
        description="Генератор графіків для магістерської роботи: Basic Flooding vs Managed Flooding (+CAD)"
    )
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--packets", type=int, default=DEFAULT_PACKETS)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--nodes", type=str, default=None)
    parser.add_argument("--no-cad-lbt", action="store_true", help="Вимкнути CAD перед передачею")
    parser.add_argument("--no-cad-duty", action="store_true", help="Вимкнути CAD-сон ретрансляторів")
    parser.add_argument("--no-backoff", action="store_true", help="Вимкнути випадкову затримку")
    parser.add_argument("--duty-cycle", action="store_true", help="Увімкнути обмеження Duty Cycle 1%%")
    parser.add_argument("--no-rssi-snr", action="store_true", help="Вимкнути фільтр за RSSI/SNR")
    parser.add_argument("--no-battery-threshold", action="store_true", help="Вимкнути поріг заряду батареї")
    parser.add_argument("--no-dup-suppression", action="store_true", help="Вимкнути придушення дублікатів")
    args = parser.parse_args()

    runs = 2 if args.fast else args.runs
    packets = 5 if args.fast else args.packets

    global NODE_COUNTS
    if args.nodes:
        NODE_COUNTS = [int(x.strip()) for x in args.nodes.split(",")]

    switches = {
        "cad_lbt_enabled": not args.no_cad_lbt,
        "cad_duty_cycling_enabled": not args.no_cad_duty,
        "random_backoff_enabled": not args.no_backoff,
        "duty_cycle_enabled": args.duty_cycle,
        "rssi_snr_routing_enabled": not args.no_rssi_snr,
        "battery_threshold_enabled": not args.no_battery_threshold,
        "duplicate_suppression_enabled": not args.no_dup_suppression,
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 68)
    print("  LoRa Mesh — Генератор графіків магістерської роботи")
    print("=" * 68)
    print(f"  Вузлів:          {NODE_COUNTS}")
    print(f"  Ітерацій:        {runs}")
    print(f"  Пакетів/вузол:   {packets}")
    print(f"  Перемикачі:      {switches}")
    print(f"  Вихідна папка:   {OUTPUT_DIR}/")
    print("=" * 68)

    t_start = time.monotonic()
    all_data = {}

    scenarios_info = [
        ("ideal", "3.6", "fig3_6_ideal_pdr.png"),
        ("noisy", "3.7", "fig3_7_noisy_pdr.png"),
        ("dense", "3.8", "fig3_8_dense_pdr.png"),
    ]

    for scenario_key, fig_label, fname in scenarios_info:
        print()
        print("-" * 68)
        print(f"  Збір даних: сценарій {scenario_key.upper()}")
        print("-" * 68)
        data = collect_scenario_data(scenario_key, runs, packets, switches)
        all_data[scenario_key] = data

        out_path = os.path.join(OUTPUT_DIR, fname)
        plot_pdr(data, scenario_key, fig_label, out_path)

    print()
    print("-" * 68)
    print("  Побудова Рис. 3.9 (Енергоспоживання) та Рис. 3.10 (Колізії)")
    print("-" * 68)
    plot_energy(all_data, os.path.join(OUTPUT_DIR, "fig3_9_energy.png"))
    plot_collisions(all_data, os.path.join(OUTPUT_DIR, "fig3_10_collisions.png"))

    print_summary(all_data)

    elapsed = time.monotonic() - t_start
    print(f"\n  Загальний час: {elapsed:.1f}с ({elapsed / 60:.1f} хв)")
    print(f"  Файли збережено у: {OUTPUT_DIR}/")
    print("=" * 68)


if __name__ == "__main__":
    main()
