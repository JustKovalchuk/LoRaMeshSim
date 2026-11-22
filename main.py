import math
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle

from scene_builder import SceneBuilder, SceneConfig
from simulation_core import LoRaSimulationEngine, SimulationConfig


def node_color(direct: bool, mesh_connected: bool) -> str:
    if direct and mesh_connected:
        return "#3498db"
    if mesh_connected:
        return "#2ecc71"
    return "#e74c3c"


def draw_network_topology(ax, positions: np.ndarray, parent: np.ndarray, direct_links: np.ndarray) -> None:
    for i in range(1, len(positions)):
        p = int(parent[i])
        if p != -1:
            ax.annotate(
                "",
                xy=(positions[p, 0], positions[p, 1]),
                xytext=(positions[i, 0], positions[i, 1]),
                arrowprops=dict(arrowstyle="->", color="green", alpha=0.3, lw=1.5, connectionstyle="arc3"),
                zorder=2,
            )
    for i in range(1, len(positions)):
        if direct_links[i]:
            ax.plot(
                [positions[i, 0], positions[0, 0]],
                [positions[i, 1], positions[0, 1]],
                color="#3498db",
                alpha=0.25,
                linewidth=1.0,
                linestyle="--",
                zorder=1,
            )


class LoRaMeshSim:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LoRa Mesh Simulator — CAD / CSMA & Managed Flooding")

        # --- Фізичні параметри LoRa (SX1262) ---
        self.v_supply = 3.3

        self.tx_currents = {
            22: 0.118,   # +22 dBm
            20: 0.088,   # +20 dBm
            17: 0.058,   # +17 dBm
            14: 0.045,   # +14 dBm
            10: 0.032,   # +10 dBm
        }
        self.current_tx_power = 17
        self.i_rx_lna_on = 0.0053
        self.i_cad = 0.0046
        self.i_idle = 0.0006
        self.i_sleep = 0.00000016

        # LoRa PHY
        self.sf = 9
        self.bw = 125000
        self.cr = 1
        self.payload_len = 20
        self.preamble_len = 8
        self.receiver_sensitivity_dbm = -131.0
        self.snr_threshold_db = -7.5
        self.capture_threshold_db = 6.0

        # Радіоканал
        self.l0_db = 40.0
        self.path_loss_exp = 2.8

        # Параметри симуляції
        self.unit_mode = tk.StringVar(value="mAh")
        self.nodes_count = tk.IntVar(value=30)
        self.obstacles_count = tk.IntVar(value=8)
        self.field_size = tk.DoubleVar(value=6.0)
        self.r_max = tk.DoubleVar(value=2.0)
        self.mobility_mode = tk.StringVar(value="static")
        self.mobility_speed = tk.DoubleVar(value=0.004)
        self.mobility_step_s = tk.DoubleVar(value=3.0)
        self.routing_update_s = tk.DoubleVar(value=3.0)
        self.packet_interval_s = tk.DoubleVar(value=60.0)
        self.max_retries = tk.IntVar(value=2)
        self.packets_per_node = tk.IntVar(value=20)
        self.scenario = tk.StringVar(value="dense")
        self.link_model = tk.StringVar(value="realistic")
        self.routing_model = tk.StringVar(value="managed_flooding")
        self.comparison_mode = tk.StringVar(value="flooding_vs_managed")
        self.obstacle_profile = tk.StringVar(value="mixed")
        self.node_profile = tk.StringVar(value="uniform")

        # Перемикачі оптимізацій (MAC / Маршрутизація)
        self.cad_lbt_enabled = tk.BooleanVar(value=True)
        self.cad_duty_cycling_enabled = tk.BooleanVar(value=True)
        self.random_backoff_enabled = tk.BooleanVar(value=True)
        self.duty_cycle_enabled = tk.BooleanVar(value=False)
        self.rssi_snr_routing_enabled = tk.BooleanVar(value=True)
        self.battery_threshold_enabled = tk.BooleanVar(value=True)
        self.duplicate_suppression_enabled = tk.BooleanVar(value=True)
        self.battery_threshold_pct = tk.DoubleVar(value=20.0)

        self.gateway_pos = np.array([0.0, 0.0])
        self.nodes = None
        self.obstacles = []
        self.last_metrics = None
        self._last_sim_velocities = None
        self._last_scenario = None
        self.scene_builder = SceneBuilder(self.gateway_pos)

        self.setup_ui()
        self.generate_obstacles()
        self.generate_nodes()

    def calculate_toa(self, crc_enabled: bool = True, implicit_header: bool = False) -> float:
        t_symbol = (2 ** self.sf) / self.bw
        de = 1 if t_symbol > 0.016 else 0
        ih = 1 if implicit_header else 0
        crc = 1 if crc_enabled else 0
        payload_symb_nb = 8 + max(
            math.ceil((8 * self.payload_len - 4 * self.sf + 28 + 16 * crc - 20 * ih) / (4 * (self.sf - 2 * de))) * (self.cr + 4),
            0,
        )
        return (self.preamble_len + 4.25) * t_symbol + payload_symb_nb * t_symbol

    def build_config(self) -> SimulationConfig:
        return SimulationConfig(
            v_supply=self.v_supply,
            tx_currents=self.tx_currents,
            current_tx_power=self.current_tx_power,
            i_rx_lna_on=self.i_rx_lna_on,
            i_cad=self.i_cad,
            i_idle=self.i_idle,
            i_sleep=self.i_sleep,
            sf=self.sf,
            bw=self.bw,
            cr=self.cr,
            payload_len=self.payload_len,
            preamble_len=self.preamble_len,
            receiver_sensitivity_dbm=self.receiver_sensitivity_dbm,
            snr_threshold_db=self.snr_threshold_db,
            capture_threshold_db=self.capture_threshold_db,
            l0_db=self.l0_db,
            path_loss_exp=self.path_loss_exp,
            distance_radius_km=self.r_max.get(),
            link_model=self.link_model.get(),
            routing_model=self.routing_model.get(),
            packet_interval_s=max(0.1, self.packet_interval_s.get()),
            packets_per_node=self.packets_per_node.get(),
            max_retries=self.max_retries.get(),
            mobility_speed=self.mobility_speed.get(),
            mobility_step_s=self.mobility_step_s.get(),
            routing_update_s=self.routing_update_s.get(),
            field_size=self.field_size.get(),
            unit_mode=self.unit_mode.get(),
            mobility_enabled=self.mobility_mode.get() == "dynamic",
            cad_lbt_enabled=self.cad_lbt_enabled.get(),
            cad_duty_cycling_enabled=self.cad_duty_cycling_enabled.get(),
            random_backoff_enabled=self.random_backoff_enabled.get(),
            duty_cycle_enabled=self.duty_cycle_enabled.get(),
            rssi_snr_routing_enabled=self.rssi_snr_routing_enabled.get(),
            battery_threshold_enabled=self.battery_threshold_enabled.get(),
            battery_threshold_pct=self.battery_threshold_pct.get(),
            duplicate_suppression_enabled=self.duplicate_suppression_enabled.get(),
        )

    def create_engine(self) -> LoRaSimulationEngine:
        return LoRaSimulationEngine(
            config=self.build_config(),
            gateway_pos=self.gateway_pos,
            nodes=self.nodes,
            scene=self.scene_builder.scene,
        )

    def build_scene_config(self) -> SceneConfig:
        return SceneConfig(
            field_size=self.field_size.get(),
            obstacles_count=self.obstacles_count.get(),
            nodes_count=self.nodes_count.get(),
            obstacle_type=self.obstacle_profile.get(),
            node_profile=self.node_profile.get(),
        )

    def generate_obstacles(self) -> None:
        self.scene_builder.update_gateway(self.gateway_pos)
        self.obstacles = self.scene_builder.generate_obstacles(self.build_scene_config())

        if self.nodes is not None and len(self.nodes) > 0:
            self.draw_network()

    def clear_obstacles(self) -> None:
        self.obstacles = []
        self.scene_builder.obstacles = []
        self.scene_builder.scene.clear()
        self.obstacles_count.set(0)
        if self.nodes is not None and len(self.nodes) > 0:
            self.draw_network()

    def load_preset_hidden_node(self) -> None:
        from lora_mesh.geometry import Obstacle, Point2D

        self.field_size.set(6.0)
        self.gateway_pos = np.array([0.0, 0.8])
        self.scene_builder.update_gateway(self.gateway_pos)
        self.scene_builder.scene.clear()
        wall_gw_left = Obstacle(-2.5, 0.1, 2.0, 0.25)
        wall_gw_right = Obstacle(0.5, 0.1, 2.0, 0.25)
        wall_sep_1 = Obstacle(-0.45, -2.0, 0.2, 1.4)
        wall_sep_2 = Obstacle(0.25, -2.0, 0.2, 1.4)
        self.scene_builder.scene.obstacles = [wall_gw_left, wall_gw_right, wall_sep_1, wall_sep_2]
        self.obstacles = self.scene_builder.scene.get_obstacles_as_tuples()
        self.obstacles_count.set(len(self.obstacles))
        self.nodes = np.array(
            [
                [0.0, -0.1],
                [-0.9, -1.1],
                [0.0, -1.1],
                [0.9, -1.1],
            ],
            dtype=float,
        )
        self.nodes_count.set(4)
        self.scene_builder.scene.nodes = [Point2D(float(p[0]), float(p[1])) for p in self.nodes]
        self.scenario.set("dense")
        self.draw_network()

    def load_preset_linear_5(self) -> None:
        from lora_mesh.geometry import Obstacle, Point2D

        self.field_size.set(6.0)
        self.gateway_pos = np.array([-2.0, 2.0])
        self.scene_builder.update_gateway(self.gateway_pos)
        self.scene_builder.scene.clear()
        obs1 = Obstacle(-2.8, 0.8, 3.6, 0.3)
        obs2 = Obstacle(-0.8, -1.2, 3.6, 0.3)
        self.scene_builder.scene.obstacles = [obs1, obs2]
        self.obstacles = self.scene_builder.scene.get_obstacles_as_tuples()
        self.obstacles_count.set(len(self.obstacles))
        self.nodes = np.array(
            [
                [1.5, 2.0],
                [1.5, 0.0],
                [-1.5, 0.0],
                [-1.5, -2.0],
            ],
            dtype=float,
        )
        self.nodes_count.set(4)
        self.scene_builder.scene.nodes = [Point2D(float(p[0]), float(p[1])) for p in self.nodes]
        self.scenario.set("dense")
        self.draw_network()

    def setup_ui(self) -> None:
        sidebar = ttk.Frame(self.root)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0), pady=10)

        self.ctrl_canvas = tk.Canvas(sidebar, width=380, highlightthickness=0)
        self.ctrl_canvas.pack(side=tk.LEFT, fill=tk.Y, expand=False)

        scrollbar = ttk.Scrollbar(sidebar, orient=tk.VERTICAL, command=self.ctrl_canvas.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.ctrl_canvas.configure(yscrollcommand=scrollbar.set)

        scrollable = ttk.Frame(self.ctrl_canvas)
        canvas_window = self.ctrl_canvas.create_window((0, 0), window=scrollable, anchor="nw")

        def on_scrollable_configure(_event):
            self.ctrl_canvas.configure(scrollregion=self.ctrl_canvas.bbox("all"))

        def on_canvas_configure(event):
            self.ctrl_canvas.itemconfigure(canvas_window, width=event.width)

        def on_mousewheel(event):
            self.ctrl_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def bind_wheel(_event):
            self.ctrl_canvas.bind_all("<MouseWheel>", on_mousewheel)

        def unbind_wheel(_event):
            self.ctrl_canvas.unbind_all("<MouseWheel>")

        scrollable.bind("<Configure>", on_scrollable_configure)
        self.ctrl_canvas.bind("<Configure>", on_canvas_configure)
        self.ctrl_canvas.bind("<Enter>", bind_wheel)
        self.ctrl_canvas.bind("<Leave>", unbind_wheel)

        switches_frame = ttk.LabelFrame(scrollable, text="Перемикачі оптимізацій")
        switches_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 4))

        ttk.Checkbutton(
            switches_frame,
            text="CAD перед передачею (LBT / CSMA)",
            variable=self.cad_lbt_enabled,
        ).pack(anchor=tk.W, padx=6, pady=2)
        ttk.Checkbutton(
            switches_frame,
            text="CAD-сон замість постійного прийому (RX)",
            variable=self.cad_duty_cycling_enabled,
        ).pack(anchor=tk.W, padx=6, pady=2)
        ttk.Checkbutton(
            switches_frame,
            text="Випадкова затримка (проти прихованого вузла)",
            variable=self.random_backoff_enabled,
        ).pack(anchor=tk.W, padx=6, pady=2)
        ttk.Checkbutton(
            switches_frame,
            text="Обмеження Duty Cycle (1%)",
            variable=self.duty_cycle_enabled,
        ).pack(anchor=tk.W, padx=6, pady=2)
        ttk.Checkbutton(
            switches_frame,
            text="Фільтр ретрансляції за RSSI/SNR (без GNSS)",
            variable=self.rssi_snr_routing_enabled,
        ).pack(anchor=tk.W, padx=6, pady=2)
        ttk.Checkbutton(
            switches_frame,
            text="Контроль порогу заряду батареї (> 20%)",
            variable=self.battery_threshold_enabled,
        ).pack(anchor=tk.W, padx=6, pady=2)
        ttk.Checkbutton(
            switches_frame,
            text="Придушення дублюючих ретрансляцій",
            variable=self.duplicate_suppression_enabled,
        ).pack(anchor=tk.W, padx=6, pady=2)

        ctrl_frame = ttk.LabelFrame(scrollable, text="Параметри симуляції (LoRa SX1262 + SimPy)")
        ctrl_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        ttk.Label(ctrl_frame, text="Режим порівняння при запуску:").pack(pady=2)
        ttk.Combobox(
            ctrl_frame,
            textvariable=self.comparison_mode,
            values=("flooding_vs_managed", "star_vs_mesh"),
            state="readonly",
        ).pack(fill="x", pady=2)

        ttk.Label(ctrl_frame, text="Модель маршрутизації (Mesh):").pack(pady=2)
        ttk.Combobox(
            ctrl_frame,
            textvariable=self.routing_model,
            values=("managed_flooding", "basic_flooding", "balanced", "min_hops", "distance_first"),
            state="readonly",
        ).pack(fill="x", pady=2)

        ttk.Label(ctrl_frame, text="Кількість перешкод:").pack()
        ttk.Entry(ctrl_frame, textvariable=self.obstacles_count).pack(pady=2)

        ttk.Label(ctrl_frame, text="Кількість вузлів:").pack(pady=3)
        ttk.Entry(ctrl_frame, textvariable=self.nodes_count).pack()

        ttk.Label(ctrl_frame, text="Розмір поля (км):").pack(pady=3)
        ttk.Entry(ctrl_frame, textvariable=self.field_size).pack()

        ttk.Label(ctrl_frame, text="R_max для режиму 'distance' (км):").pack(pady=3)
        ttk.Entry(ctrl_frame, textvariable=self.r_max).pack()

        ttk.Label(ctrl_frame, text="Режим мобільності:").pack(pady=3)
        mobility_combo = ttk.Combobox(
            ctrl_frame,
            textvariable=self.mobility_mode,
            values=("static", "dynamic"),
            state="readonly",
        )
        mobility_combo.pack(fill="x")

        ttk.Label(ctrl_frame, text="Пакетів на вузол:").pack(pady=3)
        ttk.Entry(ctrl_frame, textvariable=self.packets_per_node).pack()

        ttk.Label(ctrl_frame, text="Інтервал трафіку (с):").pack(pady=3)
        ttk.Entry(ctrl_frame, textvariable=self.packet_interval_s).pack()

        ttk.Label(ctrl_frame, text="Швидкість руху (км/с):").pack(pady=3)
        self.mobility_speed_entry = ttk.Entry(ctrl_frame, textvariable=self.mobility_speed)
        self.mobility_speed_entry.pack(pady=2)

        ttk.Label(ctrl_frame, text="Крок руху (с):").pack(pady=3)
        self.mobility_step_entry = ttk.Entry(ctrl_frame, textvariable=self.mobility_step_s)
        self.mobility_step_entry.pack(pady=2)

        def on_mobility_mode_change(*_args):
            dynamic = self.mobility_mode.get() == "dynamic"
            state = "normal" if dynamic else "disabled"
            self.mobility_speed_entry.configure(state=state)
            self.mobility_step_entry.configure(state=state)

        self.mobility_mode.trace_add("write", on_mobility_mode_change)
        on_mobility_mode_change()

        ttk.Label(ctrl_frame, text="Ретраї (без ACK):").pack(pady=3)
        ttk.Entry(ctrl_frame, textvariable=self.max_retries).pack()

        ttk.Label(ctrl_frame, text="Сценарій середовища:").pack(pady=3)
        ttk.Combobox(
            ctrl_frame,
            textvariable=self.scenario,
            values=("ideal", "noisy", "dense", "blocked"),
            state="readonly",
        ).pack(fill="x")

        ttk.Label(ctrl_frame, text="Модель доставки:").pack(pady=3)
        ttk.Combobox(
            ctrl_frame,
            textvariable=self.link_model,
            values=("realistic", "distance"),
            state="readonly",
        ).pack(fill="x")

        ttk.Label(ctrl_frame, text="Тип перешкод:").pack(pady=3)
        ttk.Combobox(
            ctrl_frame,
            textvariable=self.obstacle_profile,
            values=("mixed", "buildings", "walls"),
            state="readonly",
        ).pack(fill="x")

        ttk.Label(ctrl_frame, text="Тип розміщення нод:").pack(pady=3)
        ttk.Combobox(
            ctrl_frame,
            textvariable=self.node_profile,
            values=("uniform", "clustered"),
            state="readonly",
        ).pack(fill="x")

        ttk.Separator(ctrl_frame, orient="horizontal").pack(fill="x", pady=8)

        ttk.Label(ctrl_frame, text="Одиниці енергії:").pack(pady=2)
        ttk.Radiobutton(ctrl_frame, text="Джоулі (J/mJ)", variable=self.unit_mode, value="Joules").pack(anchor=tk.W)
        ttk.Radiobutton(ctrl_frame, text="Ампер-години (mAh)", variable=self.unit_mode, value="mAh").pack(anchor=tk.W)

        ttk.Separator(ctrl_frame, orient="horizontal").pack(fill="x", pady=8)
        toa_ms = self.calculate_toa() * 1000
        t_cad_ms = ((2 ** self.sf) / self.bw) * 2.0 * 1000
        ttk.Label(ctrl_frame, text=f"SF: {self.sf} | BW: {self.bw / 1000:.0f} kHz", foreground="darkgreen").pack()
        ttk.Label(ctrl_frame, text=f"ToA: {toa_ms:.2f} ms | CAD: {t_cad_ms:.2f} ms").pack()
        ttk.Label(ctrl_frame, text=f"Sensitivity: {self.receiver_sensitivity_dbm:.1f} dBm").pack()

        ttk.Button(ctrl_frame, text="Генерувати перешкоди", command=self.generate_obstacles).pack(fill="x", pady=4)
        ttk.Button(ctrl_frame, text="Очистити перешкоди", command=self.clear_obstacles).pack(fill="x", pady=2)
        ttk.Button(ctrl_frame, text="Генерувати вузли", command=self.generate_nodes).pack(fill="x", pady=4)
        ttk.Button(ctrl_frame, text="Пресет 4.3: Прихований вузол (5 нод)", command=self.load_preset_hidden_node).pack(fill="x", pady=2)
        ttk.Button(ctrl_frame, text="Пресет 4.3: Лінійна топологія (5 нод)", command=self.load_preset_linear_5).pack(fill="x", pady=2)
        ttk.Button(ctrl_frame, text="Запустити симуляцію", command=self.run_simulation).pack(fill="x", pady=5)
        ttk.Button(ctrl_frame, text="Покрокова візуалізація (Mesh)", command=self.run_step_visualization).pack(fill="x", pady=2)

        ttk.Separator(ctrl_frame, orient="horizontal").pack(fill="x", pady=5)
        ttk.Button(
            ctrl_frame,
            text="Запустити серію (3 сценарії × 15)",
            command=lambda: self.run_batch_simulation(15),
        ).pack(fill="x", pady=5)

        ttk.Label(ctrl_frame, text="* Клік по мапі змінює Gateway", foreground="blue").pack(pady=8)

        self.fig, self.ax = plt.subplots(figsize=(5, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_click)

    def on_click(self, event) -> None:
        if event.xdata is not None and event.ydata is not None:
            self.gateway_pos = np.array([event.xdata, event.ydata])
            self.scene_builder.update_gateway(self.gateway_pos)
            self.draw_network()

    def generate_nodes(self) -> None:
        target_count = self.nodes_count.get()
        self.nodes = self.scene_builder.generate_nodes(self.build_scene_config())
        if len(self.nodes) < target_count:
            print(f"Попередження: вдалося розмістити лише {len(self.nodes)} вузлів через щільність перешкод.")
        self.draw_network()

    def draw_network(self) -> None:
        self.ax.clear()
        for x, y, w, h in self.obstacles:
            self.ax.add_patch(Rectangle((x, y), w, h, color="red", alpha=0.3))
        if self.nodes is not None and len(self.nodes) > 0:
            self.ax.scatter(self.nodes[:, 0], self.nodes[:, 1], c="gray", alpha=0.5, label="Вузли")
        self.ax.scatter(self.gateway_pos[0], self.gateway_pos[1], c="gold", s=200, marker="*", edgecolors="black", label="Gateway")
        self.ax.set_title("Попередній перегляд структури мережі з перешкодами")
        self.ax.grid(True, linestyle=":")
        self.canvas.draw()

    def run_simulation(self) -> None:
        if self.nodes is None or len(self.nodes) == 0:
            messagebox.showwarning("Помилка", "Спочатку згенеруйте вузли.")
            return
        engine = self.create_engine()
        scenario_name = self.scenario.get()
        n_nodes = len(self.nodes) + 1
        velocities = engine.sample_velocities(n_nodes)

        if self.comparison_mode.get() == "flooding_vs_managed":
            baseline = engine.simulate("basic_flooding", scenario_name, velocities=velocities.copy())
            optimized = engine.simulate("managed_flooding", scenario_name, velocities=velocities.copy())
            labels = ("Basic Flooding", "Managed Flooding (+CAD)")
        else:
            baseline = engine.simulate("star", scenario_name, velocities=velocities.copy())
            optimized = engine.simulate("mesh", scenario_name, velocities=velocities.copy())
            labels = ("Star (LoRaWAN)", f"Mesh ({self.routing_model.get()})")

        self._last_sim_velocities = velocities.copy()
        self._last_scenario = scenario_name
        self.last_metrics = (baseline, optimized, scenario_name)
        self.show_results(baseline, optimized, scenario_name, labels=labels)

    def run_step_visualization(self) -> None:
        if self.nodes is None or len(self.nodes) == 0:
            messagebox.showwarning("Помилка", "Спочатку згенеруйте вузли.")
            return
        engine = self.create_engine()
        scenario_name = self.scenario.get()
        n_nodes = len(self.nodes) + 1
        if (
            self._last_sim_velocities is not None
            and self._last_scenario == scenario_name
            and len(self._last_sim_velocities) == n_nodes
        ):
            velocities = self._last_sim_velocities.copy()
        else:
            velocities = engine.sample_velocities(n_nodes)
        mesh = engine.simulate("mesh", scenario_name, collect_trace=True, max_trace_steps=700, velocities=velocities)
        trace = mesh.get("trace", [])
        if not trace:
            messagebox.showwarning("Немає даних", "Не вдалося зібрати кроки для візуалізації.")
            return
        self.show_step_visualizer(trace, scenario_name)

    def show_step_visualizer(self, trace: list, scenario_name: str) -> None:
        viewer = tk.Toplevel(self.root)
        viewer.title("Покрокова візуалізація руху та обрахунку (Mesh)")

        control = ttk.Frame(viewer)
        control.pack(side=tk.TOP, fill=tk.X, padx=10, pady=8)

        frame_idx = tk.IntVar(value=0)
        playing = {"value": False}
        status_var = tk.StringVar(value="")

        ttk.Label(control, text=f"Сценарій: {scenario_name.upper()}").pack(side=tk.LEFT, padx=4)
        ttk.Label(control, text="Крок:").pack(side=tk.LEFT, padx=(12, 4))
        scale = ttk.Scale(control, from_=0, to=len(trace) - 1, orient=tk.HORIZONTAL)
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        fig, ax = plt.subplots(figsize=(7, 6))
        canvas = FigureCanvasTkAgg(fig, master=viewer)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        ttk.Label(viewer, textvariable=status_var, justify=tk.LEFT).pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)

        def render_frame(index):
            idx = max(0, min(len(trace) - 1, int(index)))
            frame_idx.set(idx)
            frame = trace[idx]
            ax.clear()

            for x, y, w, h in self.obstacles:
                ax.add_patch(Rectangle((x, y), w, h, color="red", alpha=0.35))

            positions = frame["positions"]
            parent = frame["parent"]
            direct_links = frame.get("direct_links", np.zeros(len(positions), dtype=bool))

            draw_network_topology(ax, positions, parent, direct_links)

            colors = [
                node_color(bool(direct_links[i]), int(parent[i]) != -1)
                for i in range(1, len(positions))
            ]
            ax.scatter(
                positions[1:, 0],
                positions[1:, 1],
                c=colors,
                s=45,
                edgecolors="black",
                alpha=0.8,
                zorder=3,
            )
            ax.scatter(positions[0, 0], positions[0, 1], c="gold", s=300, marker="*", edgecolors="black", zorder=5)

            details = frame.get("details", {})
            if frame["event"] == "packet" and details:
                note = (
                    f"t={frame['time']:.2f}s | packet node={details.get('node_id')} "
                    f"id={details.get('packet_id')} delivered={details.get('delivered')} "
                    f"attempts={details.get('attempts')}"
                )
            else:
                note = f"t={frame['time']:.2f}s | event={frame['event']}"

            pdr = 100.0 * frame["success_packets"] / max(1, frame["total_packets"])
            status_var.set(
                f"{note}\nУспішно: {frame['success_packets']} / {frame['total_packets']}  (PDR {pdr:.1f}%)"
            )

            ax.set_title("Mesh: покроковий стан мережі")
            ax.set_xlabel("Відстань (км)")
            ax.set_ylabel("Відстань (км)")
            ax.grid(True, linestyle=":", alpha=0.5)
            canvas.draw()

        def on_scale_change(value):
            render_frame(float(value))

        scale.configure(command=on_scale_change)

        def step_prev():
            playing["value"] = False
            render_frame(frame_idx.get() - 1)
            scale.set(frame_idx.get())

        def step_next():
            playing["value"] = False
            render_frame(frame_idx.get() + 1)
            scale.set(frame_idx.get())

        def play_loop():
            if not playing["value"]:
                return
            next_idx = frame_idx.get() + 1
            if next_idx >= len(trace):
                playing["value"] = False
                return
            render_frame(next_idx)
            scale.set(frame_idx.get())
            viewer.after(250, play_loop)

        def toggle_play():
            playing["value"] = not playing["value"]
            play_btn.configure(text="Пауза" if playing["value"] else "Play")
            if playing["value"]:
                play_loop()

        ttk.Button(control, text="Prev", command=step_prev).pack(side=tk.RIGHT, padx=3)
        play_btn = ttk.Button(control, text="Play", command=toggle_play)
        play_btn.pack(side=tk.RIGHT, padx=3)
        ttk.Button(control, text="Next", command=step_next).pack(side=tk.RIGHT, padx=3)

        end_indices = [i for i, f in enumerate(trace) if f.get("event") == "end"]
        start_idx = end_indices[-1] if end_indices else len(trace) - 1
        scale.set(start_idx)
        render_frame(start_idx)

    def run_batch_simulation(self, iterations: int = 15) -> None:
        scenarios = ("ideal", "noisy", "dense")
        comp_flood = self.comparison_mode.get() == "flooding_vs_managed"
        title_str = (
            "РЕЗУЛЬТАТИ СЕРІЇ (Basic Flooding vs Managed Flooding + CAD)"
            if comp_flood
            else "РЕЗУЛЬТАТИ СЕРІЇ (Star vs Mesh)"
        )
        lines = [title_str]
        for scenario_name in scenarios:
            pdr_a, pdr_b = [], []
            col_a, col_b = [], []
            en_a, en_b = [], []
            for _ in range(iterations):
                self.generate_obstacles()
                self.generate_nodes()
                engine = self.create_engine()
                n_nodes = len(self.nodes) + 1
                velocities = engine.sample_velocities(n_nodes)
                if comp_flood:
                    res_a = engine.simulate("basic_flooding", scenario_name, velocities=velocities.copy())
                    res_b = engine.simulate("managed_flooding", scenario_name, velocities=velocities.copy())
                else:
                    res_a = engine.simulate("star", scenario_name, velocities=velocities.copy())
                    res_b = engine.simulate("mesh", scenario_name, velocities=velocities.copy())
                pdr_a.append(res_a["pdr"])
                pdr_b.append(res_b["pdr"])
                col_a.append(res_a.get("collisions", 0))
                col_b.append(res_b.get("collisions", 0))
                en_a.append(float(np.sum(res_a["energy"][1:])))
                en_b.append(float(np.sum(res_b["energy"][1:])))

            lbl_a, lbl_b = ("Basic", "Managed") if comp_flood else ("Star", "Mesh")
            lines.append(
                f"\n[{scenario_name.upper()}] PDR {lbl_a}: {np.mean(pdr_a):.1f}% | "
                f"PDR {lbl_b}: {np.mean(pdr_b):.1f}% | ΔPDR: {np.mean(pdr_b) - np.mean(pdr_a):+.1f}%"
            )
            lines.append(
                f"Колізії {lbl_a}: {np.mean(col_a):.0f} | {lbl_b}: {np.mean(col_b):.0f} | "
                f"Енергія {lbl_a}: {np.mean(en_a):.2f} | {lbl_b}: {np.mean(en_b):.2f}"
            )
        messagebox.showinfo("Результати серії тестів", "\n".join(lines))

    def show_results(
        self,
        star: dict,
        mesh: dict,
        scenario_name: str,
        labels: tuple[str, str] = ("Star (LoRaWAN)", "Mesh (LoRa)"),
    ) -> None:
        lbl_a, lbl_b = labels
        res_win = tk.Toplevel(self.root)
        res_win.title(f"Результати симуляції: {lbl_a} vs {lbl_b}")

        relay_loads = mesh["relay_load"][1:].copy()
        sorted_relays = (np.argsort(relay_loads)[::-1] + 1).tolist()
        while len(sorted_relays) < 3:
            sorted_relays.append(1)
        top_relay_indices = np.array(sorted_relays[:3])

        avg_mesh_energy = np.mean(mesh["energy"][1:]) if len(mesh["energy"]) > 1 else 0.0
        total_mesh_energy = float(np.sum(mesh["energy"][1:]))
        avg_star_energy = np.mean(star["energy"][1:]) if len(star["energy"]) > 1 else 0.0
        total_star_energy = float(np.sum(star["energy"][1:]))

        info_frame = ttk.Frame(res_win)
        info_frame.pack(side=tk.LEFT, fill=tk.Y, padx=20, pady=20)
        unit_label = "Дж" if self.unit_mode.get() == "Joules" else "mAh"
        sub_unit_label = "мДж" if self.unit_mode.get() == "Joules" else "mAh"
        mult = 1000 if self.unit_mode.get() == "Joules" else 1

        switches_summary = (
            f"CAD LBT={'ON' if self.cad_lbt_enabled.get() else 'OFF'} | "
            f"CAD Sleep={'ON' if self.cad_duty_cycling_enabled.get() else 'OFF'} | "
            f"Backoff={'ON' if self.random_backoff_enabled.get() else 'OFF'} | "
            f"DutyCycle(1%)={'ON' if self.duty_cycle_enabled.get() else 'OFF'}\n"
            f"RSSI/SNR Filter={'ON' if self.rssi_snr_routing_enabled.get() else 'OFF'} | "
            f"BatThresh={'ON' if self.battery_threshold_enabled.get() else 'OFF'} | "
            f"DupSupp={'ON' if self.duplicate_suppression_enabled.get() else 'OFF'}"
        )

        results_text = f"""=== МЕТРИКИ ЕФЕКТИВНОСТІ ===
Сценарій: {scenario_name.upper()} | Вузлів: {len(self.nodes)}
Маршрутизація: {self.routing_model.get()}
Перемикачі:
{switches_summary}

PDR (Доставка пакетів):
• {lbl_a:<24}: {star['pdr']:.1f}%
• {lbl_b:<24}: {mesh['pdr']:.1f}%
РІЗНИЦЯ PDR: {mesh['pdr'] - star['pdr']:+.1f}%

КОЛІЗІЇ ТА НАВАНТАЖЕННЯ ЕФІРУ:
• Колізії ({lbl_a} / {lbl_b}): {star.get('collisions', 0)} / {mesh.get('collisions', 0)}
• Передач в ефір (TX):       {star.get('total_transmissions', 0)} / {mesh.get('total_transmissions', 0)}
• Перевірок CAD ({lbl_b}):    {mesh.get('cad_checks', 0)} (зайнято: {mesh.get('cad_busy', 0)})
• Придушено дублікатів:      {mesh.get('suppressed_relays', 0)}
• Затримок Duty Cycle (1%):  {mesh.get('duty_cycle_delays', 0)} (відкинуто: {mesh.get('duty_cycle_drops', 0)})
• Сер. затримка:             {star['avg_delay']:.2f}s / {mesh['avg_delay']:.2f}s

ЕНЕРГОСПОЖИВАННЯ SX1262 ({unit_label})
Загальне:
• {lbl_a:<24}: {total_star_energy:.4f} {unit_label}
• {lbl_b:<24}: {total_mesh_energy:.4f} {unit_label}
Середнє на вузол:
• {lbl_a:<24}: {avg_star_energy * mult:.3f} {sub_unit_label}
• {lbl_b:<24}: {avg_mesh_energy * mult:.3f} {sub_unit_label}

Критичні вузли-ретранслятори ({lbl_b}):
1. Вузол #{top_relay_indices[0]}: {int(mesh['relay_load'][top_relay_indices[0]])} пак.
2. Вузол #{top_relay_indices[1]}: {int(mesh['relay_load'][top_relay_indices[1]])} пак.
3. Вузол #{top_relay_indices[2]}: {int(mesh['relay_load'][top_relay_indices[2]])} пак.
"""
        tk.Label(
            info_frame,
            text=results_text,
            justify=tk.LEFT,
            font=("Courier", 9),
            background="#f8f9fa",
            relief="solid",
            padx=12,
            pady=12,
        ).pack(pady=6)
        ttk.Button(info_frame, text="Закрити", command=res_win.destroy).pack(pady=6)

        fig_res, ax_res = plt.subplots(figsize=(6, 6))
        all_pts = mesh["positions"]
        direct_links = mesh["direct_links"]
        parent = mesh["parent"]

        for obs in self.obstacles:
            ax_res.add_patch(Rectangle((obs[0], obs[1]), obs[2], obs[3], color="red", alpha=0.4))

        draw_network_topology(ax_res, all_pts, parent, direct_links)

        max_energy = max(float(np.max(mesh["energy"][1:])), 1e-6) if len(mesh["energy"]) > 1 else 1.0
        for i in range(1, len(all_pts)):
            has_direct_link = bool(direct_links[i])
            is_connected_mesh = parent[i] != -1
            color = node_color(has_direct_link, is_connected_mesh)

            relative_energy = mesh["energy"][i] / max_energy
            node_size = 60 + (relative_energy * 400)
            ax_res.scatter(all_pts[i, 0], all_pts[i, 1], c=color, s=node_size, edgecolors="black", alpha=0.7, zorder=3)

            if mesh["energy"][i] > avg_mesh_energy * 1.5:
                ax_res.text(
                    all_pts[i, 0],
                    all_pts[i, 1] - 0.5,
                    f"Node #{i+1} \n({mesh['energy'][i]*mult:.2f} {sub_unit_label})",
                    fontsize=8,
                    ha="center",
                    color="#2c3e50",
                    weight="bold",
                )

            if i in top_relay_indices:
                ax_res.text(all_pts[i, 0], all_pts[i, 1] + 0.2, "CRITICAL", color="darkred", weight="bold", fontsize=8, ha="center")

        ax_res.scatter(self.gateway_pos[0], self.gateway_pos[1], c="gold", s=450, marker="*", edgecolors="black", label="Gateway", zorder=10)
        mobility_label = "динамічний" if self.mobility_mode.get() == "dynamic" else "статичний"
        ax_res.set_title(f"{lbl_b} ({mobility_label}) + енергоспоживання")
        ax_res.set_xlabel("Відстань (км)")
        ax_res.set_ylabel("Відстань (км)")
        ax_res.grid(True, linestyle=":", alpha=0.5)

        canvas_res = FigureCanvasTkAgg(fig_res, master=res_win)
        canvas_res.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        canvas_res.draw()


if __name__ == "__main__":
    root = tk.Tk()
    app = LoRaMeshSim(root)
    root.mainloop()
