# 📘 LoRaMeshSim — Дискретно-подійний симулятор мереж LoRa Mesh

> *Програмний комплекс для дискретно-подійного моделювання, оптимізації асинхронного доступу (LBT-CAD / Wake-on-Radio) та керованої лавинної маршрутизації без GNSS у децентралізованих мережах LoRa Mesh на базі параметрів трансивера Semtech SX1262.*

---

## 👤 Автор

- **ПІБ**: Ковальчук Олександр
- **Група**: ФеІм-21 (спеціальність 122 — Комп’ютерні науки, ЛНУ імені Івана Франка)
- **Керівник**: Болеста І.М., д.ф.-м.н., проф.
- **Дата виконання**: 2026

---

## 📌 Загальна інформація

- **Тип проєкту**: Настільний програмний симулятор (GUI) з веб-візуалізатором та CLI-інструментом для автоматизованих експериментів
- **Мова програмування**: Python 3.10+ (перевірено на Python 3.14)
- **Фреймворки / Бібліотеки**: SimPy (`4.1.1`), NumPy (`2.3.5`), Matplotlib (`3.10.8`), Tkinter (стандартна бібліотека), Pillow (`12.0.0`)

---

## 🧠 Опис функціоналу

- 📡 **Точне моделювання фізичного рівня (Semtech SX1262)**: розрахунок тривалості символу `T_sym`, часу перебування пакета в ефірі `ToA`, вікна апаратної перевірки каналу `t_CAD`, подовженої преамбули Wake-on-Radio та витрат енергії у п’яти апаратних станах (TX, RX, CAD, Idle, Sleep) у Дж або мА·год.
- 🏙️ **Просторова сцена та радіоперешкоди**: генерація поля довільного розміру (типово `6 × 6 км`), прямокутних перешкод (будівлі, стіни, змішана забудова), рівномірного або кластерного розміщення вузлів та геометрична перевірка прямої видимості (LoS / NLoS).
- 📶 **Реалістичний радіоканал та інтерференція**: логарифмічна модель загасання сигналу з гаусовим затіненням і втратами на перешкодах, профілі середовища (`ideal`, `noisy`, `dense`, `blocked`), локальне відстеження накладання сигналів у часі та моделювання ефекту захоплення (`Capture Effect`, поріг `6,0 дБ`).
- 🔀 **Взаємозамінні алгоритми маршрутизації**: порівняння класичної топології «Зірка» (LoRaWAN), маршрутизації Дейкстри, базового хвильового алгоритму (`Basic Flooding`) та запропонованої керованої лавинної маршрутизації (`Managed Flooding`) за радіометричним рангом RSSI/SNR (без GNSS) і порогом заряду батареї (`> 20%`).
- ⏱️ **Асинхронний доступ та оптимізації**: незалежні перемикачі для перевірки вільності каналу `LBT-CAD`, режиму періодичного сну `Wake-on-Radio`, адаптивної випадкової затримки (`Backoff`), придушення дублюючих ретрансляцій та регуляторного обмеження `Duty Cycle (1%)`.
- 📊 **Інтерактивна візуалізація та пакетна звітність**: настільний GUI із покроковою анімацією подій, аналізатор динамічної мобільності, веб-дашборд на HTML5 Canvas та CLI-скрипт для масштабованого тестування від 10 до 100 вузлів з автоматичним збереженням графіків.

---

## 🧱 Опис основних класів / файлів

| Клас / Файл | Призначення |
| :--- | :--- |
| `lora_mesh/phy.py` (`LoRaRadioProfile`) | Апаратні параметри трансивера Semtech SX1262; розрахунок `T_sym`, `ToA`, `t_CAD`, довжини преамбули Wake-on-Radio та енерговитрат у 5 режимах. |
| `lora_mesh/geometry.py` (`Point2D`, `Geometry`, `Obstacle`, `Scene`) | Двовимірна сцена, генерація перешкод (`buildings`, `walls`, `mixed`) і вузлів (`uniform`, `clustered`), перевірка перетину променя прямої видимості. |
| `lora_mesh/channel.py` (`LogDistanceChannelModel`, `EnvironmentScenario`, `SignalTracker`) | Модель загасання сигналу, пресети сценаріїв середовища, локальний трекінг зайнятості ефіру для CAD, фіксація колізій та ефекту захоплення (`6,0 дБ`). |
| `lora_mesh/node.py` (`BaseNode`, `DeviceNode`, `GatewayNode`, `NodeMetrics`, `MobilityModel`) | Логіка кінцевих вузлів і шлюзу: заряд батареї, кеш пакетів, радіометричний ранг до шлюзу, облік метрик і стаціонарна/динамічна мобільність. |
| `lora_mesh/network.py` (`LoRaNetwork`) | Агрегація сцени, каналу, стратегії маршрутизації й вузлів; оновлення топології, крок мобільності та експорт стану мережі. |
| `lora_mesh/routing.py` (`StarRoutingStrategy`, `MeshDijkstraRoutingStrategy`, `BasicFloodingStrategy`, `ManagedFloodingStrategy`) | Взаємозамінні стратегії маршрутизації за патерном «Стратегія», включно з керованим флудингом за RSSI/SNR і рівнем заряду акумулятора. |
| `lora_mesh/engine.py` (`SimulationConfig`, `LoRaSimulationEngine`) | Ядро дискретно-подійної симуляції на SimPy: асинхронні процеси вузлів, LBT-CAD, динамічний Backoff, Duty Cycle (1%), Wake-on-Radio та аналітичний підрахунок фонової енергії. |
| `lora_mesh/adapters/` (`base.py`, `desktop.py`, `web.py`) | Патерн «Спостерігач» для візуалізації: структура кадру `NetworkSnapshot`, адаптер Matplotlib (`DesktopMatplotlibAdapter`) та веб-адаптер (`WebVisualAdapter`). |
| `main.py` (`LoRaMeshSim`) | Основний настільний графічний інтерфейс (`Tkinter` + `Matplotlib`), покрокова візуалізація, готові пресети та порівняльні звіти. |
| `visualize_dynamic.py` | Інтерактивний візуалізатор динамічної мобільності: траєкторії руху, ковзний/кумулятивний PDR, зв’язність у часі, гістограми затримок і ретраїв. |
| `web_visualizer.py` | Запуск локального HTTP-сервера з інтерактивною HTML5 Canvas-анімацією симуляції у браузері. |
| `generate_report.py` | Консольний генератор масштабованих експериментів (10–100 вузлів, 3 сценарії) і збереження підсумкових графіків у `report_figures/`. |
| `scene_builder.py`, `simulation_core.py` | Фасадні модулі зворотної сумісності між пакетом `lora_mesh` та скриптами верхнього рівня. |
| `tests/test_lora_mesh.py` | Модульні тести (`unittest`) для перевірки фізичного рівня, геометрії, каналу, вузлів, ядра симуляції та адаптерів. |

---

## ▶️ Як запустити проєкт "з нуля"

### 1. Встановлення інструментів

- **Python 3.10 або новіший** (рекомендовано Python 3.11–3.14) з підтримкою `Tkinter` (входить у стандартний інсталятор Python для Windows).
- **Git** для клонування репозиторію.

### 2. Клонування репозиторію

```bash
git clone https://github.com/JustKovalchuk/LoRaMeshSim.git
cd LoRaMeshSim
```

### 3. Створення віртуального середовища та встановлення залежностей

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Конфігурація параметрів

Проєкт не потребує зовнішніх баз даних або `.env`-файлів. Усі апаратні параметри трансивера **Semtech SX1262** (`SF=9`, `BW=125 кГц`, `CR=4/5`, `P_TX=+17 дБм`, `RSSI_sens=-131 дБм`, струми станів) та перемикачі оптимізацій задаються через графічний інтерфейс, аргументи CLI або клас `SimulationConfig` у `lora_mesh/engine.py`.

### 5. Запуск компонентів проєкту

```bash
# 1. Основний настільний графічний інтерфейс (GUI)
python main.py

# 2. Візуалізатор динамічної мобільності вузлів
python visualize_dynamic.py

# 3. Веб-візуалізатор (відкриває дашборд на http://localhost:8080)
python web_visualizer.py --scenario dense --topology mesh --nodes 30 --obstacles 12

# 4. Автоматизована генерація графіків для розділу 4 (швидкий / повний режим)
python generate_report.py --fast
python generate_report.py --runs 5 --packets 20

# 5. Запуск модульних тестів
python -m unittest discover -s tests -v
```

---

## 🔌 Програмний інтерфейс (Python API), CLI та Web API

### 🐍 Запуск симуляції з Python (Programmatic API)

```python
from lora_mesh import LoRaSimulationEngine, Point2D, Scene, SimulationConfig

gateway = Point2D(0.0, 0.0)
scene = Scene(field_size=6.0, gateway_pos=gateway)
scene.generate_obstacles(count=16, obstacle_type="mixed")
nodes = scene.generate_nodes(count=30, profile="uniform")

cfg = SimulationConfig(
    field_size=6.0,
    packets_per_node=20,
    unit_mode="mAh",
    routing_model="managed_flooding",
    cad_lbt_enabled=True,
    cad_duty_cycling_enabled=True,
    random_backoff_enabled=True,
    rssi_snr_routing_enabled=True,
    battery_threshold_enabled=True,
    duplicate_suppression_enabled=True,
)

engine = LoRaSimulationEngine(config=cfg, gateway_pos=gateway, nodes=nodes, scene=scene)
res = engine.simulate(mode="managed_flooding", scenario_name="dense")

print(f"PDR: {res['pdr']:.1f}% | Колізії: {res['collisions']} | Енергія: {res['energy'][1:].sum():.2f} мА·год")
```

---

### 💻 Приклади CLI для абляційного тестування (`generate_report.py`)

```bash
# Стандартна серія 10..100 вузлів із 5 прогонами на кожну точку
python generate_report.py --runs 5 --packets 20

# Тестування з увімкненим обмеженням Duty Cycle (1%) на вибраних масштабах
python generate_report.py --nodes 10,30,50,100 --duty-cycle

# Абляційний експеримент без LBT-CAD та без придушення дублікатів
python generate_report.py --fast --no-cad-lbt --no-dup-suppression
```

---

### 🌐 Локальний Web API (`web_visualizer.py`)

Після запуску `python web_visualizer.py --port 8080` локальний сервер надає:

- **`GET /`** — інтерактивний веб-інтерфейс на HTML5 Canvas із таймлайном і метриками кадру.
- **`GET /api/data`** — JSON-трасування симуляції (`NetworkSnapshot`):

```json
{
  "initial_state": {
    "mode": "mesh",
    "scenario": "dense",
    "n_nodes": 31,
    "field_size": 6.0
  },
  "frames": [
    {
      "time": 14.825,
      "event": "packet",
      "details": { "node_id": 7, "packet_id": 0, "delivered": true, "attempts": 1 },
      "success_packets": 12,
      "total_packets": 12,
      "pdr": 100.0
    }
  ],
  "results": {
    "pdr": 95.7,
    "avg_delay": 1.05,
    "avg_retry": 0.12,
    "connected_nodes": 29
  }
}
```

---

## 🖱️ Інструкція для користувача

1. **Налаштування оптимізацій (ліва панель, верхній блок)**:
   - Позначте потрібні механізми у секції **«Перемикачі оптимізацій»** (`CAD перед передачею`, `CAD-сон`, `Випадкова затримка`, `Duty Cycle (1%)`, `Фільтр RSSI/SNR`, `Поріг заряду батареї > 20%`, `Придушення дублікатів`).

2. **Конфігурація сцени та трафіку (ліва панель, середній блок)**:
   - Оберіть режим порівняння (`flooding_vs_managed` або `star_vs_mesh`), алгоритм маршрутизації (`managed_flooding`, `basic_flooding`, `balanced`, `min_hops`, `distance_first`), сценарій середовища (`ideal`, `noisy`, `dense`, `blocked`), кількість перешкод і вузлів, режим мобільності (`static` / `dynamic`) та одиниці енергії (`mAh` або `Joules`).

3. **Генерація топології та керування шлюзом**:
   - Натисніть **«Генерувати перешкоди»** та **«Генерувати вузли»** (або скористайтеся вбудованими пресетами «Прихований вузол» / «Лінійна топологія»).
   - Клік лівою кнопкою миші в будь-якій точці правої карти миттєво переміщує базовий шлюз (`Gateway`).

4. **Запуск та аналіз результатів**:
   - **«Запустити симуляцію»** — відкриває вікно порівняння двох алгоритмів із таблицею метрик (`PDR`, колізії, кількість TX, перевірки CAD, енергоспоживання SX1262, топ-3 критичних ретранслятори) та картою маршрутів.
   - **«Покрокова візуалізація (Mesh)»** — відкриває плеєр подій із повзунком часу й кнопками `Prev / Play / Next`.
   - **«Запустити серію (3 сценарії × 15)»** — автоматично проганяє пакет із 15 повторень для `ideal`, `noisy` та `dense` і виводить усереднені результати.

5. **Позначення на карті результатів**:
   - ⭐ **Золота зірка** — базовий шлюз (`Gateway`).
   - 🔵 **Сині вузли** — прямий радіозв’язок зі шлюзом (`Star + Mesh`).
   - 🟢 **Зелені вузли** — підключення через багатохопову Mesh-ретрансляцію.
   - 🔴 **Червоні вузли** — ізольовані вузли без зв’язку (у глибокій радіотіні).
   - 🟥 **Червоні прямокутники** — перешкоди (будівлі та стіни); **зелені стрілки** — маршрути Mesh; **синій пунктир** — прямі канали до шлюзу.
   - 📏 **Розмір кола** пропорційний відносному енергоспоживанню вузла; мітка **`CRITICAL`** позначає 3 найнавантаженіші вузли-ретранслятори.

---

## 📷 Приклади / скриншоти

### Основне вікно графічного інтерфейсу

![Основне вікно симулятора LoRaMeshSim](report_figures/fig3_1_gui_interface.png)

### Деталізована панель перемикачів оптимізацій та параметрів симуляції

![Панель керування симулятора LoRaMeshSim](report_figures/fig3_1_controls_panel.png)

### Вікно результатів симуляції та порівняльних метрик

![Результати симуляції Basic Flooding vs Managed Flooding](report_figures/fig3_1_gui_results.png)

### Візуальне порівняння сценаріїв середовища на полі 6 × 6 км

![Порівняння сценаріїв Ideal, Noisy та Dense](report_figures/fig4_1_scenarios_field.png)

### Узагальнений алгоритм асинхронної обробки подій та механізму CAD

![Блок-схема алгоритму обробки подій та CAD](report_figures/fig3_3_1_algorithm_cad.png)

### Результати масштабування мережі (10–100 вузлів)

| Щільна забудова (PDR) | Енергоспоживання мережі | Кількість колізій в ефірі |
| :---: | :---: | :---: |
| ![PDR у щільній забудові](report_figures/fig3_8_dense_pdr.png) | ![Енергоспоживання мережі](report_figures/fig3_9_energy.png) | ![Кількість колізій](report_figures/fig3_10_collisions.png) |

---

## 🧪 Проблеми і рішення

| Проблема | Рішення |
| :--- | :--- |
| `ModuleNotFoundError: No module named 'simpy'` або `'matplotlib'` | Активувати віртуальне середовище `.venv` та виконати `pip install -r requirements.txt`. |
| `ModuleNotFoundError: No module named '_tkinter'` на Linux | Встановити системний пакет Tkinter: `sudo apt-get install python3-tk`. |
| Некоректне відображення кирилиці в консолі Windows | У скриптах увімкнено `sys.stdout.reconfigure(encoding="utf-8")`; за потреби виконати `chcp 65001` у терміналі. |
| Повільне виконання повної серії `generate_report.py` для 100 вузлів | Використати режим швидкої перевірки `python generate_report.py --fast` або зменшити кількість прогонів прапорцем `--runs 2`. |
| Порт `8080` зайнятий під час запуску `web_visualizer.py` | Передати інший порт через аргумент CLI: `python web_visualizer.py --port 8081`. |

---

## 🧾 Використані джерела / література

- **Semtech Corporation.** *SX1261/2 Long Range, Low Power, sub-GHz RF Transceiver Datasheet (Rev. 2.1)*, 2021.
- **Semtech Corporation.** *AN1200.48: LoRa Modem Designer’s Guide / CAD Application Note*.
- **LoRa Alliance.** *LoRaWAN L2 1.0.4 Specification (TS001-1.0.4)*, 2020.
- **Team SimPy.** *SimPy: Discrete-Event Simulation for Python — Official Documentation* (`https://simpy.readthedocs.io/`).
- **Gamage A. et al.** *LMAC: Efficient Carrier-Sense Multiple Access for LoRa.* Proc. ACM MobiCom, 2020.
- **Pham C.** *Investigating and Experimenting CSMA Channel Access Mechanisms for LoRa IoT Networks.* IEEE WCNC, 2018.
- **Bor M. C. et al.** *Do LoRa Low-Power Wide-Area Networks Scale?* Proc. ACM MSWiM, 2016.
- **Ragnoli M. et al.** *Energy-Optimized Monitoring System for Underground Cave Environments Based on Long Preamble LoRa.* IEEE Access, Vol. 13, 2025.
- **Ковальчук О.** *Розробка симулятора для порівняльної оцінки ефективності мережі LoRa на основі топологій зірка та сітка.* Підстригачівські читання – 2026, Львів, 2026.