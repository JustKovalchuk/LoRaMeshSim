from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import threading
from typing import Any, Dict, List, Optional
import urllib.parse

from .base import NetworkSnapshot, VisualAdapter


class WebVisualAdapter(VisualAdapter):
    def __init__(self) -> None:
        self.snapshots: list[NetworkSnapshot] = []
        self.initial_state: dict[str, Any] = {}
        self.final_results: dict[str, Any] = {}

    def on_simulation_start(self, initial_state: dict[str, Any]) -> None:
        self.snapshots.clear()
        self.initial_state = initial_state

    def on_frame(self, snapshot: NetworkSnapshot) -> None:
        self.snapshots.append(snapshot)

    def on_simulation_end(self, final_results: dict[str, Any]) -> None:
        self.final_results = final_results

    def get_trace_dict(self) -> dict[str, Any]:
        return {
            "initial_state": self.initial_state,
            "frames": [s.to_dict() for s in self.snapshots],
            "results": {
                "pdr": self.final_results.get("pdr", 0.0),
                "avg_delay": self.final_results.get("avg_delay", 0.0),
                "avg_retry": self.final_results.get("avg_retry", 0.0),
                "connected_nodes": self.final_results.get("connected_nodes", 0),
            },
        }

    def export_json(self, filepath: str) -> None:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.get_trace_dict(), f, indent=2, ensure_ascii=False)

    def serve(self, port: int = 8080, open_browser: bool = True) -> None:
        trace_data = self.get_trace_dict()

        class SimulationHttpHandler(SimpleHTTPRequestHandler):
            def do_GET(handler_self):
                parsed = urllib.parse.urlparse(handler_self.path)
                if parsed.path == "/api/data":
                    payload = json.dumps(trace_data).encode("utf-8")
                    handler_self.send_response(200)
                    handler_self.send_header("Content-Type", "application/json; charset=utf-8")
                    handler_self.send_header("Content-Length", str(len(payload)))
                    handler_self.end_headers()
                    handler_self.wfile.write(payload)
                elif parsed.path in ("/", "/index.html"):
                    html_content = WebVisualAdapter.get_embedded_dashboard_html().encode("utf-8")
                    handler_self.send_response(200)
                    handler_self.send_header("Content-Type", "text/html; charset=utf-8")
                    handler_self.send_header("Content-Length", str(len(html_content)))
                    handler_self.end_headers()
                    handler_self.wfile.write(html_content)
                else:
                    handler_self.send_error(404, "File not found")

            def log_message(handler_self, format, *args):
                pass

        server = HTTPServer(("0.0.0.0", port), SimulationHttpHandler)
        print(f"[*] LoRa Web Visualizer: http://localhost:{port}")

        if open_browser:
            import webbrowser
            threading.Timer(0.8, lambda: webbrowser.open(f"http://localhost:{port}")).start()

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.server_close()

    @staticmethod
    def get_embedded_dashboard_html() -> str:
        """Повертає сучасний адаптивний веб-інтерфейс для візуалізації LoRa Mesh."""
        return """<!DOCTYPE html>
<html lang="uk">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LoRa Mesh & Star Network Web Visualizer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-primary: #0b0f19;
      --bg-card: rgba(18, 24, 38, 0.85);
      --border-color: rgba(255, 255, 255, 0.1);
      --accent-blue: #38bdf8;
      --accent-green: #22c55e;
      --accent-red: #ef4444;
      --accent-gold: #fbbf24;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Outfit', sans-serif;
      background: radial-gradient(circle at 50% 10%, #1e293b 0%, #0b0f19 80%);
      color: var(--text-main);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      overflow-x: hidden;
    }
    header {
      padding: 16px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border-color);
      background: rgba(11, 15, 25, 0.8);
      backdrop-filter: blur(12px);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-icon {
      width: 36px;
      height: 36px;
      background: linear-gradient(135deg, #0284c7, #22c55e);
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      color: white;
      box-shadow: 0 0 16px rgba(56, 189, 248, 0.4);
    }
    .brand-title h1 { font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; }
    .brand-title p { font-size: 0.8rem; color: var(--text-muted); }

    .main-layout {
      flex: 1;
      display: grid;
      grid-template-columns: 1fr 340px;
      gap: 20px;
      padding: 20px;
      max-width: 1600px;
      margin: 0 auto;
      width: 100%;
    }
    .canvas-container {
      position: relative;
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }
    canvas {
      flex: 1;
      width: 100%;
      height: 100%;
      min-height: 540px;
      display: block;
      cursor: crosshair;
    }
    .timeline-bar {
      padding: 14px 20px;
      background: rgba(15, 23, 42, 0.7);
      border-top: 1px solid var(--border-color);
      display: flex;
      align-items: center;
      gap: 16px;
    }
    .btn {
      background: #1e293b;
      color: white;
      border: 1px solid var(--border-color);
      padding: 8px 16px;
      border-radius: 8px;
      font-size: 0.9rem;
      font-family: inherit;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.2s ease;
    }
    .btn:hover { background: #334155; border-color: var(--accent-blue); }
    .btn-primary { background: linear-gradient(135deg, #0284c7, #2563eb); border: none; font-weight: 600; }
    .btn-primary:hover { opacity: 0.95; box-shadow: 0 0 14px rgba(37,99,235,0.5); }

    .slider {
      flex: 1;
      accent-color: var(--accent-blue);
      cursor: pointer;
    }
    .time-badge {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.85rem;
      padding: 4px 10px;
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--border-color);
    }

    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .card {
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 14px;
      padding: 16px;
      box-shadow: 0 8px 24px rgba(0,0,0,0.3);
    }
    .card h3 {
      font-size: 0.95rem;
      font-weight: 600;
      color: var(--accent-blue);
      margin-bottom: 12px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .stat-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .stat-box {
      background: rgba(255, 255, 255, 0.03);
      padding: 10px;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .stat-label { font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase; }
    .stat-value { font-size: 1.25rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; margin-top: 4px; }
    .legend-item {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 0.85rem;
      margin-bottom: 8px;
    }
    .legend-color {
      width: 14px;
      height: 14px;
      border-radius: 4px;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-icon">LoRa</div>
      <div class="brand-title">
        <h1>LoRa Mesh & Star Network Web Visualizer</h1>
        <p>Модульна OOP архітектура для візуалізації симуляції</p>
      </div>
    </div>
    <div id="statusBadge" class="time-badge">Очікування даних...</div>
  </header>

  <div class="main-layout">
    <div class="canvas-container">
      <canvas id="simCanvas"></canvas>
      <div class="timeline-bar">
        <button id="playBtn" class="btn btn-primary">▶ Play</button>
        <button id="prevBtn" class="btn">⏮ Крок</button>
        <button id="nextBtn" class="btn">Крок ⏭</button>
        <input type="range" id="timeSlider" class="slider" min="0" max="0" value="0">
        <div id="stepCounter" class="time-badge">0 / 0</div>
      </div>
    </div>

    <div class="sidebar">
      <div class="card">
        <h3>Метрики кадру</h3>
        <div class="stat-grid">
          <div class="stat-box">
            <div class="stat-label">PDR</div>
            <div id="pdrVal" class="stat-value" style="color: var(--accent-green)">0.0%</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Час (с)</div>
            <div id="timeVal" class="stat-value">0.0</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Доставлено</div>
            <div id="deliveredVal" class="stat-value">0</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Всього пакетів</div>
            <div id="totalVal" class="stat-value">0</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>Легенда топології</h3>
        <div class="legend-item">
          <div class="legend-color" style="background: #fbbf24;"></div>
          <span>★ Gateway (Шлюз)</span>
        </div>
        <div class="legend-item">
          <div class="legend-color" style="background: #38bdf8;"></div>
          <span>● Прямий зв'язок (Star / LoRaWAN)</span>
        </div>
        <div class="legend-item">
          <div class="legend-color" style="background: #22c55e;"></div>
          <span>● Багатострибковий Mesh (Ретранслятор)</span>
        </div>
        <div class="legend-item">
          <div class="legend-color" style="background: #ef4444;"></div>
          <span>● Ізольований вузол (Немає зв'язку)</span>
        </div>
        <div class="legend-item">
          <div class="legend-color" style="background: rgba(239, 68, 68, 0.4); border: 1px solid #ef4444;"></div>
          <span>■ Будівлі / Радіоперешкоди</span>
        </div>
      </div>

      <div class="card">
        <h3>Інформація про подію</h3>
        <div id="eventDetails" style="font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: var(--text-muted); line-height: 1.5;">
          Немає вибраного кадру.
        </div>
      </div>
    </div>
  </div>

  <script>
    let traceData = { frames: [] };
    let currentFrameIdx = 0;
    let isPlaying = false;
    let playTimer = null;

    const canvas = document.getElementById('simCanvas');
    const ctx = canvas.getContext('2d');
    const timeSlider = document.getElementById('timeSlider');
    const playBtn = document.getElementById('playBtn');
    const prevBtn = document.getElementById('prevBtn');
    const nextBtn = document.getElementById('nextBtn');
    const stepCounter = document.getElementById('stepCounter');
    const statusBadge = document.getElementById('statusBadge');
    const pdrVal = document.getElementById('pdrVal');
    const timeVal = document.getElementById('timeVal');
    const deliveredVal = document.getElementById('deliveredVal');
    const totalVal = document.getElementById('totalVal');
    const eventDetails = document.getElementById('eventDetails');

    function resizeCanvas() {
      canvas.width = canvas.parentElement.clientWidth;
      canvas.height = canvas.parentElement.clientHeight - 60;
      renderFrame(currentFrameIdx);
    }
    window.addEventListener('resize', resizeCanvas);

    async function loadData() {
      try {
        const resp = await fetch('/api/data');
        traceData = await resp.json();
        const frames = traceData.frames || [];
        statusBadge.textContent = `Завантажено: ${frames.length} кадрів`;
        timeSlider.max = Math.max(0, frames.length - 1);
        currentFrameIdx = 0;
        resizeCanvas();
      } catch (err) {
        statusBadge.textContent = 'Помилка завантаження даних';
        console.error(err);
      }
    }

    function worldToScreen(wx, wy, fieldSize = 6.0) {
      const padding = 50;
      const w = canvas.width - padding * 2;
      const h = canvas.height - padding * 2;
      const size = Math.min(w, h);
      const cx = canvas.width / 2;
      const cy = canvas.height / 2;

      const scale = size / fieldSize;
      const sx = cx + wx * scale;
      const sy = cy - wy * scale;
      return { x: sx, y: sy, scale };
    }

    function renderFrame(idx) {
      if (!traceData.frames || traceData.frames.length === 0) return;
      const frame = traceData.frames[idx];
      if (!frame) return;

      currentFrameIdx = idx;
      timeSlider.value = idx;
      stepCounter.textContent = `${idx + 1} / ${traceData.frames.length}`;

      pdrVal.textContent = (frame.pdr || 0).toFixed(1) + '%';
      timeVal.textContent = (frame.time || 0).toFixed(2) + 's';
      deliveredVal.textContent = frame.success_packets || 0;
      totalVal.textContent = frame.total_packets || 0;
      eventDetails.innerHTML = `Подія: <b>${frame.event}</b><br>` + JSON.stringify(frame.details, null, 2).replace(/\\n/g, '<br>');

      // Clear Canvas
      ctx.fillStyle = '#0b0f19';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      const fieldSize = 6.0;
      const { scale } = worldToScreen(0, 0, fieldSize);

      // Сітка
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
      ctx.lineWidth = 1;
      const gridSteps = 6;
      for (let i = -gridSteps / 2; i <= gridSteps / 2; i++) {
        const p1 = worldToScreen(i, -fieldSize / 2, fieldSize);
        const p2 = worldToScreen(i, fieldSize / 2, fieldSize);
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();

        const p3 = worldToScreen(-fieldSize / 2, i, fieldSize);
        const p4 = worldToScreen(fieldSize / 2, i, fieldSize);
        ctx.beginPath();
        ctx.moveTo(p3.x, p3.y);
        ctx.lineTo(p4.x, p4.y);
        ctx.stroke();
      }

      // Перешкоди
      const obstacles = frame.obstacles || [];
      ctx.fillStyle = 'rgba(239, 68, 68, 0.35)';
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.8)';
      ctx.lineWidth = 1.5;
      for (const obs of obstacles) {
        const p = worldToScreen(obs.x, obs.y + obs.h, fieldSize);
        const sw = obs.w * scale;
        const sh = obs.h * scale;
        ctx.fillRect(p.x, p.y, sw, sh);
        ctx.strokeRect(p.x, p.y, sw, sh);
      }

      const positions = frame.positions || [];
      const parents = frame.parent || [];
      const directLinks = frame.direct_links || [];

      // Зв'язки Mesh
      for (let i = 1; i < positions.length; i++) {
        const pIdx = parents[i];
        if (pIdx !== -1 && pIdx < positions.length) {
          const from = worldToScreen(positions[i][0], positions[i][1], fieldSize);
          const to = worldToScreen(positions[pIdx][0], positions[pIdx][1], fieldSize);

          ctx.strokeStyle = 'rgba(34, 197, 94, 0.6)';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(from.x, from.y);
          ctx.lineTo(to.x, to.y);
          ctx.stroke();
        }
      }

      // Прямі лінії до шлюзу
      if (positions.length > 0) {
        const gw = worldToScreen(positions[0][0], positions[0][1], fieldSize);
        for (let i = 1; i < positions.length; i++) {
          if (directLinks[i]) {
            const node = worldToScreen(positions[i][0], positions[i][1], fieldSize);
            ctx.setLineDash([4, 4]);
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.3)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(node.x, node.y);
            ctx.lineTo(gw.x, gw.y);
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }
      }

      // Вузли-датчики
      for (let i = 1; i < positions.length; i++) {
        const p = worldToScreen(positions[i][0], positions[i][1], fieldSize);
        const isDirect = directLinks[i];
        const isMesh = parents[i] !== -1;

        let color = '#ef4444';
        if (isDirect && isMesh) color = '#38bdf8';
        else if (isMesh) color = '#22c55e';

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = '#cbd5e1';
        ctx.font = '10px JetBrains Mono';
        ctx.fillText(i, p.x + 8, p.y + 4);
      }

      // Шлюз (Gateway)
      if (positions.length > 0) {
        const gw = worldToScreen(positions[0][0], positions[0][1], fieldSize);
        ctx.fillStyle = '#fbbf24';
        ctx.shadowColor = '#fbbf24';
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(gw.x, gw.y, 11, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;

        ctx.fillStyle = '#0f172a';
        ctx.font = 'bold 10px Outfit';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('GW', gw.x, gw.y);
        ctx.textAlign = 'start';
        ctx.textBaseline = 'alphabetic';
      }
    }

    function togglePlay() {
      isPlaying = !isPlaying;
      playBtn.textContent = isPlaying ? '⏸ Pause' : '▶ Play';
      if (isPlaying) {
        playTimer = setInterval(() => {
          if (currentFrameIdx >= traceData.frames.length - 1) {
            togglePlay();
            return;
          }
          renderFrame(currentFrameIdx + 1);
        }, 120);
      } else {
        clearInterval(playTimer);
      }
    }

    playBtn.addEventListener('click', togglePlay);
    prevBtn.addEventListener('click', () => { if (currentFrameIdx > 0) renderFrame(currentFrameIdx - 1); });
    nextBtn.addEventListener('click', () => { if (currentFrameIdx < traceData.frames.length - 1) renderFrame(currentFrameIdx + 1); });
    timeSlider.addEventListener('input', (e) => renderFrame(parseInt(e.target.value)));

    loadData();
  </script>
</body>
</html>
"""
