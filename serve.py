#!/usr/bin/env python3
"""Web dashboard for ArticleScout viral predictor."""

import json
import os
import sys
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

from scan import scan

PORT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8080
DATA_FILE = Path("data") / "scan_cache.json"


def load_results():
    if DATA_FILE.exists():
        with open(DATA_FILE) as f:
            return json.load(f)
    return []


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ArticleScout — Viral Predictor</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #c9d1d9; padding: 20px; }
h1 { font-size: 1.5rem; margin-bottom: 4px; }
.sub { color: #8b949e; font-size: 0.85rem; margin-bottom: 20px; }
.controls { margin-bottom: 16px; display: flex; gap: 8px; align-items: center; }
.btn { background: #238636; color: #fff; border: none; padding: 8px 20px; border-radius: 6px; cursor: pointer; font-size: 0.85rem; }
.btn:hover { background: #2ea043; }
.btn:disabled { background: #484f58; cursor: not-allowed; }
.spinner { display: none; width: 16px; height: 16px; border: 2px solid #484f58; border-top-color: #c9d1d9; border-radius: 50%; animation: spin .6s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px 16px; margin-bottom: 10px; display: flex; gap: 14px; align-items: flex-start; }
.rank { font-size: 1.1rem; font-weight: 700; color: #484f58; min-width: 28px; }
.badge { font-size: 0.7rem; font-weight: 600; padding: 2px 8px; border-radius: 10px; white-space: nowrap; }
.badge-hot { background: #da3633; color: #fff; }
.badge-warm { background: #d29922; color: #fff; }
.badge-cold { background: #21262d; color: #8b949e; }
.score { font-size: 1.3rem; font-weight: 700; min-width: 50px; text-align: right; }
.score-bar { height: 6px; background: #21262d; border-radius: 3px; margin-top: 4px; overflow: hidden; }
.score-fill { height: 100%; border-radius: 3px; transition: width .4s; }
.fill-hot { background: linear-gradient(90deg, #da3633, #f0883e); }
.fill-warm { background: linear-gradient(90deg, #d29922, #e3b341); }
.fill-cold { background: #484f58; }
.body { flex: 1; min-width: 0; }
.title { font-size: 0.95rem; font-weight: 600; color: #58a6ff; text-decoration: none; display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.title:hover { text-decoration: underline; }
.meta { font-size: 0.78rem; color: #8b949e; margin-top: 3px; display: flex; gap: 12px; flex-wrap: wrap; }
.tip { font-size: 0.78rem; color: #7ee787; margin-top: 4px; }
.empty { text-align: center; padding: 40px; color: #484f58; }
</style>
</head>
<body>
<h1>ArticleScout</h1>
<div class="sub">Predicting which Hacker News articles will go viral — before they do.</div>
<div class="controls">
  <button class="btn" id="scanBtn" onclick="triggerScan()">Scan New Articles</button>
  <div class="spinner" id="spinner"></div>
  <span id="status" style="font-size:0.85rem;color:#8b949e"></span>
</div>
<div id="results"></div>
<script>
async function load() {
  const r = await fetch('/api/results');
  const data = await r.json();
  render(data);
}
function badge(p) {
  if (p > 150) return ['badge-hot','VERY HOT'];
  if (p > 50)  return ['badge-warm','WARM'];
  if (p > 20)  return ['badge-cold','LUKEWARM'];
  return ['badge-cold','COLD'];
}
function barClass(p) {
  if (p > 150) return 'fill-hot';
  if (p > 50)  return 'fill-warm';
  return 'fill-cold';
}
function barWidth(p) {
  return Math.min(p / 10, 100);
}
function render(data) {
  const el = document.getElementById('results');
  if (!data.length) {
    el.innerHTML = '<div class="empty">No data yet. Click "Scan New Articles" to start.</div>';
    return;
  }
  el.innerHTML = data.map((r, i) => {
    const [cls, label] = badge(r.predicted);
    const bc = barClass(r.predicted);
    const bw = barWidth(r.predicted);
    const tip = r.suggestions && r.suggestions[0] ? `<div class="tip">${r.suggestions[0]}</div>` : '';
    const contentFlag = r.has_content ? 'article' : 'title-only';
    return `<div class="card">
      <div class="rank">#${i+1}</div>
      <div class="body">
        <a class="title" href="${r.url}" target="_blank">${r.title}</a>
        <div class="meta">
          <span class="badge ${cls}">${label}</span>
          <span>HN: ${r.current_score} upvotes</span>
          <span>${contentFlag}</span>
        </div>
        ${tip}
      </div>
      <div style="min-width:80px">
        <div class="score">${r.predicted}</div>
        <div class="score-bar"><div class="score-fill ${bc}" style="width:${bw}%"></div></div>
      </div>
    </div>`;
  }).join('');
}
async function triggerScan() {
  document.getElementById('scanBtn').disabled = true;
  document.getElementById('spinner').style.display = 'inline-block';
  document.getElementById('status').textContent = 'scanning HN...';
  try {
    const r = await fetch('/api/scan?refresh=1');
    const data = await r.json();
    render(data);
    document.getElementById('status').textContent = `done — ${data.length} articles`;
  } catch(e) {
    document.getElementById('status').textContent = 'error: ' + e.message;
  }
  document.getElementById('spinner').style.display = 'none';
  document.getElementById('scanBtn').disabled = false;
}
load();
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML.encode())
        elif self.path == "/api/results":
            data = load_results()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        elif self.path.startswith("/api/scan"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def run_scan():
                results = scan(30, use_cache=False)
                with open(DATA_FILE, "w") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                self.wfile.write(json.dumps(results).encode())

            t = threading.Thread(target=run_scan, daemon=True)
            t.start()
            t.join()
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)
    print(f"Dashboard: http://localhost:{PORT}")
    HTTPServer(("", PORT), Handler).serve_forever()
