#!/usr/bin/env python3
"""Deploy a fine-tuned (or base) Qwen3.5 model with vLLM and open a Web Chat UI (or CLI chat).

Examples:
    # Deploy default fine-tuned LIBERO Qwen3.5-0.8B checkpoint with Web UI on :7860
    python3 scripts/chat_vllm.py

    # Deploy a specific checkpoint or the base model for comparison
    python3 scripts/chat_vllm.py --model /home/gaowenbin/workspace/base_models/Qwen3.5-0.8B

    # Faster startup (skip CUDA graph capture) on a specific GPU
    CUDA_VISIBLE_DEVICES=0 python3 scripts/chat_vllm.py --enforce-eager

    # Terminal interactive chat instead of Web UI
    python3 scripts/chat_vllm.py --cli

    # Attach Web UI to an already running vLLM OpenAI server
    python3 scripts/chat_vllm.py --vllm-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import atexit
import html
import http.client
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CANDIDATE_MODELS = [
    "/home/gaowenbin/workspace/trained_models/libero_qwen35_0.8b/final",
    str(REPO_ROOT / "outputs" / "libero_qwen35_0.8b" / "final"),
    str(REPO_ROOT / "outputs" / "libero" / "final"),
]


def detect_default_model() -> str:
    for p in DEFAULT_CANDIDATE_MODELS:
        if os.path.isdir(p):
            return p
    return DEFAULT_CANDIDATE_MODELS[0]


def derive_model_name(model_path: str) -> str:
    p = Path(model_path.rstrip("/"))
    if p.name in {"final", "latest"} or p.name.startswith("checkpoint-"):
        return f"{p.parent.name}/{p.name}"
    return p.name or model_path


def detect_vllm_python(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    env_serve = os.environ.get("SERVE")
    if env_serve and os.access(env_serve, os.X_OK):
        return env_serve

    candidates: list[Path] = []
    envs_dir = Path(os.environ.get("ENVS", str(REPO_ROOT / "envs")))
    candidates.append(envs_dir / "serve" / "bin" / "python")

    conda_bases: list[Path] = []
    if os.environ.get("CONDA_BASE"):
        conda_bases.append(Path(os.environ["CONDA_BASE"]))
    if os.environ.get("CONDA_PREFIX"):
        cp = Path(os.environ["CONDA_PREFIX"])
        candidates.append(cp / "bin" / "python")
        if cp.parent.name == "envs":
            conda_bases.append(cp.parent.parent)
    conda_bin = shutil.which("conda")
    if conda_bin:
        try:
            out = subprocess.check_output([conda_bin, "info", "--base"], text=True, timeout=5).strip()
            if out:
                conda_bases.append(Path(out))
        except Exception:
            pass
    home = Path.home()
    conda_bases.extend([home / "miniconda3", home / "anaconda3", home / "mambaforge", home / "miniforge3"])

    for base in conda_bases:
        candidates.append(base / "envs" / "vllm" / "bin" / "python")

    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)

    return sys.executable


def is_port_in_use(host: str, port: int) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((check_host, port)) == 0


def find_free_port(host: str, start_port: int, max_tries: int = 50) -> int:
    for p in range(start_port, start_port + max_tries):
        if not is_port_in_use(host, p):
            return p
    raise RuntimeError(f"No free port found near {start_port}")


def check_vllm_health(vllm_url: str, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(f"{vllm_url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def fetch_vllm_model_id(vllm_url: str, fallback: str) -> str:
    try:
        req = urllib.request.Request(f"{vllm_url.rstrip('/')}/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data") or []
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
    except Exception:
        pass
    return fallback


SITECUSTOMIZE_CODE = r"""
# Workaround for broken OpenCV (NumPy 1.x ABI) + NumPy 2.x in vLLM envs:
# When `import cv2` fails mid-import, cv2 can leave `.../site-packages/cv2` on sys.path,
# causing `import typing` in spawned EngineCore processes to hit `cv2/typing` and crash.
import os
import sys


def _strip_cv2_paths(paths):
    return [p for p in paths if os.path.basename(os.path.normpath(p)) != "cv2"]


sys.path[:] = _strip_cv2_paths(sys.path)
import typing  # noqa: E402, F401 - lock stdlib typing into sys.modules early

try:
    import multiprocessing.spawn as _mp_spawn

    _orig_get_prep = _mp_spawn.get_preparation_data

    def _clean_get_prep(name):
        data = _orig_get_prep(name)
        if isinstance(data, dict) and "sys_path" in data:
            data["sys_path"] = _strip_cv2_paths(data["sys_path"])
        return data

    _mp_spawn.get_preparation_data = _clean_get_prep

    _orig_prepare = _mp_spawn.prepare

    def _clean_prepare(data):
        if isinstance(data, dict) and "sys_path" in data:
            data["sys_path"] = _strip_cv2_paths(data["sys_path"])
        return _orig_prepare(data)

    _mp_spawn.prepare = _clean_prepare
except Exception:
    pass
""".lstrip()


class VLLMProcessManager:
    def __init__(self, cmd: list[str], env: dict[str, str]) -> None:
        self.cmd = cmd
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._bootstrap_dir: str | None = None

    def start(self) -> None:
        self._bootstrap_dir = tempfile.mkdtemp(prefix="chat_vllm_py_")
        Path(self._bootstrap_dir, "sitecustomize.py").write_text(SITECUSTOMIZE_CODE, encoding="utf-8")
        launch_env = self.env.copy()
        existing_pp = launch_env.get("PYTHONPATH", "")
        launch_env["PYTHONPATH"] = (
            f"{self._bootstrap_dir}{os.pathsep}{existing_pp}" if existing_pp else self._bootstrap_dir
        )
        print(f"[chat_vllm] Launching vLLM:\n  {' '.join(shlex.quote(x) for x in self.cmd)}", flush=True)
        self.proc = subprocess.Popen(
            self.cmd,
            env=launch_env,
            start_new_session=True,
        )

    def wait_until_ready(self, vllm_url: str, timeout: int = 300) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited early with code {self.proc.returncode}")
            if check_vllm_health(vllm_url, timeout=2.0):
                elapsed = time.monotonic() - t0
                print(f"[chat_vllm] vLLM server is ready ({elapsed:.1f}s) at {vllm_url}", flush=True)
                return
            time.sleep(1.5)
        raise TimeoutError(f"vLLM server did not become ready within {timeout}s")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            print("\n[chat_vllm] Stopping vLLM server...", flush=True)
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            else:
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.proc.wait(timeout=5)
                print("[chat_vllm] vLLM server stopped.", flush=True)
        if self._bootstrap_dir and os.path.isdir(self._bootstrap_dir):
            shutil.rmtree(self._bootstrap_dir, ignore_errors=True)
            self._bootstrap_dir = None


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>vLLM 对话测试 — __MODEL_NAME__</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #161922;
    --panel-2: #1d2230;
    --border: #2a3142;
    --text: #e8ecf4;
    --muted: #93a0b8;
    --accent: #4f8cff;
    --accent-hover: #3b7bff;
    --danger: #e5534b;
    --ok: #3fb950;
    --user-bg: #1e3a6e;
    --assistant-bg: #1a1f2c;
    --code-bg: #0b0d13;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 14px; line-height: 1.6;
  }
  .app { display: flex; height: 100vh; overflow: hidden; }

  /* Sidebar */
  .sidebar {
    width: 300px; min-width: 260px; max-width: 340px;
    background: var(--panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; overflow-y: auto;
    padding: 16px; gap: 14px;
  }
  .brand { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.2px; }
  .status-pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; padding: 2px 8px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--ok); }
  .dot.err { background: var(--danger); }

  .model-card {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 12px;
  }
  .model-card .name { font-weight: 600; color: var(--text); word-break: break-all; }
  .model-card .path { color: var(--muted); margin-top: 4px; word-break: break-all; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }

  .section-title {
    font-size: 12px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px;
    display: flex; align-items: center; justify-content: space-between;
  }
  .section { display: flex; flex-direction: column; gap: 8px; }

  .presets { display: flex; flex-wrap: wrap; gap: 6px; }
  .preset-btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 9px; font-size: 12px; cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .preset-btn:hover { border-color: var(--accent); background: #232a3b; }

  textarea.sys-input {
    width: 100%; min-height: 68px; resize: vertical;
    background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; font-size: 12.5px; font-family: inherit;
  }
  textarea.sys-input:focus { outline: none; border-color: var(--accent); }

  .param-row { display: flex; flex-direction: column; gap: 3px; }
  .param-label { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); }
  .param-label span.val { color: var(--text); font-family: ui-monospace, monospace; }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }

  .toggle-row {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12.5px; cursor: pointer;
  }
  .toggle-row input { accent-color: var(--accent); width: 16px; height: 16px; cursor: pointer; }

  .side-actions { display: flex; gap: 8px; margin-top: auto; padding-top: 8px; }
  .btn {
    flex: 1; padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); font-size: 13px; cursor: pointer;
    font-weight: 500; transition: background 0.15s, border-color 0.15s;
  }
  .btn:hover { background: #252c3e; border-color: #3d4760; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn-primary:hover { background: var(--accent-hover); border-color: var(--accent-hover); }
  .btn-danger { background: var(--danger); border-color: var(--danger); color: #fff; }
  .btn-danger:hover { filter: brightness(1.08); }
  .link-btn {
    background: none; border: none; color: var(--accent); cursor: pointer;
    font-size: 11.5px; padding: 0;
  }
  .link-btn:hover { text-decoration: underline; }

  /* Main Chat */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  .topbar {
    height: 52px; padding: 0 20px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel);
  }
  .topbar-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .topbar-title { font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .topbar-stats { font-size: 12px; color: var(--muted); white-space: nowrap; }

  .messages {
    flex: 1; overflow-y: auto; padding: 20px 24px;
    display: flex; flex-direction: column; gap: 16px;
  }
  .empty-state {
    margin: auto; max-width: 560px; text-align: center; color: var(--muted);
    padding: 24px;
  }
  .empty-state h2 { color: var(--text); margin: 0 0 8px 0; font-size: 18px; }
  .empty-state p { margin: 4px 0; font-size: 13.5px; }

  .msg-row { display: flex; flex-direction: column; max-width: 820px; width: 100%; margin: 0 auto; }
  .msg-row.user { align-items: flex-end; }
  .msg-row.assistant { align-items: flex-start; }

  .msg-role { font-size: 11.5px; color: var(--muted); margin-bottom: 4px; padding: 0 4px; }
  .bubble {
    padding: 12px 15px; border-radius: 12px; max-width: 92%;
    word-wrap: break-word; overflow-wrap: anywhere;
    border: 1px solid var(--border);
  }
  .msg-row.user .bubble {
    background: var(--user-bg); border-color: #2b4e8f;
    border-bottom-right-radius: 4px; white-space: pre-wrap;
  }
  .msg-row.assistant .bubble {
    background: var(--assistant-bg); border-bottom-left-radius: 4px; width: fit-content; min-width: 60px;
  }
  .bubble img.msg-img {
    max-width: 260px; max-height: 220px; border-radius: 8px;
    display: block; margin-bottom: 8px; border: 1px solid var(--border);
  }

  .think-box {
    margin-bottom: 10px; border: 1px solid var(--border); border-radius: 8px;
    background: #131722; overflow: hidden;
  }
  .think-box summary {
    padding: 6px 10px; font-size: 12px; color: var(--muted); cursor: pointer;
    user-select: none; list-style: none;
  }
  .think-box summary::-webkit-details-marker { display: none; }
  .think-box .think-content {
    padding: 8px 10px; border-top: 1px solid var(--border);
    font-size: 12.5px; color: #b5bfd3; white-space: pre-wrap;
  }

  .md-content p { margin: 0 0 8px 0; }
  .md-content p:last-child { margin-bottom: 0; }
  .md-content pre {
    background: var(--code-bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; overflow-x: auto;
    margin: 8px 0; font-size: 12.5px; line-height: 1.5;
  }
  .md-content code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: rgba(255,255,255,0.07); padding: 1px 5px; border-radius: 4px; font-size: 12.5px;
  }
  .md-content pre code { background: none; padding: 0; }
  .md-content ul, .md-content ol { margin: 6px 0; padding-left: 20px; }

  .msg-meta {
    margin-top: 4px; font-size: 11px; color: var(--muted); padding: 0 4px;
    display: flex; align-items: center; gap: 10px;
  }
  .badge-warn { color: #f0b429; }
  .badge-err { color: var(--danger); }

  /* Composer */
  .composer-wrap {
    padding: 12px 24px 16px; border-top: 1px solid var(--border);
    background: var(--panel);
  }
  .composer-inner { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 8px; }
  .attachments { display: flex; flex-wrap: wrap; gap: 8px; }
  .attach-chip {
    position: relative; display: inline-flex; align-items: center; gap: 8px;
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 4px 8px 4px 4px;
  }
  .attach-chip img { height: 48px; width: 48px; object-fit: cover; border-radius: 6px; }
  .attach-info { font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; line-height: 1.35; }
  .msg-img-cap { font-size: 11px; color: rgba(232,236,244,0.75); font-family: ui-monospace, monospace; margin: -4px 0 8px 0; }
  .attach-remove {
    position: absolute; top: -6px; right: -6px; width: 18px; height: 18px;
    border-radius: 50%; border: none; background: var(--danger); color: #fff;
    font-size: 11px; line-height: 18px; text-align: center; cursor: pointer; padding: 0;
  }
  .composer-row { display: flex; gap: 8px; align-items: flex-end; }
  .icon-btn {
    width: 40px; height: 40px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); cursor: pointer;
    display: flex; align-items: center; justify-content: center; font-size: 17px;
    flex-shrink: 0;
  }
  .icon-btn:hover { border-color: var(--accent); }
  #promptInput {
    flex: 1; min-height: 40px; max-height: 180px; resize: none;
    background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 12px; font-size: 14px; font-family: inherit; line-height: 1.5;
  }
  #promptInput:focus { outline: none; border-color: var(--accent); }
  #sendBtn {
    height: 40px; padding: 0 18px; border-radius: 10px; flex: 0 0 auto;
  }
  .hint { font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; }

  @media (max-width: 820px) {
    .sidebar { display: none; }
  }
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <h1>vLLM 语言能力测试</h1>
      <span class="status-pill" id="statusPill">
        <span class="dot" id="statusDot"></span>
        <span id="statusText">检测中</span>
      </span>
    </div>

    <div class="model-card">
      <div class="name" id="modelName">__MODEL_NAME__</div>
      <div class="path" id="modelPath">__MODEL_PATH__</div>
    </div>

    <div class="section">
      <div class="section-title"><span>语言能力快捷测试题</span></div>
      <div class="presets" id="presetList"></div>
    </div>

    <div class="section">
      <div class="section-title">
        <span>System Prompt</span>
        <button class="link-btn" id="clearSysBtn" type="button">清空</button>
      </div>
      <textarea class="sys-input" id="systemPrompt">You are a helpful assistant.</textarea>
    </div>

    <div class="section">
      <div class="section-title"><span>生成参数</span></div>
      <label class="toggle-row" title="Qwen3.5 chat_template_kwargs.enable_thinking">
        <span>思考模式 (enable_thinking)</span>
        <input type="checkbox" id="enableThinking" />
      </label>

      <div class="param-row">
        <div class="param-label"><span>Temperature</span><span class="val" id="tempVal">0.70</span></div>
        <input type="range" id="temperature" min="0" max="1.5" step="0.05" value="0.7" />
      </div>

      <div class="param-row">
        <div class="param-label"><span>Top-p</span><span class="val" id="topPVal">0.90</span></div>
        <input type="range" id="topP" min="0.1" max="1.0" step="0.05" value="0.9" />
      </div>

      <div class="param-row">
        <div class="param-label"><span>Max Tokens</span><span class="val" id="maxTokVal">512</span></div>
        <input type="range" id="maxTokens" min="64" max="2048" step="64" value="512" />
      </div>

      <div class="param-row">
        <div class="param-label"><span>Repetition Penalty</span><span class="val" id="repPenVal">1.05</span></div>
        <input type="range" id="repPenalty" min="1.0" max="1.5" step="0.01" value="1.05" />
      </div>
    </div>

    <div class="side-actions">
      <button class="btn" id="clearChatBtn" type="button">清空对话</button>
      <button class="btn" id="exportBtn" type="button">导出 JSON</button>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="topbar-left">
        <span class="topbar-title">对话窗口</span>
        <span class="topbar-stats" id="turnCounter">0 轮对话</span>
      </div>
      <div class="topbar-stats" id="lastStats">就绪</div>
    </header>

    <section class="messages" id="messages">
      <div class="empty-state" id="emptyState">
        <h2>开始测试微调后模型的语言能力</h2>
        <p>直接输入文字，或点击左侧快捷测试题测试常识、推理、翻译、代码和指令遵循能力。</p>
        <p>支持多轮对话，也支持点击 📎 或 Ctrl+V 粘贴图片进行多模态测试。</p>
      </div>
    </section>

    <footer class="composer-wrap">
      <div class="composer-inner">
        <div class="attachments" id="attachments"></div>
        <div class="composer-row">
          <input type="file" id="imageInput" accept="image/*" multiple style="display:none" />
          <button class="icon-btn" id="attachBtn" type="button" title="上传图片（支持多模态测试）">📎</button>
          <textarea id="promptInput" rows="1" placeholder="输入消息... (Enter 发送，Shift+Enter 换行)"></textarea>
          <button class="btn btn-primary" id="sendBtn" type="button">发送</button>
        </div>
        <div class="hint">
          <span>提示：如果微调后模型容易复读或输出乱码，可尝试调低 Temperature 或调高 Repetition Penalty。</span>
          <span>API: vLLM OpenAI Compatible</span>
        </div>
      </div>
    </footer>
  </main>
</div>

<script>
const MODEL_NAME = __MODEL_NAME_JSON__;
const TARGET_IMAGE_PIXELS = __IMAGE_PIXELS__;

const PRESETS = [
  { label: "打招呼", text: "你好，请用中文介绍一下你自己。" },
  { label: "常识问答", text: "请用简洁通俗的语言解释一下为什么天空是蓝色的。" },
  { label: "逻辑推理", text: "小明比小红高，小刚比小红矮。请问三人中谁最高、谁最矮？请一步步说明理由。" },
  { label: "数学计算", text: "一个笼子里有鸡和兔共35只，脚共有94只，请问鸡和兔各有多少只？请列出计算过程。" },
  { label: "中英翻译", text: "请把下面这句话翻译成自然地道的英文：机器人不仅需要精准的动作控制，还需要保留强大的语言理解能力。" },
  { label: "代码能力", text: "请用 Python 写一个快速排序函数，并给出一个简单的测试示例。" },
  { label: "指令遵循", text: "请用恰好3个要点总结深度学习中防止过拟合的常见方法，每个要点不超过20个字。" },
  { label: "英文问答", text: "Explain the difference between supervised learning and reinforcement learning in 3 short sentences." },
];

let conversation = []; // [{role, text, images: [{url, info}], rawContent, reasoning, meta}]
let pendingImages = []; // [{url, info}]
let currentAbort = null;

const elMessages = document.getElementById("messages");
const elEmpty = document.getElementById("emptyState");
const elPrompt = document.getElementById("promptInput");
const elSend = document.getElementById("sendBtn");
const elAttachments = document.getElementById("attachments");
const elImageInput = document.getElementById("imageInput");
const elTurnCounter = document.getElementById("turnCounter");
const elLastStats = document.getElementById("lastStats");

// Bind sliders
function bindSlider(id, valId, fmt) {
  const el = document.getElementById(id);
  const out = document.getElementById(valId);
  const update = () => { out.textContent = fmt(parseFloat(el.value)); };
  el.addEventListener("input", update);
  update();
}
bindSlider("temperature", "tempVal", v => v.toFixed(2));
bindSlider("topP", "topPVal", v => v.toFixed(2));
bindSlider("maxTokens", "maxTokVal", v => String(Math.round(v)));
bindSlider("repPenalty", "repPenVal", v => v.toFixed(2));

// Render preset buttons
const presetList = document.getElementById("presetList");
PRESETS.forEach(p => {
  const b = document.createElement("button");
  b.className = "preset-btn";
  b.type = "button";
  b.textContent = p.label;
  b.title = p.text;
  b.addEventListener("click", () => {
    elPrompt.value = p.text;
    autoResize();
    elPrompt.focus();
  });
  presetList.appendChild(b);
});

document.getElementById("clearSysBtn").addEventListener("click", () => {
  document.getElementById("systemPrompt").value = "";
});

document.getElementById("clearChatBtn").addEventListener("click", () => {
  if (currentAbort) currentAbort.abort();
  conversation = [];
  pendingImages = [];
  renderAttachments();
  renderAllMessages();
  elLastStats.textContent = "已清空";
});

document.getElementById("exportBtn").addEventListener("click", () => {
  const payload = {
    model: MODEL_NAME,
    exported_at: new Date().toISOString(),
    system_prompt: document.getElementById("systemPrompt").value,
    messages: conversation.map(m => ({ role: m.role, text: m.text, reasoning: m.reasoning || "", meta: m.meta || "" })),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `chat_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

// Health polling
async function refreshHealth() {
  const dot = document.getElementById("statusDot");
  const txt = document.getElementById("statusText");
  try {
    const res = await fetch("/api/info");
    const info = await res.json();
    if (info.healthy) {
      dot.className = "dot ok";
      txt.textContent = "在线";
    } else {
      dot.className = "dot err";
      txt.textContent = "离线";
    }
  } catch {
    dot.className = "dot err";
    txt.textContent = "断开";
  }
}
refreshHealth();
setInterval(refreshHealth, 10000);

// Image upload & paste
document.getElementById("attachBtn").addEventListener("click", () => elImageInput.click());
elImageInput.addEventListener("change", () => {
  Array.from(elImageInput.files || []).forEach(addImageFile);
  elImageInput.value = "";
});
elPrompt.addEventListener("paste", e => {
  const items = e.clipboardData?.items || [];
  for (const it of items) {
    if (it.type.startsWith("image/")) {
      const f = it.getAsFile();
      if (f) addImageFile(f);
    }
  }
});

function addImageFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    const rawDataUrl = reader.result;
    if (!TARGET_IMAGE_PIXELS || TARGET_IMAGE_PIXELS <= 0) {
      pendingImages.push({ url: rawDataUrl, info: file.name || "原图" });
      renderAttachments();
      return;
    }
    const img = new Image();
    img.onload = () => {
      const origW = img.naturalWidth || img.width;
      const origH = img.naturalHeight || img.height;
      const origPixels = Math.max(1, origW * origH);
      const scale = Math.sqrt(TARGET_IMAGE_PIXELS / origPixels);
      let newW = Math.max(1, Math.round(origW * scale));
      let newH = Math.max(1, Math.round(origH * scale));
      while (newW * newH > TARGET_IMAGE_PIXELS && (newW > 1 || newH > 1)) {
        if (newW >= newH && newW > 1) newW -= 1;
        else if (newH > 1) newH -= 1;
        else break;
      }
      const canvas = document.createElement("canvas");
      canvas.width = newW;
      canvas.height = newH;
      const ctx = canvas.getContext("2d");
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(img, 0, 0, newW, newH);
      const resizedUrl = canvas.toDataURL("image/png");
      pendingImages.push({
        url: resizedUrl,
        info: `${origW}×${origH} → ${newW}×${newH} (${newW * newH} px)`,
      });
      renderAttachments();
    };
    img.onerror = () => {
      pendingImages.push({ url: rawDataUrl, info: file.name || "原图" });
      renderAttachments();
    };
    img.src = rawDataUrl;
  };
  reader.readAsDataURL(file);
}

function renderAttachments() {
  elAttachments.innerHTML = "";
  pendingImages.forEach((item, idx) => {
    const chip = document.createElement("div");
    chip.className = "attach-chip";
    const img = document.createElement("img");
    img.src = item.url;
    const info = document.createElement("div");
    info.className = "attach-info";
    info.textContent = item.info || "";
    const rm = document.createElement("button");
    rm.className = "attach-remove";
    rm.type = "button";
    rm.textContent = "×";
    rm.onclick = () => {
      pendingImages.splice(idx, 1);
      renderAttachments();
    };
    chip.appendChild(img);
    if (item.info) chip.appendChild(info);
    chip.appendChild(rm);
    elAttachments.appendChild(chip);
  });
}

// Auto-resize textarea
function autoResize() {
  elPrompt.style.height = "auto";
  elPrompt.style.height = Math.min(elPrompt.scrollHeight, 180) + "px";
}
elPrompt.addEventListener("input", autoResize);
elPrompt.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!currentAbort) sendMessage();
  }
});

elSend.addEventListener("click", () => {
  if (currentAbort) {
    currentAbort.abort();
  } else {
    sendMessage();
  }
});

// Safe minimal Markdown renderer
function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function renderMarkdown(text) {
  if (!text) return "";
  const blocks = [];
  let src = text.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(`<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });
  src = escapeHtml(src);
  src = src.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  src = src.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  src = src.replace(/\n/g, "<br>");
  src = src.replace(/@@CODEBLOCK_(\d+)@@/g, (_, i) => blocks[Number(i)]);
  return src;
}

// Split <think>...</think> from raw content if present
function splitThink(rawText, explicitReasoning) {
  let reasoning = explicitReasoning || "";
  let answer = rawText || "";
  const openTag = "<think>";
  const closeTag = "</think>";
  const start = answer.indexOf(openTag);
  if (start !== -1) {
    const end = answer.indexOf(closeTag, start + openTag.length);
    if (end !== -1) {
      const inner = answer.slice(start + openTag.length, end).trim();
      reasoning = reasoning ? (reasoning + "\n" + inner) : inner;
      answer = (answer.slice(0, start) + answer.slice(end + closeTag.length)).trimStart();
    } else {
      const inner = answer.slice(start + openTag.length).trim();
      reasoning = reasoning ? (reasoning + "\n" + inner) : inner;
      answer = answer.slice(0, start).trim();
    }
  }
  return { reasoning, answer };
}

function createMessageElement(msg) {
  const row = document.createElement("div");
  row.className = `msg-row ${msg.role}`;

  const role = document.createElement("div");
  role.className = "msg-role";
  role.textContent = msg.role === "user" ? "你" : MODEL_NAME;
  row.appendChild(role);

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (msg.role === "user") {
    (msg.images || []).forEach(item => {
      const url = typeof item === "string" ? item : item.url;
      const capText = typeof item === "string" ? "" : (item.info || "");
      const img = document.createElement("img");
      img.className = "msg-img";
      img.src = url;
      bubble.appendChild(img);
      if (capText) {
        const cap = document.createElement("div");
        cap.className = "msg-img-cap";
        cap.textContent = capText;
        bubble.appendChild(cap);
      }
    });
    const txt = document.createElement("div");
    txt.textContent = msg.text;
    bubble.appendChild(txt);
  } else {
    updateAssistantBubble(bubble, msg);
  }

  row.appendChild(bubble);

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.innerHTML = msg.metaHtml || "";
  row.appendChild(meta);

  return { row, bubble, meta };
}

function updateAssistantBubble(bubble, msg) {
  bubble.innerHTML = "";
  const { reasoning, answer } = splitThink(msg.rawText || "", msg.explicitReasoning || "");
  msg.reasoning = reasoning;
  msg.text = answer;

  if (reasoning) {
    const det = document.createElement("details");
    det.className = "think-box";
    if (!answer) det.open = true;
    const sum = document.createElement("summary");
    sum.textContent = answer ? "思考过程（点击展开/收起）" : "思考中...";
    const body = document.createElement("div");
    body.className = "think-content";
    body.textContent = reasoning;
    det.appendChild(sum);
    det.appendChild(body);
    bubble.appendChild(det);
  }

  const content = document.createElement("div");
  content.className = "md-content";
  if (answer) {
    content.innerHTML = renderMarkdown(answer);
  } else if (!reasoning) {
    content.innerHTML = msg.streaming ? '<span style="color:var(--muted)">生成中...</span>' : '<span style="color:var(--muted)">(空输出)</span>';
  }
  bubble.appendChild(content);
}

function renderAllMessages() {
  elMessages.innerHTML = "";
  if (conversation.length === 0) {
    elMessages.appendChild(elEmpty);
    elTurnCounter.textContent = "0 轮对话";
    return;
  }
  conversation.forEach(m => {
    const { row } = createMessageElement(m);
    elMessages.appendChild(row);
  });
  const turns = conversation.filter(m => m.role === "user").length;
  elTurnCounter.textContent = `${turns} 轮对话`;
  elMessages.scrollTop = elMessages.scrollHeight;
}

function buildApiMessages() {
  const apiMsgs = [];
  const sys = document.getElementById("systemPrompt").value.trim();
  if (sys) apiMsgs.push({ role: "system", content: sys });

  for (const m of conversation) {
    if (m.role === "user") {
      if (m.images && m.images.length > 0) {
        const parts = m.images.map(item => ({
          type: "image_url",
          image_url: { url: typeof item === "string" ? item : item.url },
        }));
        if (m.text) parts.push({ type: "text", text: m.text });
        apiMsgs.push({ role: "user", content: parts });
      } else {
        apiMsgs.push({ role: "user", content: m.text });
      }
    } else if (m.role === "assistant") {
      apiMsgs.push({ role: "assistant", content: m.text || m.rawText || "" });
    }
  }
  return apiMsgs;
}

function setStreamingUI(isStreaming) {
  if (isStreaming) {
    elSend.textContent = "停止";
    elSend.className = "btn btn-danger";
  } else {
    elSend.textContent = "发送";
    elSend.className = "btn btn-primary";
  }
}

async function sendMessage() {
  const text = elPrompt.value.trim();
  if (!text && pendingImages.length === 0) return;

  if (elEmpty.parentNode === elMessages) elEmpty.remove();

  const userMsg = { role: "user", text, images: [...pendingImages] };
  conversation.push(userMsg);
  elMessages.appendChild(createMessageElement(userMsg).row);

  elPrompt.value = "";
  pendingImages = [];
  renderAttachments();
  autoResize();

  const apiMessages = buildApiMessages();

  const assistantMsg = {
    role: "assistant",
    rawText: "",
    explicitReasoning: "",
    text: "",
    reasoning: "",
    streaming: true,
    metaHtml: "",
  };
  conversation.push(assistantMsg);
  const { row, bubble, meta } = createMessageElement(assistantMsg);
  elMessages.appendChild(row);

  const turns = conversation.filter(m => m.role === "user").length;
  elTurnCounter.textContent = `${turns} 轮对话`;
  elMessages.scrollTop = elMessages.scrollHeight;

  const payload = {
    model: MODEL_NAME,
    messages: apiMessages,
    temperature: parseFloat(document.getElementById("temperature").value),
    top_p: parseFloat(document.getElementById("topP").value),
    max_tokens: parseInt(document.getElementById("maxTokens").value, 10),
    repetition_penalty: parseFloat(document.getElementById("repPenalty").value),
    stream: true,
    stream_options: { include_usage: true },
    chat_template_kwargs: {
      enable_thinking: document.getElementById("enableThinking").checked,
    },
  };

  currentAbort = new AbortController();
  setStreamingUI(true);

  const t0 = performance.now();
  let firstTokMs = null;
  let chunkCount = 0;
  let usage = null;
  let finishReason = null;

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: currentAbort.signal,
    });

    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errText}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const dataStr = line.slice(5).trim();
        if (!dataStr || dataStr === "[DONE]") continue;

        let obj;
        try {
          obj = JSON.parse(dataStr);
        } catch {
          continue;
        }
        if (obj.usage) usage = obj.usage;
        const choice = obj.choices && obj.choices[0];
        if (!choice) continue;
        if (choice.finish_reason) finishReason = choice.finish_reason;

        const delta = choice.delta || {};
        const rPiece = delta.reasoning_content || delta.reasoning || "";
        const cPiece = delta.content || "";
        if (rPiece || cPiece) {
          if (firstTokMs === null) firstTokMs = performance.now() - t0;
          chunkCount += 1;
          assistantMsg.explicitReasoning += rPiece;
          assistantMsg.rawText += cPiece;
          updateAssistantBubble(bubble, assistantMsg);
          elMessages.scrollTop = elMessages.scrollHeight;
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      finishReason = "stopped";
    } else {
      assistantMsg.metaHtml = `<span class="badge-err">错误: ${escapeHtml(err.message)}</span>`;
      meta.innerHTML = assistantMsg.metaHtml;
    }
  } finally {
    assistantMsg.streaming = false;
    updateAssistantBubble(bubble, assistantMsg);

    const totalSec = Math.max((performance.now() - t0) / 1000, 0.001);
    const outToks = usage?.completion_tokens ?? chunkCount;
    const tps = outToks / totalSec;
    const ttftStr = firstTokMs !== null ? `TTFT ${(firstTokMs / 1000).toFixed(2)}s` : "";
    let reasonTag = "";
    if (finishReason === "length") {
      reasonTag = '<span class="badge-warn">达到 max_tokens 上限 (未自然结束)</span>';
    } else if (finishReason === "stopped") {
      reasonTag = '<span class="badge-warn">已手动停止</span>';
    } else if (finishReason) {
      reasonTag = `<span>finish: ${escapeHtml(finishReason)}</span>`;
    }

    if (!assistantMsg.metaHtml) {
      const parts = [`${outToks} tokens`, `${tps.toFixed(1)} tok/s`, `${totalSec.toFixed(2)}s`];
      if (ttftStr) parts.push(ttftStr);
      if (usage?.prompt_tokens != null) parts.push(`prompt: ${usage.prompt_tokens}`);
      assistantMsg.metaHtml = parts.map(escapeHtml).join(" · ") + (reasonTag ? " · " + reasonTag : "");
      meta.innerHTML = assistantMsg.metaHtml;
      elLastStats.textContent = `${outToks} tokens · ${tps.toFixed(1)} tok/s`;
    }

    currentAbort = null;
    setStreamingUI(false);
    elPrompt.focus();
  }
}
</script>
</body>
</html>
"""


def make_handler(vllm_url: str, model_name: str, model_path: str, image_pixels: int = 65536):
    parsed = urllib.parse.urlparse(vllm_url)
    upstream_host = parsed.hostname or "127.0.0.1"
    upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    use_https = parsed.scheme == "https"

    html_bytes = (
        HTML_TEMPLATE.replace("__MODEL_NAME_JSON__", json.dumps(model_name, ensure_ascii=False))
        .replace("__IMAGE_PIXELS__", str(int(image_pixels)))
        .replace("__MODEL_NAME__", html.escape(model_name))
        .replace("__MODEL_PATH__", html.escape(model_path))
        .encode("utf-8")
    )

    class ChatUIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            # Keep terminal output clean; only log errors.
            pass

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/info":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "model_name": model_name,
                        "model_path": model_path,
                        "vllm_url": vllm_url,
                        "healthy": check_vllm_health(vllm_url, timeout=1.5),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(content_len)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid request body: {exc}"})
                return

            conn_cls = http.client.HTTPSConnection if use_https else http.client.HTTPConnection
            conn = conn_cls(upstream_host, upstream_port, timeout=300)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                    },
                )
                resp = conn.getresponse()
                if resp.status != 200:
                    err_body = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return

                content_type = resp.getheader("Content-Type", "text/event-stream; charset=utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # Browser aborted the stream (user clicked Stop).
                pass
            except Exception as exc:
                try:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"vLLM upstream error: {exc}"})
                except Exception:
                    pass
            finally:
                conn.close()

    return ChatUIHandler


def run_cli_chat(vllm_url: str, model_name: str) -> None:
    parsed = urllib.parse.urlparse(vllm_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection

    system_prompt = "You are a helpful assistant."
    temperature = 0.7
    max_tokens = 512
    enable_thinking = False
    history: list[dict[str, str]] = []

    print(
        f"\n================ Terminal Chat ({model_name}) ================\n"
        "命令: /clear 清空历史 | /think on|off 切换思考模式 | /temp <值> | /sys <内容> | /exit 退出\n",
        flush=True,
    )

    while True:
        try:
            user_input = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input == "/clear":
            history.clear()
            print("[已清空对话历史]")
            continue
        if user_input.startswith("/think"):
            arg = user_input[6:].strip().lower()
            enable_thinking = arg in ("on", "1", "true")
            print(f"[enable_thinking = {enable_thinking}]")
            continue
        if user_input.startswith("/temp"):
            try:
                temperature = float(user_input[5:].strip())
                print(f"[temperature = {temperature}]")
            except ValueError:
                print("[用法: /temp 0.7]")
            continue
        if user_input.startswith("/sys"):
            system_prompt = user_input[4:].strip()
            print(f"[system_prompt = {system_prompt!r}]")
            continue

        history.append({"role": "user", "content": user_input})
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + history
        body = json.dumps(
            {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "top_p": 0.9,
                "max_tokens": max_tokens,
                "repetition_penalty": 1.05,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
        ).encode("utf-8")

        print(f"\n{model_name}> ", end="", flush=True)
        t0 = time.perf_counter()
        chunks = 0
        answer = []
        finish_reason = None

        conn = conn_cls(host, port, timeout=300)
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                print(f"\n[HTTP {resp.status}] {resp.read().decode('utf-8', errors='replace')}")
                history.pop()
                continue
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                obj = json.loads(data)
                choice = (obj.get("choices") or [{}])[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if piece:
                    print(piece, end="", flush=True)
                    chunks += 1
                c_piece = delta.get("content") or ""
                if c_piece:
                    print(c_piece, end="", flush=True)
                    answer.append(c_piece)
                    chunks += 1
        except KeyboardInterrupt:
            print("\n[已中断]")
        finally:
            conn.close()

        elapsed = max(time.perf_counter() - t0, 1e-3)
        print(f"\n  [{chunks} chunks · {chunks / elapsed:.1f}/s · finish={finish_reason}]", flush=True)
        history.append({"role": "assistant", "content": "".join(answer)})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deploy a Qwen3.5 checkpoint via vLLM and open an interactive chat dialog.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model",
        default=detect_default_model(),
        help="Path to fine-tuned or base HuggingFace model directory",
    )
    p.add_argument("--served-model-name", default=None, help="Model display/API name")
    p.add_argument("--vllm-python", default=None, help="Python executable in the vLLM environment")
    p.add_argument("--vllm-url", default=None, help="Attach to an existing vLLM server URL instead of launching one")
    p.add_argument("--vllm-host", default="127.0.0.1", help="Host for the launched vLLM API server")
    p.add_argument("--vllm-port", type=int, default=None, help="Port for the launched vLLM API server (default: auto from 8000)")
    p.add_argument("--ui-host", default="0.0.0.0", help="Host for the Web Chat UI server")
    p.add_argument("--ui-port", type=int, default=7860, help="Port for the Web Chat UI server")
    p.add_argument("--gpu-mem", "--gpu-memory-utilization", dest="gpu_mem", type=float, default=0.35,
                   help="vLLM --gpu-memory-utilization (default: 0.35, safe for 0.8B on 24GB GPU)")
    p.add_argument("--max-model-len", type=int, default=4096, help="vLLM --max-model-len (default: 4096)")
    p.add_argument("--image-pixels", type=int, default=65536,
                   help="Auto-resize uploaded images and set vLLM mm_processor_kwargs pixel budget (default: 65536; 0 to disable)")
    p.add_argument("--dtype", default="bfloat16", help="vLLM --dtype (default: bfloat16)")
    p.add_argument("--tp", "--tensor-parallel-size", dest="tp", type=int, default=1, help="Tensor parallel size")
    p.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture for faster startup")
    p.add_argument("--vllm-extra-args", default="", help="Extra args appended to vLLM api_server")
    p.add_argument("--startup-timeout", type=int, default=300, help="Seconds to wait for vLLM startup")
    p.add_argument("--cli", action="store_true", help="Use terminal interactive chat instead of Web UI")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manager: VLLMProcessManager | None = None

    if args.vllm_url:
        vllm_url = args.vllm_url.rstrip("/")
        if not check_vllm_health(vllm_url, timeout=3.0):
            print(f"[chat_vllm] Warning: {vllm_url}/health did not respond 200 yet.", file=sys.stderr)
        model_name = args.served_model_name or fetch_vllm_model_id(vllm_url, derive_model_name(args.model))
        model_path = args.model
    else:
        model_path = os.path.abspath(args.model)
        if not os.path.isdir(model_path):
            print(f"[chat_vllm] Error: model directory not found: {model_path}", file=sys.stderr)
            sys.exit(1)

        vllm_python = detect_vllm_python(args.vllm_python)
        vllm_port = args.vllm_port if args.vllm_port is not None else find_free_port(args.vllm_host, 8000)
        model_name = args.served_model_name or derive_model_name(model_path)
        vllm_url = f"http://{args.vllm_host}:{vllm_port}"

        cmd = [
            vllm_python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model_path,
            "--served-model-name",
            model_name,
            "--host",
            args.vllm_host,
            "--port",
            str(vllm_port),
            "--dtype",
            args.dtype,
            "--max-model-len",
            str(args.max_model_len),
            "--gpu-memory-utilization",
            str(args.gpu_mem),
            "--tensor-parallel-size",
            str(args.tp),
        ]
        if args.image_pixels and args.image_pixels > 0:
            mm_kwargs = json.dumps({"size": {"shortest_edge": args.image_pixels, "longest_edge": args.image_pixels}})
            cmd.extend(["--mm-processor-kwargs", mm_kwargs])
        if args.enforce_eager:
            cmd.append("--enforce-eager")
        if args.vllm_extra_args:
            cmd.extend(shlex.split(args.vllm_extra_args))

        env = os.environ.copy()
        # Avoid FlashInfer sampling JIT issues (same workaround as scripts/eval.sh).
        env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

        manager = VLLMProcessManager(cmd, env)
        atexit.register(manager.stop)

        def _handle_signal(signum, _frame):
            manager.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        manager.start()
        manager.wait_until_ready(vllm_url, timeout=args.startup_timeout)

    if args.cli:
        run_cli_chat(vllm_url, model_name)
        return

    ui_port = args.ui_port
    if is_port_in_use(args.ui_host, ui_port):
        alt = find_free_port(args.ui_host, ui_port + 1)
        print(f"[chat_vllm] Port {ui_port} is busy, switching Web UI to port {alt}", flush=True)
        ui_port = alt

    handler_cls = make_handler(vllm_url, model_name, model_path, image_pixels=args.image_pixels)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.ui_host, ui_port), handler_cls)
    server.daemon_threads = True

    print(
        "\n=================================================================\n"
        f"  模型名称 : {model_name}\n"
        f"  模型路径 : {model_path}\n"
        f"  vLLM API : {vllm_url}/v1\n"
        f"  对话页面 : http://127.0.0.1:{ui_port}\n"
        "  (若在远程服务器运行，请用 SSH 转发端口: ssh -L "
        f"{ui_port}:127.0.0.1:{ui_port} <user>@<host>)\n"
        "  按 Ctrl+C 同时关闭对话页面与 vLLM 服务\n"
        "=================================================================\n",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
