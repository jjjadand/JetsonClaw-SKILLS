#!/usr/bin/env python3
"""
nanobot 每次收到用户消息调用此脚本。
- 检测进程未运行时自动启动（幂等）
- 返回最新截图路径（带 bbox 和时间戳）
- 同时返回可直接传给 nanobot `message` 工具的 reply 结构
输出 JSON: {"ok": true, "path": "...", "reply": {...}} 或 {"ok": false, "msg": "..."}
"""
import os, sys, glob, subprocess, json

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR   = os.path.dirname(SCRIPTS_DIR)
ENGINE_PATH = os.path.join(SKILL_DIR, "yolo26_fp16.engine")
MAIN_SCRIPT = os.path.join(SCRIPTS_DIR, "main.py")
PID_FILE    = os.path.join(SKILL_DIR, ".detection.pid")
LOG_FILE    = os.path.join(SKILL_DIR, "detection.log")
CAPTURE_DIR = os.path.join(SKILL_DIR, "captures")
SYSTEM_PY   = "/usr/bin/python3"


def fail(msg):
    print(json.dumps({"ok": False, "msg": msg}))
    sys.exit(1)


# 拒绝在 conda base 环境运行
if os.environ.get("CONDA_DEFAULT_ENV") == "base":
    fail("must not run in conda base env, run: conda deactivate")

# engine 必须存在
if not os.path.exists(ENGINE_PATH):
    fail(f"engine not found: {ENGINE_PATH}")


def is_running():
    if not os.path.exists(PID_FILE):
        return False
    try:
        pid = int(open(PID_FILE).read().strip())
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, ValueError, OSError):
        return False


# 启动检测进程（幂等）
if not is_running():
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    log_fd = open(LOG_FILE, "a")
    proc = subprocess.Popen(
        [SYSTEM_PY, MAIN_SCRIPT, "--engine", ENGINE_PATH],
        stdout=log_fd, stderr=log_fd,
        start_new_session=True,
        env={**os.environ, "CONDA_DEFAULT_ENV": "", "CONDA_PREFIX": ""},
    )
    open(PID_FILE, "w").write(str(proc.pid))

# 取最新截图
files = glob.glob(os.path.join(CAPTURE_DIR, "*.jpg"))
if not files:
    print(json.dumps({"ok": False, "msg": "no captures yet, detection just started"}))
    sys.exit(0)

latest = max(files, key=os.path.getmtime)
print(json.dumps({
    "ok": True,
    "path": latest,
    "reply": {
        "content": "最新监控截图",
        "media": [latest],
    },
}))
