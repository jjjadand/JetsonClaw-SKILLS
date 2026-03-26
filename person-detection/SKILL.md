---
name: yolo-person-detection
description: >
  监控摄像头人员检测技能。使用 YOLOv2 TensorRT 引擎持续检测画面中的人员并自动截图保存。
  每当用户发来消息请求查看监控时，获取最新截图，并通过 nanobot 的 `message` 工具把图片作为附件发回当前飞书会话。
user-invocable: false
---

## 概述

检测脚本后台持续运行，自动抓拍检测到人员的画面（带 bbox 和时间戳）。
每次收到用户请求，取最新截图，并调用 nanobot 内置 `message` 工具把图片作为附件发送到当前会话。

## 前置条件

- 不能在 conda base 环境运行（脚本自动检查，违反则报错退出）
- GPU 推理使用系统 Python `/usr/bin/python3`（TensorRT/pycuda 在系统环境）
- `yolo26_fp16.engine` 放在 skill 根目录（与 SKILL.md 同级）

## 每次收到用户消息执行

```
/usr/bin/python3 scripts/run.py
```

返回 JSON：
- `{"ok": true, "path": "<图片绝对路径>", "reply": {"content": "最新监控截图", "media": ["<图片绝对路径>"]}}`
  - 看到 `ok=true` 后，不要只把路径作为文本回复
  - 必须立即调用 nanobot 的 `message` 工具发送附件：
    `message(content=reply.content, media=reply.media)`
  - 不需要自己填写 `channel` 或 `chat_id`，直接发送到当前用户会话
- `{"ok": false, "msg": "no captures yet, detection just started"}` — 检测刚启动还没有截图，回复用户稍后再试
- `{"ok": false, "msg": "engine not found: ..."}` — engine 文件缺失，告知用户放置 engine 文件

## 工作流

1. 调用 `/usr/bin/python3 scripts/run.py`
2. 解析返回 JSON
3. `ok=true`：立即调用 nanobot `message` 工具，参数使用返回值里的 `reply`
4. `message` 调用示例：
   `message(content="最新监控截图", media=["/abs/path/to/latest.jpg"])`
5. 不要自己填写 `channel` 或 `chat_id`；`message` 会使用当前会话上下文
6. 不要只回复图片路径，不要把路径包成 markdown，不要要求用户自己打开文件
7. `ok=false`：将 `msg` 内容回复给用户
