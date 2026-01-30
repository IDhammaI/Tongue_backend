#!/bin/bash
echo "正在检查 Gunicorn 实例状态…"

for port in 5000 5001 5002; do
    pids=$(pgrep -f "gunicorn.*127.0.0.1:$port")
    if [ -n "$pids" ]; then
        echo "✅ 端口 $port 对应的 Gunicorn 实例正在运行 (PID: $pids)"
    else
        echo "❌ 端口 $port 对应的 Gunicorn 实例未运行"
    fi
done
