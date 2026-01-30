#!/bin/bash
echo "正在停止所有 Gunicorn 名为app 实例…"
# 精确匹配包含 app:app 的 gunicorn 进程并优雅退出
pkill -f 'gunicorn.*app:app'
echo "所有 Gunicorn 名为app 实例已停止。"
