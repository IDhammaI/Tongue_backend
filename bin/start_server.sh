# 正确方式：每个 gunicorn 实例独立绑定 GPU

CUDA_VISIBLE_DEVICES=0 GPU_ID=0 nohup gunicorn -w 1 -b 127.0.0.1:5000 app:app > gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 GPU_ID=1 nohup gunicorn -w 1 -b 127.0.0.1:5001 app:app > gpu1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 GPU_ID=2 nohup gunicorn -w 1 -b 127.0.0.1:5002 app:app > gpu2.log 2>&1 &
