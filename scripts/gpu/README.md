# GPU safety and cooldown

- `gpu-limits.sh` / `gpu-limits.service`: set power limit 200 W and max graphics clock 1600 MHz on boot (`/usr/local/sbin/gpu-limits.sh`, enabled as `gpu-limits.service`).
- `gpu_cool.sh` / `gpu-cool.service`: every hour freeze all `avito.train_nn`/`avito.finetune_nn` systemd scopes for 5 minutes to let the GPU rest (`/usr/local/sbin/gpu-cool.sh`, `gpu-cool.service`).

Install on gpu-box:
```bash
scp scripts/gpu/gpu-limits.sh scripts/gpu/gpu_cool.sh root@gpu-box:/usr/local/sbin/
scp scripts/gpu/gpu-limits.service scripts/gpu/gpu-cool.service root@gpu-box:/etc/systemd/system/
ssh root@gpu-box 'chmod +x /usr/local/sbin/gpu-limits.sh /usr/local/sbin/gpu-cool.sh && systemctl daemon-reload && systemctl enable --now gpu-limits.service gpu-cool.service'
```
