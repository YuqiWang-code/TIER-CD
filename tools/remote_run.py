#!/usr/bin/env python3
"""在服务器上后台启动/管理训练任务（tmux 之外的最简方案）。

用法：
    python tools/remote_run.py start --name run0_baseline --gpu 0 --cmd "python train.py --config configs/run0.yaml"
    python tools/remote_run.py list
    python tools/remote_run.py status --name run0_baseline
    python tools/remote_run.py tail   --name run0_baseline --lines 80
    python tools/remote_run.py stop   --name run0_baseline

日志写到 <remotePath>/logs/<name>.log，PID 写到 logs/<name>.pid。
默认在 tiercd conda 环境中执行。
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

try:
    import paramiko
except ImportError:  # pragma: no cover
    sys.exit("缺少 paramiko：python -m pip install paramiko")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".vscode" / "sftp.json"


def load_config() -> dict:
    with CONFIG.open("r", encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    return cfg


def client_for(cfg: dict) -> paramiko.SSHClient:
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs = dict(
        hostname=cfg["host"],
        port=int(cfg.get("port", 22)),
        username=cfg["username"],
        timeout=20,
        banner_timeout=20,
        auth_timeout=20,
    )
    if cfg.get("password"):
        kwargs["password"] = cfg["password"]
    if cfg.get("privateKeyPath"):
        kwargs["key_filename"] = str(Path(cfg["privateKeyPath"]).expanduser())
    cli.connect(**kwargs)
    return cli


def run(cli: paramiko.SSHClient, cmd: str, check: bool = True) -> tuple[int, str]:
    _, stdout, stderr = cli.exec_command(cmd)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    code = stdout.channel.recv_exit_status()
    if out:
        sys.stdout.write(out)
    if err:
        sys.stderr.write(err)
    if check and code != 0:
        raise SystemExit(f"远端命令失败（exit {code}）：{cmd}")
    return code, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "list", "status", "tail", "stop"])
    parser.add_argument("--name", default=None)
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES，例如 0 或 0,1")
    parser.add_argument("--cmd", default=None, help="要执行的训练/测试命令")
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--env", default="tiercd")
    parser.add_argument("--lines", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config()
    workdir = (args.workdir or cfg["remotePath"]).rstrip("/")
    cli = client_for(cfg)
    try:
        if args.action == "start":
            if not (args.name and args.cmd):
                raise SystemExit("start 需要 --name 与 --cmd")
            log = f"{workdir}/logs/{args.name}.log"
            pidfile = f"{workdir}/logs/{args.name}.pid"
            inner = (
                f"source ~/miniforge3/etc/profile.d/conda.sh && conda activate {args.env} && "
                f"cd {shlex.quote(workdir)} && {args.cmd}"
            )
            launch = (
                f"mkdir -p {shlex.quote(workdir)}/logs; "
                f"cd {shlex.quote(workdir)}; "
                f"CUDA_VISIBLE_DEVICES={args.gpu} nohup setsid bash -lc {shlex.quote(inner)} "
                f"> {shlex.quote(log)} 2>&1 < /dev/null & echo $! > {shlex.quote(pidfile)}; "
                f"sleep 1; cat {shlex.quote(pidfile)}"
            )
            run(cli, launch)
            print(f"\n已启动 {args.name}（GPU {args.gpu}），日志：{log}")
        elif args.action == "list":
            cmd = (
                f"cd {shlex.quote(workdir)} && for f in logs/*.pid; do "
                '[ -f "$f" ] || continue; pid=$(cat "$f"); '
                'printf "%-28s pid=%-8s %s\\n" "$(basename "$f" .pid)" "$pid" '
                '"$(ps -p "$pid" -o etime=,cmd= 2>/dev/null | cut -c1-110 || echo stopped)"; done'
            )
            run(cli, cmd, check=False)
        elif args.action == "status":
            pidfile = f"{workdir}/logs/{args.name}.pid"
            cmd = (
                f"if [ -f {shlex.quote(pidfile)} ]; then pid=$(cat {shlex.quote(pidfile)}); "
                f"ps -p $pid -o pid,etime,pcpu,pmem,cmd --no-headers || echo '已停止'; "
                "else echo '无 PID 记录'; fi"
            )
            run(cli, cmd, check=False)
        elif args.action == "tail":
            cmd = f"tail -n {args.lines} {shlex.quote(workdir)}/logs/{shlex.quote(args.name)}.log"
            run(cli, cmd, check=False)
        else:
            pidfile = f"{workdir}/logs/{args.name}.pid"
            cmd = (
                f"if [ -f {shlex.quote(pidfile)} ]; then pid=$(cat {shlex.quote(pidfile)}); "
                "kill $pid && echo \"已终止 $pid\"; sleep 1; ps -p $pid >/dev/null && echo '仍在运行' || echo '已停止'; "
                "else echo '无 PID 记录'; fi"
            )
            run(cli, cmd, check=False)
    finally:
        cli.close()


if __name__ == "__main__":
    main()
