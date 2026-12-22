#!/usr/bin/env python3
"""TIER-CD 本地 <-> 服务器同步工具（基于 paramiko SFTP）。

用法：
    python tools/server_sync.py upload [路径 ...]     # 默认上传 models tools train_scripts docs README.md AGENTS.md 等
    python tools/server_sync.py download [路径 ...]   # 默认下载 outputs
    python tools/server_sync.py exec "命令"           # 在服务器项目目录执行命令
    python tools/server_sync.py check                 # 查看连接与远端目录

路径既可以是本地相对路径（相对仓库根目录），也可以是远端路径（download 时）。
默认忽略 .git、__pycache__、.tmp、*.pth/*.pt 等大文件与本地凭据。
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import posixpath
import sys
from pathlib import Path

try:
    import paramiko
except ImportError:  # pragma: no cover
    sys.exit("缺少 paramiko：python -m pip install paramiko")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".vscode" / "sftp.json"

DEFAULT_IGNORE_DIRS = {".git", "__pycache__", ".tmp", ".agent-teams", ".idea", "node_modules", ".mypy_cache", ".pytest_cache"}
DEFAULT_IGNORE_SUFFIX = {".pyc", ".pyo", ".pth", ".pt", ".ckpt", ".onnx", ".engine"}
DEFAULT_IGNORE_FILES = {".vscode/sftp.json", ".DS_Store", "Thumbs.db"}


def load_config() -> dict:
    if not CONFIG.is_file():
        sys.exit(f"找不到服务器配置：{CONFIG}（可从 .vscode/sftp.example.json 复制）")
    with CONFIG.open("r", encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    for key in ("host", "username", "remotePath"):
        if not cfg.get(key):
            sys.exit(f"sftp.json 缺少字段：{key}")
    return cfg


def connect(cfg: dict) -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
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
        kwargs["key_filename"] = os.path.expanduser(cfg["privateKeyPath"])
    client.connect(**kwargs)
    return client


def ignored(rel: str) -> bool:
    rel = rel.replace("\\", "/")
    parts = rel.split("/")
    if any(p in DEFAULT_IGNORE_DIRS for p in parts):
        return True
    if rel in DEFAULT_IGNORE_FILES:
        return True
    if any(fnmatch.fnmatch(rel, pat) for pat in ("*.tfevents.*",)):
        return True
    return Path(rel).suffix in DEFAULT_IGNORE_SUFFIX


def remote_mkdirs(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = remote_dir.strip("/").split("/")
    cur = "/" if remote_dir.startswith("/") else ""
    for part in parts:
        if not part:
            continue
        cur = posixpath.join(cur, part) if cur else part
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def upload(sftp: paramiko.SFTPClient, local: Path, remote: str, dry: bool) -> tuple[int, int]:
    files = ok = 0
    if local.is_file():
        if ignored(local.name):
            return 0, 0
        if not dry:
            remote_mkdirs(sftp, posixpath.dirname(remote))
            sftp.put(str(local), remote)
        print(f"  ↑ {local.relative_to(ROOT)} -> {remote}")
        return 1, 1
    for dirpath, dirnames, filenames in os.walk(local):
        dirnames[:] = [d for d in dirnames if d not in DEFAULT_IGNORE_DIRS]
        for name in filenames:
            full = Path(dirpath) / name
            rel = full.relative_to(local).as_posix()
            if ignored(rel):
                continue
            rpath = posixpath.join(remote, rel)
            files += 1
            if not dry:
                remote_mkdirs(sftp, posixpath.dirname(rpath))
                sftp.put(str(full), rpath)
            ok += 1
    return files, ok


def download(sftp: paramiko.SFTPClient, remote: str, local: Path, dry: bool) -> tuple[int, int]:
    files = ok = 0
    try:
        st = sftp.stat(remote)
    except FileNotFoundError:
        print(f"  ! 远端不存在：{remote}")
        return 0, 0
    if not stat_is_dir(st):
        files += 1
        if not dry:
            local.parent.mkdir(parents=True, exist_ok=True)
            sftp.get(remote, str(local))
            ok += 1
        print(f"  ↓ {remote} -> {local.relative_to(ROOT)}")
        return files, ok
    for entry in sorted(sftp.listdir_attr(remote), key=lambda e: e.filename):
        rpath = posixpath.join(remote, entry.filename)
        rel = entry.filename
        if ignored(rel):
            continue
        child = local / entry.filename
        if stat_is_dir(entry):
            if entry.filename in DEFAULT_IGNORE_DIRS:
                continue
            f2, o2 = download(sftp, rpath, child, dry)
            files += f2
            ok += o2
        else:
            files += 1
            if not dry:
                child.parent.mkdir(parents=True, exist_ok=True)
                sftp.get(rpath, str(child))
            ok += 1
            print(f"  ↓ {rpath} -> {child.relative_to(ROOT)}")
    return files, ok


def stat_is_dir(st) -> bool:
    import stat as stat_mod

    return stat_mod.S_ISDIR(st.st_mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["upload", "download", "exec", "check"])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--remote", default=None, help="覆盖远端项目根目录")
    parser.add_argument("--source-abs", default=None, help="下载时远端绝对源目录（映射到本地 target，如 /home/yqwang/outputs/TIER-CD）")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    remote_root = (args.remote or cfg["remotePath"]).rstrip("/")
    client = connect(cfg)
    try:
        if args.action == "exec":
            if not args.paths:
                sys.exit("exec 需要一个命令参数")
            cmd = f"cd {remote_root} && " + " ".join(args.paths)
            _, stdout, stderr = client.exec_command(cmd)
            sys.stdout.write(stdout.read().decode("utf-8", "replace"))
            sys.stderr.write(stderr.read().decode("utf-8", "replace"))
            return
        sftp = client.open_sftp()
        try:
            if args.action == "check":
                print(f"host={cfg['host']} user={cfg['username']} remote={remote_root}")
                for entry in sorted(sftp.listdir_attr(remote_root), key=lambda e: e.filename):
                    kind = "dir " if stat_is_dir(entry) else "file"
                    print(f"  {kind} {entry.filename}")
                return
            if args.action == "upload":
                targets = args.paths or ["models", "tools", "train_scripts", "docs", "README.md", "AGENTS.md", ".gitignore", ".gitattributes"]
                total = done = 0
                for target in targets:
                    local = (ROOT / target).resolve()
                    if not local.exists():
                        print(f"跳过（本地不存在）：{target}")
                        continue
                    remote = posixpath.join(remote_root, Path(target).as_posix())
                    print(f"上传 {target} -> {remote}")
                    f, o = upload(sftp, local, remote, args.dry_run)
                    total += f
                    done += o
                if not args.dry_run:
                    try:
                        import subprocess
                        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
                        if head:
                            with sftp.open(posixpath.join(remote_root, ".commit"), "w") as fh:
                                fh.write(head + "\n")
                            print(f"写入远端 .commit = {head[:12]}")
                    except Exception as exc:  # noqa: BLE001
                        print(f"跳过 .commit 写入：{exc!r}")
                print(f"完成：{done}/{total} 个文件" + ("（dry-run）" if args.dry_run else ""))
            else:
                targets = args.paths or ["outputs"]
                total = done = 0
                for target in targets:
                    if args.source_abs:
                        remote = args.source_abs.rstrip("/")
                    else:
                        remote = posixpath.join(remote_root, target.lstrip("/"))
                    local = ROOT / target
                    print(f"下载 {remote} -> {local.relative_to(ROOT)}")
                    f, o = download(sftp, remote, local, args.dry_run)
                    total += f
                    done += o
                print(f"完成：{done}/{total} 个文件" + ("（dry-run）" if args.dry_run else ""))
        finally:
            sftp.close()
    finally:
        client.close()


if __name__ == "__main__":
    main()
