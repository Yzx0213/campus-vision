"""Local course launcher. Run from any directory, with no writes into the source package."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import sys
import threading
from urllib.request import build_opener, ProxyHandler
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
HERE = ROOT / ".cache" / "course"
INFO = HERE / "running.json"
STOP = HERE / "stop"
BROWSER = build_opener(ProxyHandler({}))


def init():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.update(CAMPUS_MTMCT_ROOT=str(ROOT), PROJECT_ROOT=str(ROOT),
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      HF_HUB_OFFLINE="1", CUDA_CACHE_PATH=str(ROOT / ".cache/cuda"))
    from src.utils.env_setup import configure_f_drive_env
    configure_f_drive_env(ROOT)
    HERE.mkdir(parents=True, exist_ok=True)


def current():
    try:
        meta = json.loads(INFO.read_bytes())
        if meta["root"] != str(ROOT):
            return None
        url = f"http://{HOST}:{int(meta['port'])}/"
        with BROWSER.open(url+"api/health", timeout=2) as response:
            health = json.load(response)
        if health.get("edition") == "topic5-course-v1" and health.get("instance") == meta.get("instance"):
            return url
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def announce(url, launch):
    print(f"\n校园视迹 · 课程版   {url}\n可按 Ctrl+C 结束服务。\n", flush=True)
    if launch:
        try:
            webbrowser.open(url)
        except (webbrowser.Error, OSError):
            print("请复制上方地址到本机浏览器。", flush=True)


def bind_dashboard(sock, requested):
    """Keep the socket reserved until Uvicorn takes over, even on fallback."""
    # Some Windows configurations assign ports such as 2049 for port 0.
    # A browser can refuse these even when the HTTP health check succeeds.
    primary = (requested,) if requested else ()
    for port in (*primary, *range(18022, 18054), *range(28022, 28054)):
        try:
            sock.bind((HOST, port))
        except OSError:
            continue
        return sock.getsockname()[1]
    raise OSError("本机网页备用端口均不可用，请用 --port 指定可用的网页端口。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8022)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--stop", action="store_true", help="Stop only the server started from this copy.")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("端口须在 0 到 65535 之间，0 表示自动选择。")
    init()
    existing = current()
    if args.stop:
        if existing:
            STOP.write_bytes(INFO.read_bytes())
            print("已请求关闭本机课程版，将等待正在处理的任务完成。")
        else:
            print("本副本当前未启动。")
        return
    if existing:
        announce(existing, not args.no_open)
        return

    import uvicorn
    from web.app import app, INSTANCE

    with socket.socket() as sock:
        port = bind_dashboard(sock, args.port)
        record = json.dumps(dict(port=port, root=str(ROOT), instance=INSTANCE), ensure_ascii=False).encode()

        def watch(server):
            while server.started and not server.should_exit:
                try:
                    if STOP.is_file() and STOP.read_bytes() == record:
                        server.should_exit = True
                        return
                except OSError:
                    pass
                if finished.wait(0.5):
                    return

        class Dashboard(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    INFO.write_bytes(record)
                    threading.Thread(target=watch, args=(self,), daemon=True).start()
                    announce(f"http://{HOST}:{port}/", not args.no_open)

        finished = threading.Event()
        try:
            server = Dashboard(uvicorn.Config(app, host=HOST, port=port, access_log=False))
            if sys.platform == "win32":
                # On Windows 3.12, a browser cancelling a frame request can reset the
                # socket before the proactor detaches it. Keep this HTTP server on
                # a selector loop so shutdown still drains connections and tasks.
                with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                    runner.run(server.serve(sockets=[sock]))
            else:
                server.run(sockets=[sock])
        except KeyboardInterrupt:
            pass
        finally:
            finished.set()
            for p in (INFO, STOP):
                if p.exists() and p.read_bytes() == record:
                    p.unlink()


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        print("当前 Python 环境缺少运行依赖，请按 课程版使用说明.md 安装或选择已有环境。")
        raise SystemExit(str(exc))
