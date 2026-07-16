import os
import socket
import subprocess
from typing import Optional
from urllib.parse import urlparse, urlunparse

import yaml


def _is_wsl() -> bool:
    if bool(os.getenv("WSL_DISTRO_NAME")):
        return True
    try:
        with open("/proc/version", "r", encoding="utf-8") as f:
            return "microsoft" in f.read().lower()
    except (FileNotFoundError, OSError):
        return False


def _wsl_windows_host_ip() -> Optional[str]:
    """Best-effort: in WSL2 the Windows host is usually the default gateway."""
    try:
        out = subprocess.check_output(["ip", "route"], text=True)
        for line in out.splitlines():
            if line.startswith("default via "):
                return line.split()[2]
    except Exception:
        return None
    return None


def _tcp_reachable(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _maybe_rewrite_base_url_for_wsl(base_url: str) -> str:
    """
    If running in WSL and the configured base_url points to an unreachable host,
    try rewriting it to the Windows host IP (default gateway). This helps reach
    Windows apps like LM Studio from WSL2.
    """
    if not base_url or not _is_wsl():
        return base_url

    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        return base_url

    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if host is None:
        return base_url

    if _tcp_reachable(host, port):
        return base_url

    win_host = _wsl_windows_host_ip()
    if not win_host or not _tcp_reachable(win_host, port):
        return base_url

    # Preserve scheme, port, and path; replace only hostname.
    new_netloc = f"{win_host}:{port}"
    rewritten = parsed._replace(netloc=new_netloc)
    return urlunparse(rewritten)

def load_config(config_path="config/settings.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rag = (cfg or {}).get("rag") or {}
    if "llm_base_url" in rag and isinstance(rag["llm_base_url"], str):
        rag["llm_base_url"] = _maybe_rewrite_base_url_for_wsl(rag["llm_base_url"])
    if "embedding_base_url" in rag and isinstance(rag["embedding_base_url"], str):
        rag["embedding_base_url"] = _maybe_rewrite_base_url_for_wsl(rag["embedding_base_url"])
    if cfg is not None:
        cfg["rag"] = rag
    return cfg
