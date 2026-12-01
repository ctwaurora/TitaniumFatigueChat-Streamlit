"""Process-local correction for the verified Windows HTTP CONNECT listener."""
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import requests


OFFICIAL_ENDPOINT = "https://api.deepseek.com/chat/completions"
WRONG_PROXY = "https://127.0.0.1:7897"
HTTP_CONNECT = "http://127.0.0.1:7897"


def configure_deepseek_route():
    # requests also consults Windows Internet Settings when proxy variables are absent.
    cloud = os.environ.get("TFC_DATA_MODE", "").upper() in ("CLOUD", "PAIRED_CLOUD") or (Path(__file__).resolve().parents[1] / "DEPLOY_VERSION.json").is_file()
    if cloud:
        # A desktop loopback proxy is never reachable as the same proxy in Cloud.
        for name in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):
            value = os.environ.get(name)
            if value and urlsplit(value).hostname in ("localhost","127.0.0.1","::1"):
                os.environ.pop(name, None)
        return requests.utils.select_proxy(OFFICIAL_ENDPOINT, requests.utils.get_environ_proxies(OFFICIAL_ENDPOINT))
    proxies = requests.utils.get_environ_proxies(OFFICIAL_ENDPOINT)
    effective = requests.utils.select_proxy(OFFICIAL_ENDPOINT, proxies)
    if sys.platform == "win32" and (effective or "").lower().rstrip("/") == WRONG_PROXY:
        # Preserve other effective transports when adding the first environment override.
        for scheme in ("http", "ftp", "all"):
            if proxies.get(scheme):
                os.environ.setdefault(scheme.upper() + "_PROXY", proxies[scheme])
        os.environ["HTTPS_PROXY"] = HTTP_CONNECT
        if "https_proxy" in os.environ:
            os.environ["https_proxy"] = HTTP_CONNECT
        if not os.environ.get("NO_PROXY") and not os.environ.get("no_proxy"):
            os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
        return HTTP_CONNECT
    return effective
