#!/usr/bin/env python3
"""Push an authenticated MD5-verified HTTP OTA update to ESP32-S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "local_config.json"
DEFAULT_BIN = ROOT / "build/inference/scale_camera.ino.bin"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def curl_json(url: str, token: str, *, method: str = "GET", extra_args: list[str] | None = None, timeout: int = 15) -> dict:
    cmd = [
        "curl", "-sS", "--fail-with-body", "--noproxy", "*",
        "--max-time", str(timeout),
        "-X", method,
        "--config", "-",
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(url)
    header = json.dumps(f"Authorization: Bearer {token}")
    proc = subprocess.run(cmd, input=f"header = {header}\n", capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"HTTP {method} {url} failed (rc={proc.returncode}): {proc.stdout or proc.stderr}")
    return json.loads(proc.stdout)


def wait_for_online(host: str, token: str, old_partition: str | None, timeout_s: int = 90) -> dict:
    deadline = time.monotonic() + timeout_s
    last_err = None
    time.sleep(2.5)
    while time.monotonic() < deadline:
        try:
            st = curl_json(f"http://{host}/status", token, timeout=5)
            # Ensure we didn't catch the board right before it rebooted
            if st.get("uptime_ms", 999999) < 30000 or (old_partition and st.get("ota_partition") != old_partition):
                return st
        except Exception as exc:
            last_err = exc
        time.sleep(1.5)
    raise RuntimeError(f"Device did not come back online within {timeout_s}s (last error: {last_err})")


def main() -> int:
    p = argparse.ArgumentParser(description="Push HTTP OTA firmware to ESP32-S3 scale camera")
    p.add_argument("--host", help="Override mDNS hostname with the board's LAN IP")
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to compiled .bin firmware")
    p.add_argument("--no-wait", action="store_true", help="Do not wait for reboot verification")
    args = p.parse_args()

    bin_path = args.bin.resolve()
    if not bin_path.exists():
        print(f"ERROR: firmware binary not found: {bin_path}", file=sys.stderr)
        return 1

    cfg = load_config()
    host = args.host or cfg["host"]
    token = cfg["token"]

    data = bin_path.read_bytes()
    size = len(data)
    md5 = hashlib.md5(data).hexdigest()

    print(f"==> Checking current status on http://{host}/status ...")
    before = curl_json(f"http://{host}/status", token, timeout=8)
    old_part = before.get("ota_partition")
    max_bytes = before.get("ota_max_bytes", 0)
    print(
        f"    Before: fw={before.get('fw_version', 'legacy')} "
        f"partition={old_part} -> next={before.get('ota_next_partition')} "
        f"uptime={before.get('uptime_ms')}ms"
    )
    if max_bytes and size > max_bytes:
        print(f"ERROR: firmware size {size} exceeds OTA partition max {max_bytes}", file=sys.stderr)
        return 1

    print(f"==> Uploading {bin_path.name} ({size:,} bytes, md5={md5}) to http://{host}/ota ...")
    t0 = time.monotonic()
    resp = curl_json(
        f"http://{host}/ota",
        token,
        method="POST",
        timeout=120,
        extra_args=[
            "-H", f"X-Firmware-Size: {size}",
            "-H", f"X-Firmware-MD5: {md5}",
            "-F", f"firmware=@{bin_path};type=application/octet-stream",
        ],
    )
    print(f"    Upload response ({time.monotonic() - t0:.1f}s): {json.dumps(resp)}")
    if not resp.get("ok"):
        print("ERROR: OTA failed!", file=sys.stderr)
        return 1

    if args.no_wait:
        return 0

    print("==> Waiting for ESP32-S3 to reboot into new OTA partition ...")
    after = wait_for_online(host, token, old_part)
    print(
        f"✅ OTA verified! fw={after.get('fw_version')} ({after.get('fw_build')}) | "
        f"partition={old_part} -> {after.get('ota_partition')} | "
        f"camera_ok={after.get('camera_ok')} | uptime={after.get('uptime_ms')}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
