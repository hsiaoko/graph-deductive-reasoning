#!/usr/bin/env python3
"""Run a process group with observable RSS and wall-time guards."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def group_rss_kib(pgid):
    result = subprocess.run(["ps", "-eo", "pgid=,rss="], check=True,
                            capture_output=True, text=True)
    total = 0
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 2 and int(fields[0]) == pgid:
            total += int(fields[1])
    return total


def write_status(path, status):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rss-gib", type=float, default=150.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--run-log", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing command after --")
    args.run_log.parent.mkdir(parents=True, exist_ok=True)
    args.status.parent.mkdir(parents=True, exist_ok=True)

    limit_kib = int(args.max_rss_gib * 1024 ** 2)
    started = time.monotonic()
    max_rss_kib = 0
    reason = "completed"
    with args.run_log.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        while process.poll() is None:
            max_rss_kib = max(max_rss_kib, group_rss_kib(process.pid))
            elapsed = time.monotonic() - started
            if max_rss_kib > limit_kib:
                reason = "memory_limit"
            elif elapsed > args.timeout:
                reason = "timeout"
            if reason != "completed":
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            time.sleep(1)
        returncode = process.returncode
    status = {
        "command": command,
        "stopped_reason": reason,
        "returncode": returncode,
        "wall_seconds": time.monotonic() - started,
        "max_rss_kib": max_rss_kib,
        "max_rss_gib": max_rss_kib / 1024 ** 2,
        "max_rss_limit_gib": args.max_rss_gib,
        "timeout_seconds": args.timeout,
    }
    write_status(args.status, status)
    print(json.dumps(status, sort_keys=True), flush=True)
    if reason != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
