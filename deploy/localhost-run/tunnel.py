import os
import re
import signal
import subprocess
import time
from pathlib import Path
from threading import Event, Thread, Timer


STATE = Path("/run/video-tunnel/VIDEO_PUBLIC_BASE_URL")
KNOWN_HOSTS = Path("/tmp/localhost-run-known-hosts")
FINGERPRINT = "SHA256:pG6qrBxubYfWa1Zadu/V0NUgjEDiBds/7e2xzte/QNM"
ANNOUNCEMENT = re.compile(
    r"(?m)^[^\n]*tunneled with tls termination,\s*"
    r"(https://[a-z0-9-]+(?:\.app)?\.(?:lhr\.life|lhr\.rocks))\s*$"
)


def verify_host_key() -> None:
    scan = subprocess.run(
        ["ssh-keyscan", "-T", "8", "-t", "ed25519", "localhost.run"],
        capture_output=True, check=True, timeout=15,
    )
    KNOWN_HOSTS.write_bytes(scan.stdout)
    keys = subprocess.check_output(
        ["ssh-keygen", "-lf", str(KNOWN_HOSTS)], text=True, timeout=5,
    )
    if {line.split()[1] for line in keys.splitlines()} != {FINGERPRINT}:
        raise ValueError("localhost.run SSH host key fingerprint mismatch")


def publish(url: str) -> None:
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(url + "\n", encoding="ascii")
    temporary.replace(STATE)
    print(f"VIDEO_PUBLIC_BASE_URL={url}", flush=True)


def heartbeat(done: Event) -> None:
    # Never recreate a withdrawn address. A hard container stop skips finally.
    while not done.wait(5):
        try:
            os.utime(STATE)
        except FileNotFoundError:
            pass


def main() -> None:
    stopped = Event()
    ssh = None

    def stop(signum, frame):
        stopped.set()
        if ssh is not None and ssh.poll() is None:
            ssh.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    STATE.unlink(missing_ok=True)
    Thread(target=heartbeat, args=(stopped,), daemon=True).start()
    while not stopped.is_set():
        started = time.monotonic()
        published = False
        try:
            verify_host_key()
            if stopped.is_set():
                break
            ssh = subprocess.Popen(
                [
                    "ssh", "-F", "/dev/null", "-T", "-o", "BatchMode=yes",
                    "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
                    "-o", "ConnectTimeout=10", "-o", "ExitOnForwardFailure=yes",
                    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
                    "-R", "80:temporary-assets:8080", "nokey@localhost.run",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            if stopped.is_set():
                ssh.terminate()
            announcement_timeout = Timer(45, ssh.terminate)
            announcement_timeout.start()
            try:
                with ssh.stdout:
                    for line in ssh.stdout:
                        match = ANNOUNCEMENT.search(line)
                        if match and not stopped.is_set():
                            announcement_timeout.cancel()
                            print("SSH URL rotated" if published else "SSH forwarding ready", flush=True)
                            published = True
                            publish(match[1])
                        else:
                            for reason in ("forwarding failed", "connection reset", "broken pipe",
                                           "closed by remote host", "connection timed out",
                                           "not responding", "connection refused", "permission denied (publickey",
                                           "host key verification failed", "received disconnect",
                                           "could not resolve hostname", "connect failed"):
                                if reason in line.lower():
                                    print(f"SSH diagnostic: {reason}", flush=True)
                                    break
            finally:
                announcement_timeout.cancel()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"localhost.run connection setup failed: {exc}", flush=True)
        finally:
            STATE.unlink(missing_ok=True)
            if ssh is not None:
                if ssh.poll() is None:
                    ssh.terminate()
                try:
                    ssh.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    ssh.kill()
                    ssh.wait()
                elapsed = time.monotonic() - started
                print(f"SSH exit={ssh.returncode} elapsed={elapsed:.1f}s "
                      f"published={published} stopping={stopped.is_set()}", flush=True)
                ssh = None
        if not stopped.is_set():
            print("localhost.run disconnected; reconnecting in 5 seconds", flush=True)
            stopped.wait(5)


if __name__ == "__main__":
    main()
