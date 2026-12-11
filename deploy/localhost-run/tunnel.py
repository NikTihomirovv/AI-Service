import re
import signal
import subprocess
from pathlib import Path
from threading import Event, Timer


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
    while not stopped.is_set():
        try:
            verify_host_key()
            if stopped.is_set():
                break
            ssh = subprocess.Popen(
                [
                    "ssh", "-F", "/dev/null", "-T", "-o", "BatchMode=yes",
                    "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
                    "-o", "ConnectTimeout=10", "-o", "ExitOnForwardFailure=yes",
                    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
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
                            publish(match[1])
                        elif "forwarding failed" in line or line.startswith("ssh:"):
                            print(line.rstrip(), flush=True)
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
                ssh = None
        if not stopped.is_set():
            print("localhost.run disconnected; reconnecting in 5 seconds", flush=True)
            stopped.wait(5)


if __name__ == "__main__":
    main()
