#!/usr/bin/env python3
"""Before launch, replay a complete archived Target log through both startup gates."""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from execute import Driver, warmup_receipt
from review import Evidence, target_startup, warmup_review
from warmup_logs import WARMUP_COMPLETE


class ArchivedTarget(Driver):
    work = "/unused"

    def __init__(self, path):
        self.path = path

    def container(self, role, *args):
        assert role == "target" and args[0] == "awk"
        return subprocess.run([*args[:-1], str(self.path)], capture_output=True, text=True, check=True)


def live(path, out):
    driver = ArchivedTarget(path)
    captures = {(int(a), int(n)) for a, n in re.findall(
        r"Capturing: bs=(\d+), ntpb=(\d+)", driver.logpart("target", "greedy", "Capturing: bs="))}
    picked = driver.warmup_evidence("greedy", out)
    assert "server_args=ServerArgs(" not in picked
    return warmup_receipt(picked, captures), captures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    log = args.log.read_text()
    assert "skip_server_warmup=False" in log and "standalone_remote_breaker_failures=3" in log
    done, = [line for line in log.splitlines() if WARMUP_COMPLETE.match(line)]
    geometry = next(line for line in log.splitlines() if "TP1] tree slot-gather graph buffers:" in line)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        receipt, captures = live(args.log, out)
        assert len(captures) == 21 and len(receipt["verify_shapes"]) == 18
        assert (receipt["baked"], receipt["tree"], receipt["elapsed_ms"]) == (0, 90, 12203.4)
        receipt_path = out / "receipt.json"
        receipt_path.write_text(json.dumps(receipt))
        assert warmup_review(Evidence(out), receipt_path, target_startup(args.log, None), captures)[1]
        print("archived configuration ignored by awk and reviewer; baked=0 tree=90 elapsed_ms=12203.4; 21 capture shapes")

        prefix = done.split(" [SR CudaGraph]", 1)[0]
        cases = {
            "skip alongside completion": (done, prefix + " [SR CudaGraph] Target verify graph warmup skipped: TP ranks disagree\n" + done, "Target graph startup error"),
            "update failure alongside completion": (done, prefix + " graph.update failed\n" + done, "Target graph startup error"),
            "replay failure alongside completion": (done, prefix + " Error during graph.replay\n" + done, "Target graph startup error"),
            "missing graph": (done, prefix + " target verify graph missing for warmup: key\n" + done, "Target graph startup error"),
            "capture failure": (done, prefix + " Capture npu graph failed\n" + done, "Target graph startup error"),
            "startup traceback": (done, "Traceback (most recent call last):\n" + done, "Target graph startup error"),
            "missing completion": (done, "", "expected one TP0"),
            "duplicate completion": (done, done + "\n" + done, "expected one TP0"),
            "TP geometry disagreement": (geometry, geometry.replace("s_cap=4096", "s_cap=2048"), "disagree on S_cap"),
        }
        fixture = out / "target.log"
        for name, (old, replacement, expected_error) in cases.items():
            fixture.write_text(log.replace(old, replacement, 1))
            try:
                live(fixture, out)
            except RuntimeError as exc:
                assert expected_error in str(exc), (name, exc)
            else:
                raise AssertionError(f"live gate accepted {name}")
            assert not warmup_review(Evidence(out), receipt_path, target_startup(fixture, None), captures)[1], name
            print(f"both gates rejected {name}")


if __name__ == "__main__":
    main()
