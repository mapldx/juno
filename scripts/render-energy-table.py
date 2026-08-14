#!/usr/bin/env python3

import argparse
import json
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]


def change(before, after):
    value = (after / before - 1) * 100
    return f"{value:+.1f}%"


parser = argparse.ArgumentParser()
parser.add_argument(
    "summary",
    nargs="?",
    type=pathlib.Path,
    default=ROOT / "evidence/benchmark/summary.json",
)
parser.add_argument("--threads", type=int, choices=(1, 2, 4), action="append")
arguments = parser.parse_args()
summary = json.loads(arguments.summary.read_text())
if summary["measurement_status"] != "stable":
    raise SystemExit("measurement summary is not stable")
threads = arguments.threads or (1, 2, 4)

print("| Model | GGUF | Threads | End-to-end generation throughput | Idle-adjusted CPU + GPU energy per generated token |")
print("| --- | --- | ---: | ---: | ---: |")
records = sorted(
    summary["models"].values(),
    key=lambda record: "IQ" not in record["metadata"]["format"],
)
for record in records:
    metadata = record["metadata"]
    for thread_count in threads:
        cell = record["result"]["by_threads"][str(thread_count)]
        native = cell["native"]
        juno = cell["juno"]
        model = f"[{metadata['name']}]({metadata['model_url']})"
        quant = f"[{metadata['format']}]({metadata['file_url']})"
        throughput = (
            f"{native['throughput_tps']:.2f} -> {juno['throughput_tps']:.2f} t/s "
            f"(**{change(native['throughput_tps'], juno['throughput_tps'])}**)"
        )
        energy = (
            f"{native['net_joules_per_token']:.4f} -> {juno['net_joules_per_token']:.4f} J/token "
            f"(**{change(native['net_joules_per_token'], juno['net_joules_per_token'])}**)"
        )
        print(f"| {model} | {quant} | {thread_count} | {throughput} | {energy} |")
