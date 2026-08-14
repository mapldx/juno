#!/usr/bin/env python3

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import time
import urllib.request


ROOT = pathlib.Path(__file__).resolve().parents[1]
SERVER = ROOT / "build-juno-runtime/bin/llama-server"
THREADS = (1, 2, 4)
TOKENS = 512
MINIMUM_WINDOW_SECONDS = 30
IDLE_SECONDS = 60
SAMPLE_MS = 200
COOLDOWN_SECONDS = 15
PROMPT = (
    "Continue with a concise explanation of why efficient on-device inference matters for "
    "private, offline applications."
)
PLAN = ("native", "juno", "juno", "native")
JUNO_FLAGS = (
    "GGML_JUNO_Q2_K",
    "GGML_JUNO_IQ2_S",
    "GGML_JUNO_IQ2_XS",
    "GGML_JUNO_IQ3_XXS",
    "GGML_JUNO_IQ3_S",
    "GGML_JUNO_IQ4_XS",
)
SAMPLE_RE = re.compile(r"\*\*\* Sampled system activity \(([^)]+)\) \(([\d.]+)ms elapsed\)")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def wait_health(process, port, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def completion(port):
    body = json.dumps({
        "prompt": PROMPT,
        "n_predict": TOKENS,
        "temperature": 0,
        "seed": 42,
        "stream": False,
        "cache_prompt": False,
        "ignore_eos": True,
    }).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        result = json.load(response)
    if result.get("timings", {}).get("predicted_n") != TOKENS:
        raise RuntimeError("server did not generate the required token count")
    return result


def power_samples(path, started=None, finished=None):
    samples = []
    for block in path.read_text(errors="ignore").split("*** Sampled system activity")[1:]:
        header = "*** Sampled system activity" + block.split("***", 1)[0] + "***"
        match = SAMPLE_RE.search(header)
        if not match:
            continue
        timestamp = datetime.datetime.strptime(
            match.group(1).strip(), "%a %b %d %H:%M:%S %Y %z").timestamp()
        if started is not None and timestamp < started:
            continue
        if finished is not None and timestamp > finished:
            continue
        cpu = re.search(r"^CPU Power: (\d+) mW", block, re.MULTILINE)
        gpu = re.search(r"^GPU Power: (\d+) mW", block, re.MULTILINE)
        if not cpu or not gpu:
            continue
        elapsed = float(match.group(2)) / 1000.0
        watts = (int(cpu.group(1)) + int(gpu.group(1))) / 1000.0
        samples.append({"timestamp": timestamp, "elapsed_seconds": elapsed, "watts": watts})
    if not samples:
        raise RuntimeError(f"no power samples in {path}")
    return samples


def summarize_power(samples):
    seconds = sum(sample["elapsed_seconds"] for sample in samples)
    joules = sum(sample["watts"] * sample["elapsed_seconds"] for sample in samples)
    return {
        "samples": len(samples),
        "sampled_seconds": seconds,
        "joules": joules,
        "mean_watts": joules / seconds,
    }


def environment(enabled):
    result = os.environ.copy()
    for flag in JUNO_FLAGS:
        result[flag] = "1" if enabled else "0"
    result["GGML_JUNO_RELEASE_SOURCE_PAGES"] = "1" if enabled else "0"
    result["GGML_JUNO_RECEIPT"] = "1"
    return result


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def measure_idle(label, output):
    path = output / f"idle-{label}-power.txt"
    print(f"idle {label}: measuring {IDLE_SECONDS}s", flush=True)
    with path.open("w") as power:
        sampler = subprocess.Popen(
            ["/usr/bin/powermetrics", "--samplers", "cpu_power,gpu_power", "-i", str(SAMPLE_MS)],
            stdout=power,
            stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(IDLE_SECONDS)
        finally:
            stop_process(sampler)
    result = summarize_power(power_samples(path))
    result["power"] = path.name
    print(f"idle {label}: {result['mean_watts']:.2f} W", flush=True)
    return result


def run_arm(model_name, model, threads, label, index, output):
    enabled = label == "juno"
    port = available_port()
    stem = f"t{threads}-{index:02d}-{label}"
    trace_path = output / f"{stem}-trace.txt"
    requests_path = output / f"{stem}-requests.json"
    power_path = output / f"{stem}-power.txt"
    command = [
        str(SERVER), "-m", str(model), "--port", str(port), "--parallel", "1",
        "-c", "4096", "--no-webui", "--cache-ram", "0", "-ngl", "0",
        "-t", str(threads), "-tb", str(threads),
    ]
    server = None
    sampler = None
    print(f"{model_name} t={threads} {index}/4 {label}: loading", flush=True)
    with trace_path.open("w") as trace:
        server = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment(enabled),
            stdout=trace,
            stderr=subprocess.STDOUT,
        )
        try:
            if not wait_health(server, port):
                raise RuntimeError(f"server failed to become healthy: {trace_path}")
            completion(port)
            print(f"{model_name} t={threads} {label}: cooling", flush=True)
            time.sleep(COOLDOWN_SECONDS)
            with power_path.open("w") as power:
                sampler = subprocess.Popen(
                    ["/usr/bin/powermetrics", "--samplers", "cpu_power,gpu_power", "-i", str(SAMPLE_MS)],
                    stdout=power,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(2)
                started = time.time()
                started_monotonic = time.monotonic()
                responses = []
                while time.monotonic() - started_monotonic < MINIMUM_WINDOW_SECONDS:
                    responses.append(completion(port))
                elapsed = time.monotonic() - started_monotonic
                finished = time.time()
                time.sleep(1)
                stop_process(sampler)
                sampler = None
        finally:
            stop_process(sampler)
            stop_process(server)

    requests_path.write_text(json.dumps(responses, indent=2) + "\n")
    trace = trace_path.read_text(errors="ignore")
    dispatch = "compute: executed Juno" in trace
    if dispatch != enabled:
        raise RuntimeError(f"unexpected Juno dispatch state in {trace_path}")
    hashes = [hashlib.sha256(response.get("content", "").encode()).hexdigest() for response in responses]
    if len(set(hashes)) != 1:
        raise RuntimeError(f"responses changed within arm: {requests_path}")
    tokens = TOKENS * len(responses)
    power = summarize_power(power_samples(power_path, started, finished))
    result = {
        "index": index,
        "condition": label,
        "threads": threads,
        "elapsed_seconds": elapsed,
        "requests_performed": len(responses),
        "tokens": tokens,
        "throughput_tps": tokens / elapsed,
        "output_sha256": hashes[0],
        "dispatch_observed": dispatch,
        "gross_joules_per_token": power["joules"] / tokens,
        **power,
        "trace": trace_path.name,
        "requests": requests_path.name,
        "power": power_path.name,
    }
    print(
        f"{model_name} t={threads} {label}: {result['throughput_tps']:.2f} t/s, "
        f"{result['mean_watts']:.2f} W, {result['gross_joules_per_token']:.4f} gross J/token, "
        f"{elapsed:.1f}s",
        flush=True,
    )
    return result


def relative_range(values):
    average = sum(values) / len(values)
    return (max(values) - min(values)) / average if average else 0


def average(runs, field):
    return sum(run[field] for run in runs) / len(runs)


def command_output(*command):
    return subprocess.check_output(command, text=True, errors="replace").strip()


def check_competing_processes():
    listing = subprocess.check_output(
        ["ps", "-axo", "pid=,pcpu=,command="], text=True, errors="replace")
    patterns = re.compile(r"(llama-(cli|bench|server)|/juno benchmark|xcodebuild|cmake --build|ctest)")
    matches = []
    for line in listing.splitlines():
        if patterns.search(line) and "benchmark-energy.py" not in line:
            matches.append(line.strip())
    if matches:
        raise SystemExit("competing processes detected:\n" + "\n".join(matches))


def model_results(record, idle_watts):
    results = {}
    hashes_by_threads = {}
    for threads in THREADS:
        results[str(threads)] = {}
        thread_runs = [run for run in record["runs"] if run["threads"] == threads]
        hashes = {run["output_sha256"] for run in thread_runs}
        if len(hashes) != 1:
            raise RuntimeError(f"Native and Juno outputs differ at {threads} threads")
        hashes_by_threads[str(threads)] = next(iter(hashes))
        for condition in ("native", "juno"):
            runs = [run for run in thread_runs if run["condition"] == condition]
            for run in runs:
                run["net_joules"] = run["joules"] - idle_watts * run["sampled_seconds"]
                if run["net_joules"] <= 0:
                    raise RuntimeError("idle-adjusted energy was not positive")
                run["net_joules_per_token"] = run["net_joules"] / run["tokens"]
                run["net_watts"] = run["mean_watts"] - idle_watts
            results[str(threads)][condition] = {
                "throughput_tps": average(runs, "throughput_tps"),
                "mean_watts": average(runs, "mean_watts"),
                "net_watts": average(runs, "net_watts"),
                "gross_joules_per_token": average(runs, "gross_joules_per_token"),
                "net_joules_per_token": average(runs, "net_joules_per_token"),
                "throughput_range": relative_range([run["throughput_tps"] for run in runs]),
                "gross_energy_range": relative_range([run["gross_joules_per_token"] for run in runs]),
                "net_energy_range": relative_range([run["net_joules_per_token"] for run in runs]),
            }
        native = results[str(threads)]["native"]
        juno = results[str(threads)]["juno"]
        results[str(threads)]["comparison"] = {
            "throughput_change": juno["throughput_tps"] / native["throughput_tps"] - 1,
            "gross_energy_change": juno["gross_joules_per_token"] / native["gross_joules_per_token"] - 1,
            "net_energy_change": juno["net_joules_per_token"] / native["net_joules_per_token"] - 1,
        }
    best_native = max(THREADS, key=lambda value: results[str(value)]["native"]["throughput_tps"])
    best_juno = max(THREADS, key=lambda value: results[str(value)]["juno"]["throughput_tps"])
    energy_native = min(THREADS, key=lambda value: results[str(value)]["native"]["net_joules_per_token"])
    energy_juno = min(THREADS, key=lambda value: results[str(value)]["juno"]["net_joules_per_token"])
    native = results[str(best_native)]["native"]
    juno = results[str(best_juno)]["juno"]
    return {
        "by_threads": results,
        "outputs_identical": True,
        "output_sha256_by_threads": hashes_by_threads,
        "best_native_threads": best_native,
        "best_juno_threads": best_juno,
        "energy_optimal_native_threads": energy_native,
        "energy_optimal_juno_threads": energy_juno,
        "best_vs_best": {
            "throughput_change": juno["throughput_tps"] / native["throughput_tps"] - 1,
            "gross_energy_change": juno["gross_joules_per_token"] / native["gross_joules_per_token"] - 1,
            "net_energy_change": juno["net_joules_per_token"] / native["net_joules_per_token"] - 1,
        },
    }


def measurement_status(record):
    if abs(
        record["idle"]["before"]["mean_watts"] -
        record["idle"]["after"]["mean_watts"]
    ) > 1.0:
        return "unstable"
    for cell in record["result"]["by_threads"].values():
        for condition in ("native", "juno"):
            result = cell[condition]
            if result["throughput_range"] > 0.10 or result["gross_energy_range"] > 0.10:
                return "unstable"
    return "stable"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze", type=pathlib.Path)
    parser.add_argument(
        "--model",
        action="append",
        metavar="NAME=PATH",
        help="model label and GGUF path; repeat to benchmark multiple models",
    )
    arguments = parser.parse_args()
    if arguments.analyze:
        summary_path = arguments.analyze.resolve()
        summary = json.loads(summary_path.read_text())
        for model_name, record in summary["models"].items():
            model_output = summary_path.parent / model_name
            for label in ("before", "after"):
                if label not in record["idle"]:
                    power_path = model_output / f"idle-{label}-power.txt"
                    idle = summarize_power(power_samples(power_path))
                    idle["power"] = power_path.name
                    record["idle"][label] = idle
            idle_watts = (
                record["idle"]["before"]["mean_watts"] +
                record["idle"]["after"]["mean_watts"]
            ) / 2
            record["idle"]["mean_watts"] = idle_watts
            record["result"] = model_results(record, idle_watts)
            record["measurement_status"] = measurement_status(record)
        summary["measurement_status"] = (
            "stable" if all(
                record["measurement_status"] == "stable"
                for record in summary["models"].values()
            ) else "unstable"
        )
        summary["status"] = "complete"
        summary["completed_at"] = datetime.datetime.now().astimezone().isoformat()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        if os.environ.get("SUDO_USER"):
            subprocess.run(
                ["chown", "-R", os.environ["SUDO_USER"], str(summary_path.parent)], check=False)
        print(f"summary: {summary_path}")
        return
    if not arguments.model:
        raise SystemExit("provide at least one --model NAME=PATH")
    models = {}
    for value in arguments.model:
        if "=" not in value:
            raise SystemExit("--model requires NAME=PATH")
        name, path = value.split("=", 1)
        if not name or not path or name in models:
            raise SystemExit(f"invalid --model value: {value}")
        models[name] = pathlib.Path(path).expanduser().resolve()
    selected = list(models)
    for path in [SERVER, *(models[name] for name in selected)]:
        if not path.is_file():
            raise SystemExit(f"missing {path}")
    check_competing_processes()
    if arguments.dry_run:
        print(json.dumps({
            "server": str(SERVER),
            "models": {name: str(models[name]) for name in selected},
            "threads": THREADS,
            "plan": PLAN,
            "tokens_per_request": TOKENS,
            "minimum_window_seconds": MINIMUM_WINDOW_SECONDS,
            "idle_seconds": IDLE_SECONDS,
        }, indent=2))
        return
    if os.geteuid() != 0:
        raise SystemExit(
            "energy measurement requires: sudo python3 scripts/benchmark-energy.py")

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "logs/benchmark" / stamp
    output.mkdir(parents=True)
    summary = {
        "schema": "juno.benchmark.v1",
        "status": "running",
        "protocol": (
            "Per model: 60-second idle baseline, then ABBA Native/Juno pairs at 1, 2, and 4 "
            "threads using the same warmed llama-server binary and deterministic 512-token "
            "requests until each measured window exceeds 30 seconds, followed by a second "
            "60-second idle baseline. Model load, repacking, warm-up, and cooldown are excluded."
        ),
        "server_sha256": sha256(SERVER),
        "patch_sha256": sha256(ROOT / "patches/llama-juno.patch"),
        "juno_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "llama_commit": subprocess.check_output(
            ["git", "-C", "vendor/llama.cpp", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "environment": {
            "hardware_model": command_output("sysctl", "-n", "hw.model"),
            "physical_cpu": command_output("sysctl", "-n", "hw.physicalcpu"),
            "performance_cpu": command_output("sysctl", "-n", "hw.perflevel0.physicalcpu"),
            "memory_bytes": command_output("sysctl", "-n", "hw.memsize"),
            "sme2": command_output("sysctl", "-n", "hw.optional.arm.FEAT_SME2"),
            "macos": command_output("sw_vers", "-productVersion"),
            "build": command_output("sw_vers", "-buildVersion"),
        },
        "git_status": command_output("git", "status", "--short"),
        "models": {},
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    for model_name in selected:
        model = models[model_name]
        model_output = output / model_name
        model_output.mkdir()
        record = {
            "path": str(model),
            "bytes": model.stat().st_size,
            "sha256": sha256(model),
            "idle": {},
            "runs": [],
        }
        summary["models"][model_name] = record
        record["idle"]["before"] = measure_idle("before", model_output)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        for threads in THREADS:
            for index, label in enumerate(PLAN, start=1):
                record["runs"].append(
                    run_arm(model_name, model, threads, label, index, model_output))
                summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        record["idle"]["after"] = measure_idle("after", model_output)
        idle_watts = (
            record["idle"]["before"]["mean_watts"] +
            record["idle"]["after"]["mean_watts"]
        ) / 2
        record["idle"]["mean_watts"] = idle_watts
        record["result"] = model_results(record, idle_watts)
        record["measurement_status"] = measurement_status(record)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    summary["status"] = "complete"
    summary["measurement_status"] = (
        "stable" if all(
            record["measurement_status"] == "stable"
            for record in summary["models"].values()
        ) else "unstable"
    )
    summary["completed_at"] = datetime.datetime.now().astimezone().isoformat()
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if os.environ.get("SUDO_USER"):
        subprocess.run(["chown", "-R", os.environ["SUDO_USER"], str(output)], check=False)
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
