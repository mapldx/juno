#!/usr/bin/env python3

import argparse
import csv
import gzip
import hashlib
import json
import math
import pathlib
import re


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = ROOT / "evidence/benchmark"
SAMPLE_RE = re.compile(
    r"\*\*\* Sampled system activity \(([^)]+)\) \(([\d.]+)ms elapsed\)"
)


class VerificationError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
        raise VerificationError(f"{label}: {actual} != {expected}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def uncompressed_identity(path):
    digest = hashlib.sha256()
    size = 0
    with gzip.open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def gzip_text(path):
    with gzip.open(path, "rt", errors="replace") as source:
        return source.read()


def power_samples(path):
    samples = []
    for block in gzip_text(path).split("*** Sampled system activity")[1:]:
        header = "*** Sampled system activity" + block.split("***", 1)[0] + "***"
        match = SAMPLE_RE.search(header)
        if not match:
            continue
        cpu = re.search(r"^CPU Power: (\d+) mW", block, re.MULTILINE)
        gpu = re.search(r"^GPU Power: (\d+) mW", block, re.MULTILINE)
        if not cpu or not gpu:
            continue
        elapsed = float(match.group(2)) / 1000.0
        watts = (int(cpu.group(1)) + int(gpu.group(1))) / 1000.0
        samples.append((elapsed, watts))
    require(samples, f"no CPU and GPU power samples in {path}")
    return samples


def summarize_power(samples):
    seconds = sum(elapsed for elapsed, _ in samples)
    joules = sum(elapsed * watts for elapsed, watts in samples)
    return {
        "samples": len(samples),
        "sampled_seconds": seconds,
        "joules": joules,
        "mean_watts": joules / seconds,
    }


def locate_power_window(samples, expected, label):
    count = expected["samples"]
    require(count <= len(samples), f"{label}: recorded window exceeds raw samples")
    second_prefix = [0.0]
    joule_prefix = [0.0]
    for elapsed, watts in samples:
        second_prefix.append(second_prefix[-1] + elapsed)
        joule_prefix.append(joule_prefix[-1] + elapsed * watts)
    matches = []
    for start in range(len(samples) - count + 1):
        end = start + count
        seconds = second_prefix[end] - second_prefix[start]
        joules = joule_prefix[end] - joule_prefix[start]
        if (
            math.isclose(seconds, expected["sampled_seconds"], rel_tol=1e-10, abs_tol=1e-8)
            and math.isclose(joules, expected["joules"], rel_tol=1e-10, abs_tol=1e-8)
        ):
            matches.append(samples[start:end])
    require(matches, f"{label}: measured power window not found in raw samples")
    return matches[0]


def average(runs, field):
    return sum(run[field] for run in runs) / len(runs)


def relative_range(values):
    mean = sum(values) / len(values)
    return (max(values) - min(values)) / mean if mean else 0.0


def aggregate_model(runs):
    by_threads = {}
    hashes = {}
    thread_values = sorted({run["threads"] for run in runs})
    for threads in thread_values:
        cell = {}
        selected = [run for run in runs if run["threads"] == threads]
        output_hashes = {run["output_sha256"] for run in selected}
        require(len(output_hashes) == 1, f"t{threads}: Native and Juno outputs differ")
        hashes[str(threads)] = next(iter(output_hashes))
        for condition in ("native", "juno"):
            arms = [run for run in selected if run["condition"] == condition]
            require(len(arms) == 2, f"t{threads} {condition}: expected two measured arms")
            cell[condition] = {
                "throughput_tps": average(arms, "throughput_tps"),
                "mean_watts": average(arms, "mean_watts"),
                "net_watts": average(arms, "net_watts"),
                "gross_joules_per_token": average(arms, "gross_joules_per_token"),
                "net_joules_per_token": average(arms, "net_joules_per_token"),
                "throughput_range": relative_range(
                    [run["throughput_tps"] for run in arms]
                ),
                "gross_energy_range": relative_range(
                    [run["gross_joules_per_token"] for run in arms]
                ),
                "net_energy_range": relative_range(
                    [run["net_joules_per_token"] for run in arms]
                ),
            }
        native = cell["native"]
        juno = cell["juno"]
        cell["comparison"] = {
            "throughput_change": juno["throughput_tps"] / native["throughput_tps"] - 1,
            "gross_energy_change": (
                juno["gross_joules_per_token"] / native["gross_joules_per_token"] - 1
            ),
            "net_energy_change": (
                juno["net_joules_per_token"] / native["net_joules_per_token"] - 1
            ),
        }
        by_threads[str(threads)] = cell
    best_native = max(
        thread_values, key=lambda threads: by_threads[str(threads)]["native"]["throughput_tps"]
    )
    best_juno = max(
        thread_values, key=lambda threads: by_threads[str(threads)]["juno"]["throughput_tps"]
    )
    energy_native = min(
        thread_values,
        key=lambda threads: by_threads[str(threads)]["native"]["net_joules_per_token"],
    )
    energy_juno = min(
        thread_values,
        key=lambda threads: by_threads[str(threads)]["juno"]["net_joules_per_token"],
    )
    native = by_threads[str(best_native)]["native"]
    juno = by_threads[str(best_juno)]["juno"]
    return {
        "by_threads": by_threads,
        "outputs_identical": True,
        "output_sha256_by_threads": hashes,
        "best_native_threads": best_native,
        "best_juno_threads": best_juno,
        "energy_optimal_native_threads": energy_native,
        "energy_optimal_juno_threads": energy_juno,
        "best_vs_best": {
            "throughput_change": juno["throughput_tps"] / native["throughput_tps"] - 1,
            "gross_energy_change": (
                juno["gross_joules_per_token"] / native["gross_joules_per_token"] - 1
            ),
            "net_energy_change": (
                juno["net_joules_per_token"] / native["net_joules_per_token"] - 1
            ),
        },
    }


def compare_tree(actual, expected, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"{label}: expected an object")
        require(set(actual) == set(expected), f"{label}: fields differ")
        for key in expected:
            compare_tree(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, float):
        close(actual, expected, label)
    else:
        require(actual == expected, f"{label}: {actual!r} != {expected!r}")


def verify_manifest(evidence, manifest):
    seen = set()
    for entry in manifest:
        relative = pathlib.PurePosixPath(entry["path"])
        require(not relative.is_absolute() and ".." not in relative.parts, "unsafe manifest path")
        require(entry["path"] not in seen, f"duplicate manifest path: {entry['path']}")
        seen.add(entry["path"])
        path = evidence / relative
        require(path.is_file(), f"missing artifact: {relative}")
        require(path.stat().st_size == entry["compressed_bytes"], f"size mismatch: {relative}")
        require(sha256(path) == entry["compressed_sha256"], f"compressed hash mismatch: {relative}")
        source_hash, source_bytes = uncompressed_identity(path)
        require(source_bytes == entry["source_bytes"], f"source size mismatch: {relative}")
        require(source_hash == entry["source_sha256"], f"source hash mismatch: {relative}")
    actual = {
        path.relative_to(evidence).as_posix()
        for path in (evidence / "raw").rglob("*.gz")
    }
    require(actual == seen, "raw artifact set does not match the manifest")
    return len(seen)


def verify_requests(path, run, label):
    responses = json.loads(gzip_text(path))
    require(len(responses) == run["requests_performed"], f"{label}: request count differs")
    hashes = {
        hashlib.sha256(response.get("content", "").encode()).hexdigest()
        for response in responses
    }
    require(hashes == {run["output_sha256"]}, f"{label}: response hashes differ")
    tokens = sum(response.get("timings", {}).get("predicted_n", 0) for response in responses)
    require(tokens == run["tokens"], f"{label}: generated token count differs")


def verify_csv(evidence, summary):
    with (evidence / "runs.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    expected = {
        (model, str(run["threads"]), run["condition"], str(run["index"])): run
        for model, record in summary["models"].items()
        for run in record["runs"]
    }
    require(len(rows) == len(expected), "runs.csv row count differs")
    for row in rows:
        key = (row["model"], row["threads"], row["condition"], row["index"])
        require(key in expected, f"unexpected runs.csv row: {key}")
        run = expected.pop(key)
        require(row["source_run"] == summary["source_run"], f"{key}: source run differs")
        for field in (
            "throughput_tps",
            "elapsed_seconds",
            "mean_watts",
            "net_watts",
            "gross_joules_per_token",
            "net_joules_per_token",
        ):
            close(float(row[field]), run[field], f"{key} {field}")
        require(int(row["tokens"]) == run["tokens"], f"{key}: token count differs")
        require(row["output_sha256"] == run["output_sha256"], f"{key}: hash differs")
        require(
            (row["dispatch_observed"] == "True") == run["dispatch_observed"],
            f"{key}: dispatch differs",
        )
        for field in ("power", "trace", "requests"):
            require(row[field] == run[field], f"{key}: {field} path differs")
    require(not expected, "runs.csv is missing rows")


def verify(evidence):
    summary = json.loads((evidence / "summary.json").read_text())
    manifest = json.loads((evidence / "raw-manifest.json").read_text())
    require(summary.get("schema") == "juno.benchmark.evidence.v1", "unexpected schema")
    require(summary.get("measurement_status") == "stable", "evidence is not marked stable")
    artifact_count = verify_manifest(evidence, manifest)
    patch = ROOT / "patches/llama-juno.patch"
    if patch.is_file():
        require(sha256(patch) == summary["patch_sha256"], "tracked patch differs from measured patch")
    run_count = 0
    idle_count = 0
    comparison_count = 0
    all_stable = True
    for model, record in summary["models"].items():
        idle = {}
        for position in ("before", "after"):
            expected = record["idle"][position]
            path = evidence / expected["power"]
            actual = summarize_power(power_samples(path))
            compare_tree(actual, {key: expected[key] for key in actual}, f"{model} idle {position}")
            idle[position] = actual
            idle_count += 1
        idle_watts = (idle["before"]["mean_watts"] + idle["after"]["mean_watts"]) / 2
        close(idle_watts, record["idle"]["mean_watts"], f"{model} idle mean")
        recomputed_runs = []
        for recorded in record["runs"]:
            run = dict(recorded)
            label = f"{model} t{run['threads']} {run['condition']} {run['index']}"
            raw_samples = power_samples(evidence / run["power"])
            window = locate_power_window(raw_samples, run, label)
            power = summarize_power(window)
            for field in ("samples", "sampled_seconds", "joules", "mean_watts"):
                compare_tree(power[field], run[field], f"{label} {field}")
            verify_requests(evidence / run["requests"], run, label)
            trace = gzip_text(evidence / run["trace"])
            dispatched = "compute: executed Juno" in trace
            require(dispatched == run["dispatch_observed"], f"{label}: trace dispatch differs")
            require(dispatched == (run["condition"] == "juno"), f"{label}: wrong dispatch condition")
            close(run["tokens"] / run["elapsed_seconds"], run["throughput_tps"], f"{label} throughput")
            close(power["joules"] / run["tokens"], run["gross_joules_per_token"], f"{label} gross energy")
            net_joules = power["joules"] - idle_watts * power["sampled_seconds"]
            close(net_joules, run["net_joules"], f"{label} net joules")
            close(net_joules / run["tokens"], run["net_joules_per_token"], f"{label} net energy")
            close(power["mean_watts"] - idle_watts, run["net_watts"], f"{label} net watts")
            recomputed_runs.append(run)
            run_count += 1
        result = aggregate_model(recomputed_runs)
        compare_tree(result, record["result"], f"{model} aggregate")
        stable = abs(idle["before"]["mean_watts"] - idle["after"]["mean_watts"]) <= 1.0
        for cell in result["by_threads"].values():
            for condition in ("native", "juno"):
                stable = stable and cell[condition]["throughput_range"] <= 0.10
                stable = stable and cell[condition]["gross_energy_range"] <= 0.10
        require(record["measurement_status"] == ("stable" if stable else "unstable"), f"{model}: status differs")
        all_stable = all_stable and stable
        comparison_count += len(result["by_threads"])
    require(summary["measurement_status"] == ("stable" if all_stable else "unstable"), "overall status differs")
    verify_csv(evidence, summary)
    print(f"verified {artifact_count} compressed artifacts")
    print(f"verified {idle_count} idle baselines")
    print(f"verified {run_count} measured power windows, responses, and dispatch records")
    print(f"verified {comparison_count} aggregate Native and Juno comparisons")
    print("evidence is internally consistent")


def main():
    parser = argparse.ArgumentParser(
        description="Verify Juno's retained benchmark evidence without SME2 hardware."
    )
    parser.add_argument("evidence", nargs="?", type=pathlib.Path, default=DEFAULT_EVIDENCE)
    arguments = parser.parse_args()
    try:
        verify(arguments.evidence.resolve())
    except (OSError, ValueError, KeyError, VerificationError) as error:
        raise SystemExit(f"FAIL: {error}") from error


if __name__ == "__main__":
    main()
