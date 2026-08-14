# Benchmark evidence

This directory contains the evidence behind Juno's benchmark results. The 36 measurements cover three models at one, two, and four threads.

`summary.json` contains the protocol and derived results. `runs.csv` lists every measured run. `raw/` contains compressed `powermetrics` output, server traces, and responses. `raw-manifest.json` records their hashes and sizes.

Verify the artifacts and recompute the results without SME2 hardware:

```bash
python3 scripts/verify-evidence.py
```
