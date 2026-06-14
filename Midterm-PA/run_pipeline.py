"""
run_pipeline.py  —  PROVIDED  (do not modify)
==============================================
Orchestrates the full 3-job MapReduce pipeline end to end.

    python run_pipeline.py              # uses student job files
    python run_pipeline.py --answers    # uses answer key files (for grading)

Output files
------------
    output/job1_out.jsonl       — machine time series (Job 1 output)
    output/job2_out.jsonl       — per-step predictions (Job 2 output)
    output/job3_out.jsonl       — aggregated summary   (Job 3 output)
    output/final_metrics.csv    — human-readable summary table
"""

import sys
import os
import csv
import time

sys.path.insert(0, ".")
os.makedirs("output", exist_ok=True)

from framework import MapReduceJob, load_trace, load_output, save_output


def import_jobs(use_answers: bool):
    if use_answers:
        pass
    else:
        from job1_partition import PartitionMapper, PartitionReducer
        from job2_predict   import PredictMapper, PredictReducer
        from job3_aggregate import AggregateMapper, AggregateReducer
        tag = "[STUDENT]"
    return (PartitionMapper, PartitionReducer,
            PredictMapper, PredictReducer,
            AggregateMapper, AggregateReducer, tag)


def run():
    use_answers = False
    (PartitionMapper, PartitionReducer,
     PredictMapper, PredictReducer,
     AggregateMapper, AggregateReducer, tag) = import_jobs(use_answers)

    print("=" * 60)
    print(f"PA2 MapReduce Pipeline  {tag}")
    print("=" * 60)

    # ── Job 1 ──────────────────────────────────────────────────────────────
    print("\n[JOB 1]  Partition raw trace by machine")
    t0       = time.time()
    raw_rows = load_trace("data/hadoop_trace.csv")
    print(f"  Input : {len(raw_rows):,} raw CSV rows")
    job1     = MapReduceJob(PartitionMapper(), PartitionReducer(), verbose=True)
    j1_out   = job1.run(raw_rows)
    save_output(j1_out, "output/job1_out.jsonl")
    print(f"  Output: {len(j1_out)} machine records  [{time.time()-t0:.1f}s]")

    # ── Job 2 ──────────────────────────────────────────────────────────────
    print("\n[JOB 2]  Apply all four predictors per machine")
    t0     = time.time()
    print(f"  Input : {len(j1_out)} machine records")
    job2   = MapReduceJob(PredictMapper(), PredictReducer(), verbose=True)
    j2_out = job2.run(j1_out)
    save_output(j2_out, "output/job2_out.jsonl")
    print(f"  Output: {len(j2_out):,} prediction records  [{time.time()-t0:.1f}s]")

    # ── Job 3 ──────────────────────────────────────────────────────────────
    print("\n[JOB 3]  Aggregate savings and violation rate")
    t0     = time.time()
    print(f"  Input : {len(j2_out):,} prediction records")
    job3   = MapReduceJob(AggregateMapper(), AggregateReducer(), verbose=True)
    j3_out = job3.run(j2_out)
    save_output(j3_out, "output/job3_out.jsonl")
    print(f"  Output: {len(j3_out)} summary records  [{time.time()-t0:.1f}s]")

    # ── Final table ────────────────────────────────────────────────────────
    rows = sorted([v for _, v in j3_out],
                  key=lambda r: (r["machine_id"], r["method"]))
    csv_path = "output/final_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"{'machine_id':12s} {'method':8s} {'n_steps':>8} "
          f"{'avg_savings':>12} {'violation_rate':>15}")
    print("-" * 60)
    for row in rows:
        print(f"{row['machine_id']:12s} {row['method']:8s} "
              f"{row['n_steps']:8d} {row['avg_savings']:12.3f} "
              f"{row['violation_rate']:15.3f}")

    # ── Per-method median summary ──────────────────────────────────────────
    from collections import defaultdict
    import statistics
    by_method: dict = defaultdict(lambda: {"savings": [], "viols": []})
    for row in rows:
        by_method[row["method"]]["savings"].append(row["avg_savings"])
        by_method[row["method"]]["viols"].append(row["violation_rate"])

    print("\n── Median across all machines ──")
    print(f"{'method':8s} {'median_savings':>15} {'median_viol_rate':>17}")
    print("-" * 42)
    for method in ["borg", "nsigma", "rclike", "max"]:
        d = by_method[method]
        ms = statistics.median(d["savings"])
        mv = statistics.median(d["viols"])
        print(f"{method:8s} {ms:15.3f} {mv:17.3f}")

    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    run()
