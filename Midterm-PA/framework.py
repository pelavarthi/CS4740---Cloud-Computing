"""
framework.py  —  PROVIDED  (do not modify)
==========================================
Simulates Hadoop MapReduce locally in Python.

How Hadoop works (simplified)
------------------------------
1. MAP     — each mapper receives one input record and emits zero or more
             (key, value) pairs.
2. SHUFFLE — the framework groups all emitted pairs by key.  Within each
             key, pairs are sorted by the order they were emitted.
3. REDUCE  — each reducer receives one key and an iterator over all values
             that were grouped under that key.  It emits zero or more
             (key, value) output pairs.

Your job classes must subclass Mapper and Reducer below and implement:

    Mapper.map(self, record) -> Iterable[(key, value)]
    Reducer.reduce(self, key, values) -> Iterable[(key, value)]

Keys must be strings (Hadoop serialises everything as text).
Values can be any Python object that json.dumps() can serialise.

Usage
-----
    from framework import MapReduceJob
    results = MapReduceJob(MyMapper(), MyReducer()).run(input_records)
    # results is a list of (key, value) pairs
"""

import json
from collections import defaultdict
from abc import ABC, abstractmethod
from typing import Iterable, Any


class Mapper(ABC):
    @abstractmethod
    def map(self, record: Any) -> Iterable[tuple[str, Any]]:
        """
        Process one input record.
        Yield (key: str, value: any-json-serialisable) pairs.
        """


class Reducer(ABC):
    @abstractmethod
    def reduce(self, key: str, values: list[Any]) -> Iterable[tuple[str, Any]]:
        """
        Process all values grouped under one key.
        Yield (key: str, value: any-json-serialisable) pairs.
        """


class MapReduceJob:
    """Simulates one Map → Shuffle → Reduce pass."""

    def __init__(self, mapper: Mapper, reducer: Reducer, verbose: bool = False):
        self.mapper  = mapper
        self.reducer = reducer
        self.verbose = verbose

    def run(self, input_records: list[Any]) -> list[tuple[str, Any]]:
        # ── MAP ──────────────────────────────────────────────────────────────
        intermediate: dict[str, list] = defaultdict(list)
        n_map_out = 0
        for record in input_records:
            for key, value in self.mapper.map(record):
                intermediate[key].append(value)
                n_map_out += 1

        if self.verbose:
            print(f"  [MAP]    {len(input_records)} records in  "
                  f"→  {n_map_out} (key, value) pairs emitted  "
                  f"→  {len(intermediate)} unique keys")

        # ── SHUFFLE (sort keys) ───────────────────────────────────────────────
        sorted_keys = sorted(intermediate.keys())

        # ── REDUCE ───────────────────────────────────────────────────────────
        output: list[tuple[str, Any]] = []
        for key in sorted_keys:
            values = intermediate[key]
            for out_key, out_val in self.reducer.reduce(key, values):
                output.append((out_key, out_val))

        if self.verbose:
            print(f"  [REDUCE] {len(sorted_keys)} keys processed  "
                  f"→  {len(output)} output records")

        return output


def load_trace(csv_path: str) -> list[dict]:
    """Read hadoop_trace.csv and return a list of row dicts."""
    import csv
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "machine_id":     row["machine_id"],
                "timestamp":      int(row["timestamp"]),
                "task_id":        row["task_id"],
                "cpu_limit":      int(row["cpu_limit"]),
                "cpu_usage":      int(row["cpu_usage"]),
                "task_start_time": int(row["task_start_time"]),
            })
    return rows


def save_output(records: list[tuple[str, Any]], path: str) -> None:
    """Write (key, value) output to a text file, one record per line."""
    with open(path, "w") as f:
        for key, val in records:
            f.write(json.dumps({"key": key, "value": val}) + "\n")


def load_output(path: str) -> list[tuple[str, Any]]:
    """Read output written by save_output."""
    import json
    records = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line.strip())
            records.append((obj["key"], obj["value"]))
    return records
