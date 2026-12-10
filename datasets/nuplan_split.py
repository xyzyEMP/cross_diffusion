from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from urllib.parse import quote


_SPLITS = ("train", "test", "val")
_SAMPLE_COUNT = 1_000_000


def _read_json(path):
    return json.loads(Path(path).read_text())


def _wait_for_plan(split_run):
    plan_path = split_run / "split_plan.json"
    failure_path = split_run / "failure.json"
    while True:
        if plan_path.exists():
            try:
                plan = _read_json(plan_path)
            except json.JSONDecodeError:
                if failure_path.exists():
                    raise RuntimeError(f"Split preparation failed: {failure_path}")
                time.sleep(5)
                continue
            if not isinstance(plan, dict):
                raise ValueError(f"Split plan must be a JSON object: {plan_path}")
            if plan.get("status") == "complete":
                return plan, plan_path
        if failure_path.exists():
            raise RuntimeError(f"Split preparation failed: {failure_path}")
        time.sleep(5)


def _load_split_mapping(split_run, plan, logs):
    mapping_path = split_run / "mapping.sqlite"
    if plan.get("mapping_db") != str(mapping_path):
        raise ValueError("Split plan mapping_db does not point to this run's mapping.sqlite")
    uri = "file:" + quote(str(mapping_path), safe="/") + "?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        columns = {row[1] for row in con.execute("PRAGMA table_info(samples)")}
        if not {"name", "token", "log", "split"} <= columns:
            raise ValueError("Split mapping samples table has an unexpected schema")
        rows = {}
        tokens = set()
        counts = {split: 0 for split in _SPLITS}
        logs_by_split = {split: set() for split in _SPLITS}
        for name, token, log, split in con.execute(
            "SELECT name,token,log,split FROM samples"
        ):
            if (not isinstance(name, str) or not name.endswith(".npz") or "/" in name
                    or "\\" in name or not isinstance(token, str) or not token
                    or not isinstance(log, str) or not log or split not in _SPLITS
                    or logs.get(log) != split or name in rows or token in tokens):
                raise ValueError(f"Invalid or duplicate sample in split mapping: {name!r}")
            rows[name] = split
            tokens.add(token)
            counts[split] += 1
            logs_by_split[split].add(log)
        if len(rows) != _SAMPLE_COUNT:
            raise ValueError(f"Split mapping has {len(rows)} samples; expected {_SAMPLE_COUNT}")
        if any(counts[s] != plan["splits"][s].get("samples") for s in _SPLITS):
            raise ValueError("Split mapping sample counts disagree with split_plan.json")
        if any(len(logs_by_split[s]) != plan["splits"][s].get("logs") for s in _SPLITS):
            raise ValueError("Split mapping log counts disagree with split_plan.json")
        return rows, counts
    finally:
        con.close()


def _train_names_in_source_order(source_list, mapping):
    names = _read_json(source_list)
    if not isinstance(names, list) or len(names) != _SAMPLE_COUNT:
        raise ValueError(f"Canonical NPZ list must contain {_SAMPLE_COUNT} names: {source_list}")
    train_names = []
    for name in names:
        if not isinstance(name, str) or not name.endswith(".npz") or "/" in name or "\\" in name:
            raise ValueError(f"Invalid canonical NPZ basename: {name!r}")
        split = mapping.pop(name, None)
        if split is None:
            raise ValueError(f"Canonical NPZ list has an unknown or repeated sample: {name!r}")
        if split == "train":
            train_names.append(name)
    if mapping:
        raise ValueError(f"Canonical NPZ list is missing {len(mapping)} mapped samples")
    return train_names


def _validate_pack_manifest(pack_manifest):
    pack_path = Path(pack_manifest).resolve(strict=True)
    manifest = _read_json(pack_path)
    shards = manifest.get("shards") if isinstance(manifest, dict) else None
    if (not isinstance(manifest, dict) or manifest.get("format_version") != 1
            or manifest.get("sample_count") != _SAMPLE_COUNT
            or manifest.get("source_list_count") != _SAMPLE_COUNT
            or not isinstance(manifest.get("source_list"), str)
            or not isinstance(shards, list) or not shards
            or any(not isinstance(shard, dict) for shard in shards)
            or sum(shard.get("sample_count", 0) for shard in shards) != _SAMPLE_COUNT):
        raise ValueError("Pack manifest does not describe the expected 1M-sample corpus")
    return pack_path, manifest


def _support_log_provenance(support_logs, logs):
    if support_logs is None:
        return {}
    support_path = Path(support_logs).resolve(strict=True)
    names = _read_json(support_path)
    if (not isinstance(names, list) or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"Support logs must be a JSON list of unique nonempty stems: {support_path}")
    heldout = [name for name in names if name in logs and logs[name] != "train"]
    if heldout:
        raise ValueError(f"Support logs include held-out val/test logs: {heldout}")
    in_train = [name for name in names if logs.get(name) == "train"]
    outside = [name for name in names if name not in logs]
    return {
        "support_logs_path": str(support_path),
        "support_logs_train": in_train,
        "support_logs_train_count": len(in_train),
        "support_logs_outside_corpus": outside,
        "support_logs_outside_corpus_count": len(outside),
    }


def wait_for_train_manifest(split_run, destination, pack_manifest, *, support_logs=None):
    """Wait for the completed seed-11 split and write its train names in source order."""
    split_run = Path(split_run).resolve(strict=True)
    if not split_run.is_dir():
        raise ValueError(f"Split run is not a directory: {split_run}")
    plan, plan_path = _wait_for_plan(split_run)
    if plan.get("seed") != 11:
        raise ValueError("Completed split plan does not use seed 11")
    mapping_summary = plan.get("mapping", {})
    if (not isinstance(mapping_summary, dict)
            or mapping_summary.get("target_samples") != _SAMPLE_COUNT
            or mapping_summary.get("matched_samples") != _SAMPLE_COUNT
            or mapping_summary.get("missing") != 0
            or mapping_summary.get("duplicates") != 0
            or mapping_summary.get("log_disjoint") is not True):
        raise ValueError("Completed split plan does not certify the 1M log-disjoint mapping")
    if set(plan.get("splits", {})) != set(_SPLITS):
        raise ValueError("Completed split plan must contain train, test, and val")
    if any(not isinstance(plan["splits"][s], dict) for s in _SPLITS):
        raise ValueError("Completed split plan has invalid split metadata")

    logs_path = split_run / "logs.json"
    logs = _read_json(logs_path)
    if (not isinstance(logs, dict) or not logs
            or any(not isinstance(log, str) or split not in _SPLITS for log, split in logs.items())):
        raise ValueError("Split logs.json contains invalid assignments")
    if any(plan["splits"][s].get("logs") != sum(v == s for v in logs.values()) for s in _SPLITS):
        raise ValueError("Split plan log counts disagree with logs.json")
    support_provenance = _support_log_provenance(support_logs, logs)

    mapping, counts = _load_split_mapping(split_run, plan, logs)
    if sum(counts.values()) != _SAMPLE_COUNT:
        raise ValueError("Split mapping counts do not sum to 1M")
    source_list = Path(plan["source_npz_list"]).resolve(strict=True)
    train_names = _train_names_in_source_order(source_list, mapping)
    if len(train_names) != counts["train"]:
        raise ValueError("Train manifest size disagrees with split mapping")
    pack_path, pack = _validate_pack_manifest(pack_manifest)

    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(train_names, stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    return {
        "manifest_path": str(destination),
        "train_size": len(train_names),
        "split": "train",
        "seed": 11,
        "split_run": str(split_run),
        "split_plan": str(plan_path),
        "mapping_db": plan["mapping_db"],
        "pack_manifest": str(pack_path),
        "pack_source_list": pack["source_list"],
        "source_npz_list": str(source_list),
        "git_commit": plan.get("git_commit"),
        "sample_order": "canonical source list order",
        **support_provenance,
    }
