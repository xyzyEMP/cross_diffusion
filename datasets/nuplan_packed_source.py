from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path

import numpy as np


class PackedNuPlanSource:
    """Read selected per-scenario NPZs from indexed concatenated pack shards."""

    def __init__(self, root, manifest, sample_names):
        self.root = Path(root).resolve(strict=True)
        pack_manifest = json.loads(Path(manifest).read_text())
        if (not isinstance(pack_manifest, dict) or type(pack_manifest.get("format_version")) is not int
                or pack_manifest["format_version"] != 1):
            raise ValueError("Packed source manifest must have format_version 1")
        shards = pack_manifest.get("shards")
        if not isinstance(shards, list) or not shards:
            raise ValueError("Packed source manifest must contain shards")

        selected = {}
        for row, encoded_name in enumerate(sample_names):
            name = encoded_name.decode()
            if name in selected:
                raise ValueError(f"Duplicate selected source window: {name}")
            selected[name] = row
        self.shard_paths = []
        self.shard_ids = np.full(len(sample_names), -1, dtype=np.int32)
        self.offsets = np.zeros(len(sample_names), dtype=np.int64)
        self.lengths = np.zeros(len(sample_names), dtype=np.int64)
        shard_names = set()

        for shard_number, shard in enumerate(shards):
            if not isinstance(shard, dict):
                raise ValueError("Packed source shard entries must be objects")
            shard_id = shard.get("shard_id")
            if type(shard_id) is not int or shard_id < 0 or shard_id in shard_names:
                raise ValueError("Packed source shard IDs must be unique nonnegative integers")
            shard_names.add(shard_id)
            pack_size, sample_count = shard.get("pack_size"), shard.get("sample_count")
            if type(pack_size) is not int or pack_size < 0 or type(sample_count) is not int or sample_count < 1:
                raise ValueError(f"Invalid pack_size or sample_count for shard {shard_id}")
            pack_path = self._resolve_file(shard.get("pack"), f"pack for shard {shard_id}")
            if pack_path.stat().st_size != pack_size:
                raise ValueError(f"Pack size differs from manifest for shard {shard_id}")
            self.shard_paths.append(str(pack_path))

            index_path = self._resolve_file(shard.get("index"), f"index for shard {shard_id}")
            index = json.loads(index_path.read_text())
            if (not isinstance(index, dict) or type(index.get("format_version")) is not int
                    or index["format_version"] != 1
                    or index.get("shard_id") != shard_id
                    or index.get("pack_size") != pack_size or index.get("sample_count") != sample_count
                    or not isinstance(index.get("entries"), list)
                    or len(index["entries"]) != sample_count):
                raise ValueError(f"Invalid pack index for shard {shard_id}")
            for entry in index["entries"]:
                if not isinstance(entry, dict):
                    raise ValueError(f"Invalid entry in pack index for shard {shard_id}")
                name, offset, length = entry.get("name"), entry.get("offset"), entry.get("length")
                if not isinstance(name, str) or not name or type(offset) is not int or type(length) is not int:
                    raise ValueError(f"Invalid entry in pack index for shard {shard_id}")
                if offset < 0 or length < 1 or offset + length > pack_size:
                    raise ValueError(f"Pack entry is outside shard {shard_id}: {name}")
                row = selected.get(name)
                if row is not None:
                    if self.shard_ids[row] != -1:
                        raise ValueError(f"Selected source window occurs more than once in pack indexes: {name}")
                    self.shard_ids[row] = shard_number
                    self.offsets[row] = offset
                    self.lengths[row] = length

        if pack_manifest.get("sample_count") != sum(shard["sample_count"] for shard in shards):
            raise ValueError("Packed source sample_count differs from shard indexes")
        missing_rows = np.flatnonzero(self.shard_ids < 0)
        if len(missing_rows):
            missing = sample_names[int(missing_rows[0])].decode()
            raise ValueError(f"Selected source window is missing from pack indexes: {missing}")
        self._fds = OrderedDict()
        self._fd_pid = os.getpid()
        self.keep_shards_open = False

    def _resolve_file(self, value, label):
        if not isinstance(value, str) or not value or "\\" in value:
            raise ValueError(f"Invalid relative path for {label}")
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"Unsafe path for {label}: {value!r}")
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"Invalid path for {label}: {value!r}")
        return path

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fds"] = OrderedDict()
        state["_fd_pid"] = None
        return state

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def read(self, row):
        pid = os.getpid()
        if pid != self._fd_pid:
            self.close()
            self._fd_pid = pid
        shard = int(self.shard_ids[row])
        if shard < 0:
            raise ValueError(f"No packed source location for row {row}")
        path = self.shard_paths[shard]
        fd = self._fds.pop(path, None)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
        self._fds[path] = fd
        if not self.keep_shards_open and len(self._fds) > 8:
            _, old_fd = self._fds.popitem(last=False)
            os.close(old_fd)

        offset, remaining = int(self.offsets[row]), int(self.lengths[row])
        chunks = []
        while remaining:
            chunk = os.pread(fd, remaining, offset)
            if not chunk:
                raise OSError(f"Short read from packed source {path} at offset {offset}")
            chunks.append(chunk)
            offset += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
