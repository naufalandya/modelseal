from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from modelseal.domain.models import FileDigest

DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB constant RAM buffer per worker


def _merkle_reduce(leaves: list[bytes]) -> str:
    """Domain-separated binary SHA-256 Merkle root (RFC 6962 style: 0x00 leaf, 0x01 internal node)."""
    if not leaves:
        return hashlib.sha256(b"\x00").hexdigest()
    level = [hashlib.sha256(b"\x00" + leaf).digest() for leaf in leaves]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(hashlib.sha256(b"\x01" + left + right).digest())
        level = nxt
    return level[0].hex()


class StreamingMerkleHasher:
    """O(1)-memory streaming SHA-256 & chunked Merkle tree digest engine for 500 KB to 405B+ models."""

    def __init__(self, *, chunk_size: int = DEFAULT_CHUNK_SIZE, max_workers: int = 4) -> None:
        self.chunk_size = max(4096, chunk_size)
        self.max_workers = max(1, max_workers)

    def hash_file(self, path: Path | str, *, relative_path: str | None = None) -> FileDigest:
        p = Path(path)
        rel = relative_path if relative_path is not None else p.name
        linear = hashlib.sha256()
        chunk_hashes: list[bytes] = []
        total_bytes = 0

        with p.open("rb") as fh:
            while True:
                buf = fh.read(self.chunk_size)
                if not buf:
                    break
                total_bytes += len(buf)
                linear.update(buf)
                chunk_hashes.append(hashlib.sha256(buf).digest())

        return FileDigest(
            relative_path=rel.replace("\\", "/"),
            size_bytes=total_bytes,
            sha256=linear.hexdigest(),
            merkle_root=_merkle_reduce(chunk_hashes),
            chunk_size=self.chunk_size,
            chunk_count=len(chunk_hashes),
        )

    def hash_bundle(self, items: list[tuple[str, Path]]) -> tuple[dict[str, FileDigest], str]:
        """Hash all bundle files deterministically (parallelized across shards) and compute canonical bundle Merkle root."""
        if not items:
            return {}, _merkle_reduce([])

        digests: dict[str, FileDigest] = {}
        if self.max_workers > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(items))) as pool:
                futs = [(rel, pool.submit(self.hash_file, p, relative_path=rel)) for rel, p in items]
                for rel, fut in futs:
                    digests[rel] = fut.result()
        else:
            for rel, p in items:
                digests[rel] = self.hash_file(p, relative_path=rel)

        # Canonical sorted Merkle root over (relative_path, file_merkle_root, size_bytes)
        ordered_leaves: list[bytes] = []
        for rel in sorted(digests.keys()):
            d = digests[rel]
            entry = f"{d.relative_path}\x00{d.merkle_root}\x00{d.size_bytes}".encode("utf-8")
            ordered_leaves.append(hashlib.sha256(entry).digest())
        return digests, _merkle_reduce(ordered_leaves)
