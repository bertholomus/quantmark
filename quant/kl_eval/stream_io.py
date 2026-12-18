"""Lean, zero-cache HTTP Range readers for pinned Hugging Face Parquet, gzip JSONL, and raw text files."""
from __future__ import annotations

import codecs
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Iterator

HF_BASE = "https://huggingface.co/datasets"
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")


def _auth_headers() -> dict[str, str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    hdrs = {"User-Agent": "kindling-kl-eval-v1/1.0"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    return hdrs


def _urlopen_retry(req: urllib.request.Request, timeout: int = 60, retries: int = 5):
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"HTTP fetch failed after {retries} attempts for {req.full_url}: {last_err}")


def _parse_content_range(header: str | None) -> tuple[int, int, int] | None:
    if not header:
        return None
    m = _CONTENT_RANGE_RE.match(header.strip())
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = -1 if m.group(3) == "*" else int(m.group(3))
    return start, end, total


def _resp_status(resp: Any) -> int:
    st = getattr(resp, "status", None)
    if st is None and hasattr(resp, "getcode"):
        st = resp.getcode()
    return int(st) if st is not None else 0


def hf_resolve_url(dataset: str, revision: str, filename: str) -> str:
    return f"{HF_BASE}/{dataset}/resolve/{revision}/{filename}"


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (avoids downloading multi-GB Parquet shards)."""

    def __init__(self, url: str, timeout: int = 60):
        self.url = url
        self.timeout = timeout
        req = urllib.request.Request(url, method="HEAD", headers=_auth_headers())
        with _urlopen_retry(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl is None:
                raise RuntimeError(f"No Content-Length header for {url}")
            self._size = int(cl)
            self._final_url = resp.geturl()
        self._pos = 0
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self._pos = max(0, min(self._size, self._pos))
        return self._pos

    def read(self, size: int | None = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            if size == 0:
                return b""
            end = min(self._size - 1, self._pos + size - 1)
        expected_len = end - self._pos + 1
        hdrs = _auth_headers()
        hdrs["Range"] = f"bytes={self._pos}-{end}"
        req = urllib.request.Request(self._final_url, headers=hdrs)
        with _urlopen_retry(req, timeout=self.timeout) as resp:
            status = _resp_status(resp)
            if status != 206:
                raise RuntimeError(
                    f"Expected HTTP 206 Partial Content for {self._final_url} Range bytes={self._pos}-{end}, got {status}"
                )
            cr = _parse_content_range(resp.headers.get("Content-Range"))
            if cr is None or cr[0] != self._pos or cr[1] != end or (cr[2] != -1 and cr[2] != self._size):
                raise RuntimeError(
                    f"Unexpected Content-Range {resp.headers.get('Content-Range')!r} for bytes={self._pos}-{end}/{self._size}"
                )
            data = resp.read()
        if len(data) != expected_len:
            raise RuntimeError(
                f"Short HTTP Range read for {self._final_url}: expected {expected_len} bytes, got {len(data)}"
            )
        self._pos += len(data)
        self.bytes_fetched += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def read_parquet_row_groups(
    dataset: str,
    revision: str,
    filename: str,
    row_groups: list[int],
    columns: list[str] | None = None,
    *,
    include_row_loc: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Read only selected row groups of a remote Parquet file via HTTP Range. Returns (rows, num_row_groups)."""
    import pyarrow.parquet as pq

    url = hf_resolve_url(dataset, revision, filename)
    hf = HttpRangeFile(url)
    pf = pq.ParquetFile(hf)
    n_rg = pf.num_row_groups
    out: list[dict[str, Any]] = []
    for rg in row_groups:
        idx = rg % n_rg
        tbl = pf.read_row_group(idx, columns=columns)
        cols = tbl.column_names
        py_cols = {c: tbl[c].to_pylist() for c in cols}
        for i in range(tbl.num_rows):
            row = {c: py_cols[c][i] for c in cols}
            if include_row_loc:
                row["_rg_idx"] = idx
                row["_rg_row"] = i
            out.append(row)
    return out, n_rg


def _validate_range_response(resp: Any, url: str, byte_offset: int, max_bytes: int) -> tuple[bool, int | None]:
    """Validate Range response strictly; return `(at_eof, expected_len)`."""
    if byte_offset < 0 or max_bytes <= 0:
        raise ValueError(f"Invalid range parameters: byte_offset={byte_offset}, max_bytes={max_bytes}")
    status = _resp_status(resp)
    if status == 206:
        cr = _parse_content_range(resp.headers.get("Content-Range"))
        if cr is None or cr[0] != byte_offset or cr[1] < cr[0] or (cr[2] != -1 and cr[1] >= cr[2]):
            raise RuntimeError(
                f"Unexpected Content-Range {resp.headers.get('Content-Range')!r} for offset {byte_offset} on {url}"
            )
        expected_len = cr[1] - cr[0] + 1
        if expected_len > max_bytes:
            raise RuntimeError(
                f"HTTP 206 Content-Range length {expected_len} exceeds requested max_bytes={max_bytes} for {url}"
            )
        at_eof = cr[2] > 0 and (cr[1] + 1) == cr[2]
        return at_eof, expected_len
    if status == 200:
        if byte_offset > 0:
            raise RuntimeError(
                f"Expected HTTP 206 Partial Content for {url} at offset {byte_offset}, got {status}"
            )
        cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
        if cl is not None:
            try:
                if int(cl) > max_bytes:
                    raise RuntimeError(
                        f"HTTP 200 Content-Length {cl} exceeds max_bytes={max_bytes} for {url}"
                    )
            except ValueError:
                pass
        return True, None
    raise RuntimeError(f"Unexpected HTTP status {status} for {url}")


def _read_bounded_response(resp: Any, url: str, max_bytes: int, expected_len: int | None) -> bytes:
    """Read response body strictly bounded by `max_bytes` and exact `expected_len` (when 206)."""
    raw = resp.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise RuntimeError(f"HTTP response for {url} exceeded max_bytes={max_bytes}")
    if expected_len is not None and len(raw) != expected_len:
        raise RuntimeError(
            f"HTTP 206 length mismatch for {url}: expected {expected_len} bytes, got {len(raw)}"
        )
    return raw


def stream_gzip_jsonl(
    dataset: str,
    revision: str,
    filename: str,
    *,
    skip_rows: int = 0,
    max_rows: int = 200,
    max_compressed_bytes: int = 16 * 1024 * 1024,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream lines from a remote .json.gz / .jsonl.gz file using bounded HTTP chunks and incremental UTF-8 decoding."""
    url = hf_resolve_url(dataset, revision, filename)
    hdrs = _auth_headers()
    hdrs["Range"] = f"bytes=0-{max_compressed_bytes - 1}"
    req = urllib.request.Request(url, headers=hdrs)
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    yielded = 0
    row_idx = 0
    total_compressed = 0

    with _urlopen_retry(req, timeout=90) as resp:
        _, expected_len = _validate_range_response(resp, url, 0, max_compressed_bytes)
        while True:
            remaining = max_compressed_bytes - total_compressed + 1
            read_sz = min(65536, remaining)
            chunk = resp.read(read_sz)
            if not chunk:
                break
            total_compressed += len(chunk)
            if total_compressed > max_compressed_bytes:
                raise RuntimeError(
                    f"Compressed HTTP response for {url} exceeded max_compressed_bytes={max_compressed_bytes}"
                )
            while chunk:
                if dec.eof:
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                buf += utf8_dec.decode(dec.decompress(chunk), final=False)
                chunk = dec.unused_data
            lines = buf.split("\n")
            buf = lines.pop()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if row_idx < skip_rows:
                    row_idx += 1
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    row_idx += 1
                    continue
                yield row_idx, obj
                row_idx += 1
                yielded += 1
                if yielded >= max_rows:
                    return
        if expected_len is not None and total_compressed != expected_len:
            raise RuntimeError(
                f"HTTP 206 compressed length mismatch for {url}: expected {expected_len} bytes, got {total_compressed}"
            )
        tail_bytes = dec.flush()
        buf += utf8_dec.decode(tail_bytes, final=True)
        if buf.strip() and yielded < max_rows:
            if row_idx >= skip_rows:
                try:
                    obj = json.loads(buf.strip())
                    yield row_idx, obj
                except json.JSONDecodeError:
                    pass


def stream_jsonl_range(
    dataset: str,
    revision: str,
    filename: str,
    *,
    byte_offset: int = 0,
    max_bytes: int = 4 * 1024 * 1024,
    max_rows: int = 400,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream valid JSONL objects from an arbitrary byte offset of a remote uncompressed JSONL file.

    Splits raw bytes on `b'\\n'` before UTF-8 decoding so partial multi-byte UTF-8 sequences at
    range boundaries are dropped cleanly rather than corrupted.
    """
    raw_lines = _line_range(hf_resolve_url(dataset, revision, filename), byte_offset, max_bytes)
    yielded = 0
    for i, raw_line in enumerate(raw_lines):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            line = raw_line.decode("utf-8")
            obj = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        yield i, obj
        yielded += 1
        if yielded >= max_rows:
            return


def fetch_text_range(
    dataset: str,
    revision: str,
    filename: str,
    *,
    byte_offset: int = 0,
    num_bytes: int = 2 * 1024 * 1024,
) -> str:
    """Fetch a clean line-aligned UTF-8 slice of a remote raw text/log file via HTTP Range."""
    raw_lines = _line_range(hf_resolve_url(dataset, revision, filename), byte_offset, num_bytes)
    decoded: list[str] = []
    for ln in raw_lines:
        try:
            decoded.append(ln.rstrip(b"\r").decode("utf-8"))
        except UnicodeDecodeError:
            continue
    return "\n".join(decoded)


def _line_range(url: str, offset: int, size: int) -> list[bytes]:
    if offset < 0 or size <= 0:
        raise ValueError("Invalid byte range")
    # One byte of lookbehind distinguishes an exact resume from a partial line.
    start = max(0, offset - 1)
    limit = offset + size - start
    headers = _auth_headers()
    headers["Range"] = f"bytes={start}-{offset + size - 1}"
    with _urlopen_retry(urllib.request.Request(url, headers=headers), timeout=90) as resp:
        at_eof, expected_len = _validate_range_response(resp, url, start, limit)
        raw = _read_bounded_response(resp, url, limit, expected_len)
    lines = raw.split(b"\n")
    if offset:
        # If raw[0] is a newline this removes only the empty lookbehind.
        lines = lines[1:]
    return lines if at_eof else lines[:-1]
