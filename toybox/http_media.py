"""Bounded-memory file responses with single-range support (RFC 9110)."""
import mimetypes
import os
import re
from email.utils import formatdate, parsedate_to_datetime
from pathlib import Path

CHUNK_SIZE = 256 * 1024


class UnsatisfiableRange(ValueError):
    pass


def parse_range(header, size):
    """Return inclusive (start, end); ignore unsupported or malformed ranges."""
    if not header or size < 0:
        return None
    match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", header.strip(), re.I)
    if not match:
        return None  # no multipart range support; HTTP 200 is permitted
    first, last = match.groups()
    if not first and not last:
        return None
    if not first:
        count = int(last)
        if not size or not count:
            raise UnsatisfiableRange
        return max(0, size - count), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size or end < start:
        raise UnsatisfiableRange
    return start, min(end, size - 1)


def _matches_if_range(value, etag, modified):
    if not value:
        return True
    if value.startswith('"'):
        return value == etag
    try:
        return int(parsedate_to_datetime(value).timestamp()) >= int(modified)
    except (TypeError, ValueError, OverflowError):
        return False


def send_file(handler, path, *, cache_control="private, no-cache"):
    """Open once and stream chunks. HEAD, range, and conditional requests are supported."""
    path = Path(path)
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        file = path.open("rb")
    except (OSError, ValueError):
        handler.send_error(404)
        return
    with file:
        stat = os.fstat(file.fileno())
        size = stat.st_size
        etag = f'"{stat.st_mtime_ns:x}-{size:x}"'
        modified = formatdate(stat.st_mtime, usegmt=True)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        value = handler.headers.get("If-None-Match", "")
        if value and any(x.strip().removeprefix("W/") in ("*", etag) for x in value.split(",")):
            handler.send_response(304)
            handler.send_header("ETag", etag)
            handler.send_header("Last-Modified", modified)
            handler.send_header("Cache-Control", cache_control)
            handler.end_headers()
            return
        if not value and handler.headers.get("If-Modified-Since"):
            try:
                fresh = int(parsedate_to_datetime(handler.headers["If-Modified-Since"]).timestamp()) >= int(stat.st_mtime)
            except (TypeError, ValueError, OverflowError):
                fresh = False
            if fresh:
                handler.send_response(304)
                handler.send_header("ETag", etag)
                handler.send_header("Last-Modified", modified)
                handler.send_header("Cache-Control", cache_control)
                handler.end_headers()
                return
        range_header = handler.headers.get("Range") if handler.command == "GET" else None
        if not _matches_if_range(handler.headers.get("If-Range"), etag, stat.st_mtime):
            range_header = None
        try:
            region = parse_range(range_header, size)
        except UnsatisfiableRange:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.send_header("Accept-Ranges", "bytes")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        start, end = region or (0, size - 1)
        length = max(0, end - start + 1)
        handler.send_response(206 if region else 200)
        handler.send_header("Content-Type", ctype)
        handler.send_header("Content-Length", str(length))
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("ETag", etag)
        handler.send_header("Last-Modified", modified)
        handler.send_header("Cache-Control", cache_control)
        handler.send_header("X-Content-Type-Options", "nosniff")
        if region:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        handler.end_headers()
        if handler.command == "HEAD":
            return
        try:
            file.seek(start)
            while length:
                chunk = file.read(min(length, CHUNK_SIZE))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                length -= len(chunk)
        except OSError:
            # Headers are already sent. Close instead of appending a JSON error to media.
            handler.close_connection = True
