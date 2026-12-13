"""Download the official COCO train2017 archive with resumable byte ranges."""

import hashlib
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen


ARCHIVE = Path(__file__).resolve().parent / "datasets" / "downloads" / "train2017.zip"
ARCHIVE_SIZE = 19_336_861_798
ARCHIVE_SHA256 = "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929"
URLS = (
    "http://images.cocodataset.org/zips/train2017.zip",
    "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/zips/train2017.zip",
)
SEGMENT_SIZE = 16 * 1024**2
WORKERS = 20


def check_archive(path):
    if path.stat().st_size != ARCHIVE_SIZE:
        raise ValueError(f"Unexpected COCO archive length: {path.stat().st_size:,}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"COCO train2017 archive SHA-256 mismatch: {digest}")
    print(f"{path.name}: SHA-256 {digest}", flush=True)


def byte_range(index):
    start = index * SEGMENT_SIZE
    return start, min(start + SEGMENT_SIZE, ARCHIVE_SIZE)


def fetch_segment(index):
    start, stop = byte_range(index)
    size = stop - start
    expected = f"bytes {start}-{stop - 1}/{ARCHIVE_SIZE}"
    for attempt in range(6):
        url = URLS[attempt % len(URLS)]
        request = Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
        try:
            with urlopen(request, timeout=20) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"unexpected HTTP range: {response.status} {response.headers.get('Content-Range')}")
                payload = bytearray()
                deadline = monotonic() + 65
                while len(payload) < size:
                    data = response.read(min(256 * 1024, size - len(payload)))
                    if not data:
                        raise ValueError("incomplete range response")
                    payload.extend(data)
                    if monotonic() > deadline:
                        raise TimeoutError("range deadline exceeded")
            return index, payload
        except (OSError, ValueError) as error:
            if attempt == 5:
                raise RuntimeError(f"COCO segment {index} failed after six attempts") from error
            print(f"Segment {index} attempt {attempt + 1}: {error}. Retrying.", flush=True)


def recorded_segments(partial, journal, count):
    complete = set()
    if not journal.is_file():
        return complete
    with partial.open("rb") as handle:
        for row in journal.read_text(encoding="ascii").splitlines():
            fields = row.split()
            if len(fields) != 2 or not fields[0].isdigit():
                continue
            index = int(fields[0])
            if not 0 <= index < count or index in complete:
                continue
            start, stop = byte_range(index)
            handle.seek(start)
            data = handle.read(stop - start)
            if len(data) == stop - start and hashlib.sha256(data).hexdigest() == fields[1]:
                complete.add(index)
    return complete


def download():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.is_file():
        check_archive(ARCHIVE)
        return

    partial = ARCHIVE.with_suffix(".zip.part")
    journal = ARCHIVE.with_suffix(".zip.ranges")
    if not partial.exists():
        if journal.exists():
            raise FileNotFoundError(f"Missing partial download associated with {journal}")
        partial.touch()

    count = (ARCHIVE_SIZE + SEGMENT_SIZE - 1) // SEGMENT_SIZE
    complete = recorded_segments(partial, journal, count)
    missing = iter(index for index in range(count) if index not in complete)
    print(f"COCO train2017: {len(complete)}/{count} verified segments", flush=True)
    last_update = monotonic()
    with (
        partial.open("r+b") as archive,
        journal.open("a", encoding="ascii") as records,
        ThreadPoolExecutor(max_workers=WORKERS) as pool,
    ):
        active = {
            pool.submit(fetch_segment, index)
            for index in (next(missing, None) for _ in range(WORKERS))
            if index is not None
        }
        try:
            while active:
                finished, active = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    index, payload = future.result()
                    archive.seek(index * SEGMENT_SIZE)
                    archive.write(payload)
                    archive.flush()
                    records.write(f"{index} {hashlib.sha256(payload).hexdigest()}\n")
                    records.flush()
                    complete.add(index)
                    next_index = next(missing, None)
                    if next_index is not None:
                        active.add(pool.submit(fetch_segment, next_index))
                if monotonic() - last_update >= 15 or not active:
                    last_update = monotonic()
                    percent = 100 * len(complete) / count
                    print(f"COCO train2017: {len(complete)}/{count} segments ({percent:.1f}%)", flush=True)
        except BaseException:
            for future in active:
                future.cancel()
            raise
        os.fsync(archive.fileno())
        os.fsync(records.fileno())

    check_archive(partial)
    partial.replace(ARCHIVE)
    journal.unlink()


if __name__ == "__main__":
    download()
