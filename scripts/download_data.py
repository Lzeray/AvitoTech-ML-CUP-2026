#!/usr/bin/env python3
"""Downloads the official competition archive by ranges: the storage limits speed per connection (about 1.5 MB/s).

    python3 scripts/download_data.py /mnt/data/avito-mlcup/competition.zip
    unzip -q competition.zip    # checks CRC of every file
"""
import os
import queue
import sys
import threading
import time
import urllib.request

URL = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"
SIZE = 19246962474
CHUNK = 64 * 1024 * 1024
THREADS = 16


def main(out: str) -> int:
    fd = os.open(out, os.O_CREAT | os.O_RDWR)
    os.ftruncate(fd, SIZE)
    q: queue.Queue[int] = queue.Queue()
    for s in range(0, SIZE, CHUNK):
        q.put(s)
    done, failed, lock, t0 = [0], [], threading.Lock(), time.time()

    def work() -> None:
        while True:
            try:
                s = q.get_nowait()
            except queue.Empty:
                return
            e = min(s + CHUNK, SIZE) - 1
            for attempt in range(30):
                try:
                    req = urllib.request.Request(URL, headers={"Range": f"bytes={s}-{e}"})
                    with urllib.request.urlopen(req, timeout=60) as f:
                        assert f.status == 206
                        pos = s
                        while b := f.read(1 << 20):
                            os.pwrite(fd, b, pos)
                            pos += len(b)
                    assert pos == e + 1, "short read"
                    break
                except Exception as ex:
                    print("retry", s, attempt, ex, flush=True)
                    time.sleep(3 + attempt)
            else:
                failed.append(s)
                continue
            with lock:
                done[0] += e - s + 1
                print(f"{done[0] / 2**30:.1f} GB, {done[0] / 2**20 / (time.time() - t0):.1f} MB/s", flush=True)

    threads = [threading.Thread(target=work) for _ in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    os.close(fd)
    print(f"failed chunks: {len(failed)}, {time.time() - t0:.0f} s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
