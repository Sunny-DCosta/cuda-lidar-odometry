"""Fetch a subset of a remote ZIP without downloading the whole archive.

KITTI's odometry Velodyne archive is one ~85GB zip covering all 22
sequences; there's no per-sequence download from the official site. This
exploits two facts: (1) the S3-hosted file supports HTTP range requests,
and (2) a ZIP's central directory (a table of contents at the END of the
file) lets us locate any entry's byte offset without reading the rest of
the archive. So we fetch only the central directory plus the specific
entries we want.

Run:  python fetch_kitti_partial.py <zip_url> <prefix> <dest_dir> [--list-only]
"""

import argparse
import io
import sys
import zipfile
from pathlib import Path

import requests


class HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable file-like view over a remote file via HTTP
    Range requests -- just enough for zipfile.ZipFile to parse and
    extract specific entries without downloading the whole object."""

    def __init__(self, url, session=None):
        self.url = url
        self.session = session or requests.Session()
        self.pos = 0
        resp = self.session.head(url, allow_redirects=True, timeout=30)
        resp.raise_for_status()
        if resp.headers.get("Accept-Ranges", "").lower() != "bytes":
            raise RuntimeError("server does not advertise range support")
        self.size = int(resp.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = len(b)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        headers = {"Range": f"bytes={self.pos}-{end}"}
        resp = self.session.get(self.url, headers=headers, timeout=60)
        resp.raise_for_status()
        data = resp.content
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_url")
    parser.add_argument("prefix", help="entry-name prefix to extract, e.g. sequences/04/")
    parser.add_argument("dest_dir")
    parser.add_argument("--list-only", action="store_true",
                        help="just list matching entries and total size")
    args = parser.parse_args()

    print(f"Opening remote zip (central directory only): {args.zip_url}")
    rf = HTTPRangeFile(args.zip_url)
    print(f"Archive size: {rf.size / 1e9:.2f} GB")

    with zipfile.ZipFile(rf) as zf:
        members = [i for i in zf.infolist() if i.filename.startswith(args.prefix)]
        total = sum(i.file_size for i in members)
        print(f"{len(members)} entries match prefix '{args.prefix}', "
              f"{total / 1e6:.1f} MB uncompressed")

        if args.list_only:
            for m in members[:10]:
                print(" ", m.filename, m.file_size)
            if len(members) > 10:
                print(f"  ... and {len(members) - 10} more")
            return

        dest = Path(args.dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(members):
            zf.extract(m, path=dest)
            if (i + 1) % 25 == 0 or i + 1 == len(members):
                print(f"  extracted {i + 1}/{len(members)}", flush=True)

        print(f"Done. Wrote {len(members)} files under {dest / args.prefix}")


if __name__ == "__main__":
    main()
