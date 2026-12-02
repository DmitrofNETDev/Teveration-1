"""fastdl: multi-connection, resumable, verified Hugging Face downloader (stdlib only).

    python fastdl.py <jobs.txt> [--conns 12] [--part-mb 32]
    jobs.txt: one line per repo:  <repo_id> <revision|main> <local_dir> [glob ...]

Each file is fetched as byte ranges over a shared pool of connections (one signed CDN URL per file, re-resolved when it
expires), written in place, and resumable from a .fastdl sidecar. LFS files are checked against the Hub's SHA-256.
"""
import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "fastdl/1.0"}
API = "https://huggingface.co"
lock = threading.Lock()
done_bytes = 0


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def api_files(repo, rev):
    req = urllib.request.Request(f"{API}/api/models/{repo}/revision/{rev}?blobs=true", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    return [(s["rfilename"], s.get("size") or 0, (s.get("lfs") or {}).get("sha256")) for s in d["siblings"]], d["sha"]


def resolve(repo, sha, name):
    """the signed CDN URL of a file (or the Hub URL itself for small files served directly)"""
    url = f"{API}/{repo}/resolve/{sha}/{urllib.parse.quote(name)}"
    op = urllib.request.build_opener(NoRedirect)
    for _ in range(6):
        try:
            op.open(urllib.request.Request(url, headers=UA, method="HEAD"), timeout=60)
            return url
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers["Location"]
                url = loc if loc.startswith("http") else API + loc
                if "huggingface.co" != urllib.parse.urlparse(url).netloc:
                    return url
                continue
            raise
    return url


class File:
    def __init__(self, repo, sha, name, size, digest, dest, part):
        self.repo, self.sha, self.name, self.size, self.digest, self.dest = repo, sha, name, size, digest, dest
        self.side = dest + ".fastdl"
        self.parts = [(o, min(o + part, size) - 1) for o in range(0, size, part)]
        self.have = set()
        if os.path.exists(self.side) and os.path.exists(dest) and os.path.getsize(dest) == size:
            try:
                self.have = set(json.load(open(self.side)))
            except Exception:
                self.have = set()
        self.url, self.url_t, self.ulock = None, 0, threading.Lock()

    def complete(self):
        return os.path.exists(self.dest) and os.path.getsize(self.dest) == self.size and not os.path.exists(self.side)

    def get_url(self, force=False):
        with self.ulock:
            if force or self.url is None or time.time() - self.url_t > 1500:
                self.url, self.url_t = resolve(self.repo, self.sha, self.name), time.time()
            return self.url

    def prepare(self):
        os.makedirs(os.path.dirname(self.dest) or ".", exist_ok=True)
        if not (os.path.exists(self.dest) and os.path.getsize(self.dest) == self.size):
            with open(self.dest, "wb") as f:
                f.truncate(self.size)
            self.have = set()
        json.dump(sorted(self.have), open(self.side, "w"))

    def fetch(self, i):
        global done_bytes
        a, b = self.parts[i]
        err = None
        for attempt in range(8):
            got = 0
            try:
                req = urllib.request.Request(self.get_url(attempt > 0 and attempt % 2 == 0), headers={**UA, "Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=60) as r, open(self.dest, "r+b") as f:
                    if r.status != 206 and not (a == 0 and b == self.size - 1):
                        raise IOError(f"no range support: HTTP {r.status}")
                    f.seek(a)
                    t_start = time.time()
                    while True:
                        buf = r.read(1 << 18)
                        if not buf:
                            break
                        f.write(buf)
                        got += len(buf)
                        with lock:
                            done_bytes += len(buf)
                        # a connection that trickles never hits the socket timeout: drop it and retry on a fresh one
                        el = time.time() - t_start
                        if el > 25 and got / el < 60_000:
                            raise IOError(f"stalled at {got / el / 1000:.0f} kB/s")
                if got != b - a + 1:
                    raise IOError(f"short read {got}/{b - a + 1}")
                with lock:
                    self.have.add(i)
                    json.dump(sorted(self.have), open(self.side, "w"))
                return
            except Exception as e:
                err = e
                with lock:
                    done_bytes -= got
                time.sleep(1 + attempt)
        raise RuntimeError(f"{self.name} part {i}: {err}")

    def finish(self):
        if self.digest:
            h = hashlib.sha256()
            with open(self.dest, "rb") as f:
                for buf in iter(lambda: f.read(1 << 24), b""):
                    h.update(buf)
            if h.hexdigest() != self.digest:
                os.remove(self.side)
                os.replace(self.dest, self.dest + ".corrupt")
                return False
        os.remove(self.side)
        return True


def main():
    global done_bytes
    args = sys.argv[1:]
    conns = int(args[args.index("--conns") + 1]) if "--conns" in args else 12
    part = (int(args[args.index("--part-mb") + 1]) if "--part-mb" in args else 32) << 20
    files = []
    for line in open(args[0], encoding="utf-8"):
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        repo, rev, local, globs = t[0], t[1], t[2], t[3:]
        sibs, sha = api_files(repo, rev)
        for name, size, digest in sibs:
            if globs and not any(fnmatch.fnmatch(name, g) for g in globs):
                continue
            files.append(File(repo, sha, name, size, digest, os.path.join(local, *name.split("/")), part))
    todo = [f for f in files if not f.complete()]
    total = sum(f.size for f in files)
    for f in todo:
        f.prepare()
    done_bytes = sum(f.size for f in files if f.complete()) + sum(f.parts[i][1] - f.parts[i][0] + 1 for f in todo for i in f.have)
    print(f"{len(files)} files, {total / 1e9:.2f} GB; {len(todo)} to fetch, {done_bytes / 1e9:.2f} GB already here", flush=True)
    jobs = [(f, i) for f in todo for i in range(len(f.parts)) if i not in f.have]     # in the order of jobs.txt
    left = {id(f): sum(1 for i in range(len(f.parts)) if i not in f.have) for f in todo}
    bad, t0, last = [], time.time(), [time.time(), done_bytes]
    for f in todo:
        if left[id(f)] == 0:                                                         # empty, or all parts were already here
            ok = f.finish()
            print(f"  {'ok ' if ok else 'SHA MISMATCH '} {f.size / 1e9:7.3f} GB  {f.repo}/{f.name}", flush=True)
    with cf.ThreadPoolExecutor(conns) as ex:
        futs = {ex.submit(f.fetch, i): f for f, i in jobs}
        for fu in cf.as_completed(futs):
            f = futs[fu]
            try:
                fu.result()
            except Exception as e:
                bad.append(str(e))
                print("ERROR", e, flush=True)
                continue
            left[id(f)] -= 1
            if left[id(f)] == 0:
                ok = f.finish()
                print(f"  {'ok ' if ok else 'SHA MISMATCH '} {f.size / 1e9:7.3f} GB  {f.repo}/{f.name}", flush=True)
                if not ok:
                    bad.append(f.name + " sha mismatch")
            if time.time() - last[0] > 20:
                rate = (done_bytes - last[1]) / (time.time() - last[0]) / 1e6
                eta = (total - done_bytes) / 1e6 / max(rate, 0.1) / 60
                print(f"[{time.strftime('%H:%M:%S')}] {done_bytes / 1e9:.2f}/{total / 1e9:.2f} GB  {rate:.1f} MB/s  eta {eta:.0f} min", flush=True)
                last[:] = [time.time(), done_bytes]
    print(f"DONE in {(time.time() - t0) / 60:.1f} min, {len(bad)} problems", flush=True)
    for b in bad:
        print("  problem:", b)


if __name__ == "__main__":
    main()
