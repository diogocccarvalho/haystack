#!/usr/bin/env python3
"""haystack — semantic router + deterministic editor for a local markdown vault.

Local, zero-API: points at ANY OpenAI-compatible /v1/embeddings endpoint
(llama.cpp, Ollama, LM Studio, remote). Learns from your corrections.

Usage:
  haystack.py reindex                  # incremental reindex
  haystack.py query <text> [-k N]      # top-N: path<TAB>heading<TAB>score<TAB>snippet
  haystack.py find-file <words>        # best path only
  haystack.py append <file> <heading> <text> [--dry-run]
  haystack.py frontmatter <file> k=v [--dry-run]
  haystack.py new-note <dir> <name> ["Title"] [--dry-run]
  haystack.py learn "<query>" <path>   # teach a correction
  haystack.py review <text>            # interactive feedback loop
  haystack.py resolve <file> [args...]  # run the note's `script:` (needs eval: yes)
                                       #   [--materialize] write output into the note
                                       #   [--no-cache]    bypass resolve cache
  haystack.py recent [n] [op]          # last n logged events (query/append/...)
  haystack.py clusters                 # semantic cluster pass output (labels+members)
  haystack.py aliases                  # mine nickname candidates per folder
  haystack.py audit                    # reindex + run QA pairs (exit 1 on miss)
  haystack.py pick-encoder <url> [--pairs f] [--limit N] [--yes]
                                       # A/B embeddings endpoints on THIS vault,
                                       # --yes writes the winner to config + rebuilds

Config: ~/.config/notes-router/config.toml (override with NR_CONFIG).
See config.toml in this repo for every option.
"""
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter
import urllib.request
from pathlib import Path

import numpy as np

__version__ = "0.1.0"  # single source of truth; surfaced by /health

def _default_cfg():
    # New installs use ~/.config/haystack (setup.sh); legacy installs keep
    # ~/.config/notes-router working. First existing wins.
    for d in ("haystack", "notes-router"):
        p = Path.home() / ".config" / d / "config.toml"
        if p.exists():
            return p
    return Path.home() / ".config/haystack/config.toml"


CFG_PATH = Path(os.environ.get("NR_CONFIG") or _default_cfg())
if not CFG_PATH.exists():
    sys.exit(f"no config at {CFG_PATH} — run setup.sh, or copy config.toml from the repo and edit vault.path")

with open(CFG_PATH, "rb") as f:
    _cfg = tomllib.load(f)

VAULT = Path(_cfg["vault"]["path"]).expanduser()
INDEX_CONV = _cfg["vault"].get("index_convention", "list")
SKIP_PARTS = tuple(_cfg["vault"].get("exclude_dirs", []))
SKIP_FILES = set(_cfg["vault"].get("exclude_files", []))
EXTERNAL = {Path(s).expanduser(): "external/" + Path(s).name
            for s in _cfg["vault"].get("external", [])}
DB = Path(_cfg["index"]["db"]).expanduser()
EMBD_URL = _cfg["embeddings"]["url"]
EMBD_MODEL = _cfg["embeddings"].get("model", "")
QA_FILE = Path(_cfg["audit"]["qa_file"]).expanduser()
LOG_DIR = DB.parent
DATE = time.strftime("%Y-%m-%d")

# scripted notes: a note may declare `script:` in frontmatter and be resolved on
# demand (CLI `resolve`, API /resolve). Never on the /query path — retrieval
# stays pure. Output is opaque: haystack transports stdout, never parses it.
_EXEC = _cfg.get("exec", {})
EXEC_ENABLE = bool(_EXEC.get("enable", True))
EXEC_INTERPRETERS = [str(x) for x in _EXEC.get("interpreters", ["python3", "bash"])]
EXEC_TIMEOUT = float(_EXEC.get("timeout", 10))
EXEC_ALLOW_DIRS = [Path(x).expanduser().resolve()
                   for x in _EXEC.get("allow_dirs", [str(VAULT)])]
INTERP_BY_EXT = {".py": "python3", ".sh": "bash"}
MAX_CAPTURE = 256 * 1024  # stdout/stderr cap: a chatty script must not bloat the index/db


def embed(texts):
    payload = {"input": texts}
    if EMBD_MODEL:
        payload["model"] = EMBD_MODEL
    req = urllib.request.Request(
        EMBD_URL, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    return np.array([d["embedding"] for d in data["data"]], dtype=np.float32)


def embed_resilient(texts):
    """R10: a chunk denser than the embedder's context 500s the whole batch —
    split-on-failure and skip the offending chunk instead of dying (a foreign
    corpus with URLs/code tokens hit this on an otherwise healthy server).
    Returns (vecs, [kept indices])."""
    try:
        return embed(texts), list(range(len(texts)))
    except urllib.error.HTTPError:
        if len(texts) == 1:
            log_edit("embed-skip", f"chunk exceeds ctx, skipped: {texts[0][:60]!r}")
            return np.zeros((0, 384), dtype=np.float32), []
        mid = len(texts) // 2
        v1, k1 = embed_resilient(texts[:mid])
        v2, k2 = embed_resilient(texts[mid:])
        k2 = [i + mid for i in k2]
        return np.vstack([v1, v2]), k1 + k2


def pdf_text(path):
    """Extract text via pdftotext (poppler, preinstalled): one section per
    page, form-feeds as separators. Index-only format: the deterministic
    editor stays markdown-only."""
    import subprocess
    r = subprocess.run(["pdftotext", "-layout", str(path), "-"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return []
    pages = r.stdout.split("\f")
    return [(f"Page {i+1}", pg) for i, pg in enumerate(pages) if pg.strip()]


def chunks_of(path, rel=None):
    """[(heading, text)] per file: title blob + one chunk per ## section.

    Every non-title chunk is prefixed with the document title + relative path
    (poor-man's contextual retrieval: arXiv 2504.19754 found context-enriched
    chunks + BM25-over-context beat plain chunks; this gives BM25/IDF and the
    dense model the document identity in every chunk)."""
    if path.suffix == ".pdf":
        secs = pdf_text(path)
        stem = path.stem
        t = "\n".join(f"## {h}\n{txt}" for h, txt in secs)
        lines = t.split("\n")
        title_blob = [f'title: "{stem}"']
    else:
        t = path.read_text(errors="replace")
        lines = t.split("\n")
        title_blob = []
        for ln in lines[:10]:
            if ln.startswith(("title:", "# ")) and len(ln) > 4:
                title_blob.append(ln)
    title_blob_text = "\n".join(title_blob or lines[:3])
    rel = rel or path.name
    ctx = f"[doc: {rel} | {title_blob_text.splitlines()[0] if title_blob_text else ''}]"
    out, cur_head, cur = [], "(top)", []
    out.append(("(title)", title_blob_text))
    for ln in lines:
        if ln.startswith("## "):
            if cur:
                out.append((cur_head, "\n".join(cur)))
            cur_head, cur = ln[3:].strip(), []
        else:
            cur.append(ln)
    if cur:
        out.append((cur_head, "\n".join(cur)))
    # list-heavy files: one chunk per ~6 lines — big windows dilute
    n_list = sum(1 for ln in lines if ln.strip().startswith(("- ", "* ")))
    if n_list > 20 and len(lines) > 60:
        out = [("(title)", title_blob_text)]
        buf, head_now = [], cur_head
        for ln in lines:
            if ln.startswith("## "):
                if buf:
                    out.append((head_now or "(list)", title_blob_text + "\n" + "\n".join(buf)))
                head_now, buf = ln[3:].strip(), [ln]
            else:
                buf.append(ln)
                if len([b for b in buf if b.strip()]) >= 6:
                    out.append((head_now or "(list)", title_blob_text + "\n" + "\n".join(buf)))
                    buf = []
        if buf and len([b for b in buf if b.strip()]):
            out.append((head_now or "(list)", title_blob_text + "\n" + "\n".join(buf)))
    else:
        # sections longer than ~1 window: slide windows so deep lines surface
        long = []
        for h, txt in out:
            if len(txt) > 1000:
                step, win = 800, 1000
                i = 0
                while i < len(txt):
                    seg = txt[i:i + win].strip()
                    if len(seg) > 200:
                        long.append((f"{h} · L{i + 1}", seg))
                    i += step
            else:
                long.append((h, txt))
        out = long
    final = []
    for h, txt in out:
        txt = txt.strip()
        if not txt:
            continue
        if h != "(title)":
            txt = (ctx + "\n" + txt)[:1000]
        final.append((h, txt))
    # scripted notes: `asks:` is the question surface. A handler's answer is
    # computed, so the wording that must retrieve the note does not exist
    # anywhere in the body — the author declares it here and it becomes its own
    # indexable chunk. No chunk is added when the key is absent (byte-identical
    # chunking for the existing corpus).
    if path.suffix == ".md":
        asks = _fm_parse(t).get("asks") or []
        if isinstance(asks, str):
            asks = [asks]
        asks = [str(x).strip() for x in asks if str(x).strip()]
        if asks:
            qtext = "Questions this note answers: " + "; ".join(asks)
            final.append(("(asks)", (ctx + "\n" + qtext)[:1000]))
    return final  # BGE ctx=512 tok


def real_path(rel):
    for src, name in EXTERNAL.items():
        if name == rel:
            return src
    return VAULT / rel


def rel_of(p):
    for src, name in EXTERNAL.items():
        if src == p:
            return name
    try:
        return str(p.relative_to(VAULT))
    except ValueError:
        return "external/" + p.name


INDEXABLE_EXTS = (".md", ".pdf")


def walk():
    for p in EXTERNAL:
        if p.exists():
            yield p
    for p in sorted(VAULT.rglob("*")):
        if p.suffix not in INDEXABLE_EXTS or not p.is_file():
            continue  # a directory named "x.md" would crash chunks_of
        rel = str(p.relative_to(VAULT))
        if rel in SKIP_FILES or any(part in rel for part in SKIP_PARTS):
            continue
        yield p


LEARNED_FILE = CFG_PATH.parent / "learned.json"
_NO_REANCHOR = False  # pick-encoder's throwaway reindexes must not touch real pins
_PIN_VEC_CACHE = {}   # qtext-tuple -> pin vectors (learn() rewrites rows -> new key)
_LOAD_CACHE = {"gen": None, "data": None}  # (events-rowid, chunk-count) -> load_all tuple


def _load_learned():
    if LEARNED_FILE.exists():
        try:
            return json.loads(LEARNED_FILE.read_text())
        except json.JSONDecodeError:
            sys.exit(f"{LEARNED_FILE}: invalid JSON — fix or delete it")
    return []


def learn_lookup(con, text, paths, q, dense=None):
    """Past corrections boost identical/similar queries (and their folder).
    Stored OUTSIDE the index DB (learned.json) so index rebuilds never wipe
    learned ground truth (append-only; Reglos-style persistence)."""
    rows = _load_learned()
    if not rows or q is None:  # no embedder: pins can't fire, degrade silently
        return np.zeros(len(paths))
    key = tuple(r["qtext"] for r in rows)
    cached = _PIN_VEC_CACHE.get(key)
    if cached is None:
        try:
            cached = embed([r["qtext"] for r in rows])
        except (urllib.error.URLError, TimeoutError):
            return np.zeros(len(paths))
        _PIN_VEC_CACHE.clear()  # keep only the newest pin set: rows are few, cache is cheap
        _PIN_VEC_CACHE[key] = cached
    qs = cached
    sims = qs @ q
    # Model-agnostic match rule: a taught correction deserves the pin only if
    # it BEATS the corpus's own best hit for this query. Embedders differ in
    # similarity baseline (bge unrelated ~0.5, granite ~0.7+), so any fixed
    # absolute threshold misfires on some models; but max(chunk-sim) for THIS
    # query comes from the SAME encoder, so "entry > corpus best" is
    # scale-free. Rationale: the user's phrasing, matched against its own
    # correction, should outrank everything in the vault — a near-tie means
    # the query is actually about something else. Floor 0.60 guards
    # degenerate corpora.
    corpus_best = float(dense.max()) if dense is not None and dense.size else 0.0
    boost = np.zeros(len(paths))
    for row, sim in zip(rows, sims):
        if sim > 0.60 and sim >= corpus_best + 0.01:
            folder = row["path"].rsplit("/", 1)[0] if "/" in row["path"] else row["path"]
            strength = 0.10 * sim * min(row["hits"], 3)
            for i, p in enumerate(paths):
                if p == row["path"] or p == folder:
                    boost[i] += strength  # exact target (file or folder pin)
                elif p.startswith(folder + "/"):
                    boost[i] += strength / 2  # folder fallback: strictly weaker,
                    # else a pin in a busy folder can't outrank its own siblings
    return boost


def connect():
    import sqlite3
    Path(DB).parent.mkdir(parents=True, exist_ok=True)  # config may point anywhere
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS chunks(
        path TEXT, heading TEXT, hash TEXT, vec BLOB, text TEXT)""")
    con.execute("CREATE TABLE IF NOT EXISTS files(path TEXT, mtime REAL, hash TEXT)")
    try:
        con.execute("ALTER TABLE files ADD COLUMN superseded_by TEXT")
    except sqlite3.OperationalError:
        pass  # column exists (pre-2026-11-15 DBs)
    con.execute("CREATE TABLE IF NOT EXISTS events(ts REAL, op TEXT, path TEXT, text TEXT)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_c ON chunks(path)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_e ON events(ts)")
    con.execute("CREATE TABLE IF NOT EXISTS clusters(path TEXT, cid INTEGER)")
    con.execute("CREATE TABLE IF NOT EXISTS cluster_meta(cid INTEGER, label TEXT, centroid BLOB)")
    con.execute("""CREATE TABLE IF NOT EXISTS resolve_cache(
        key TEXT PRIMARY KEY, path TEXT, stdout TEXT, stderr TEXT, exit INTEGER, ts REAL)""")
    return con


def log_event(con, op, path="", text=""):
    con.execute("INSERT INTO events VALUES(?,?,?,?)", (time.time(), op, path, text))
    con.commit()


def parse_when(text):
    """Relative-time expressions in a query -> (start_ts, end_ts). None if absent."""
    now = time.time()
    day = 86400.0
    midnight = now - (now % day) - time.timezone
    m = (re.search(r"\b(?:in the )?last (\d+)\s*(day|week|month)s?\b", text)
         or re.search(r"\b(?:from )?(\d+)\s*(day|week|month)s? ago\b", text))
    if m:
        n, unit = int(m.group(1)), m.group(2)
        span = n * (day if unit == "day" else 7 * day if unit == "week" else 30 * day)
        return now - span, now
    if re.search(r"\byesterday\b", text):
        return midnight - day, midnight
    if re.search(r"\b(today|this morning|last night|earlier today)\b", text):
        return midnight, now
    if re.search(r"\bthis week\b", text):
        return now - 7 * day, now
    if re.search(r"\blast week\b", text):
        return now - 14 * day, now - 7 * day
    if re.search(r"\bthis month\b", text):
        return now - 30 * day, now
    return None


def temporal_boost(con, text, paths):
    """Two additive boosts when the query has a time expression:
    recency (file mtime inside the window, weighted by freshness) and
    asked-before (paths that answered recent logged queries in the window)."""
    w = float(_cfg.get("temporal", {}).get("weight", 0.008))
    w_ask = float(_cfg.get("temporal", {}).get("asked_weight", 0.004))
    win = parse_when(text)
    if win is None:
        return np.zeros(len(paths), dtype=np.float32)
    start, end = win
    now = time.time()
    mt = {r[0]: r[1] for r in con.execute("SELECT path, mtime FROM files")}
    span = max(1.0, end - start)
    boost = np.zeros(len(paths), dtype=np.float32)
    for i, p in enumerate(paths):
        m = mt.get(p)
        if m and start <= m <= end:
            boost[i] += w * max(0.15, 1.0 - (now - m) / span)
    asked = {}
    for path, in con.execute(
            "SELECT path FROM events WHERE op='query' AND path!='' AND ts BETWEEN ? AND ?",
            (start, end)):
        asked[path] = asked.get(path, 0) + 1
    for i, p in enumerate(paths):
        if p in asked:
            boost[i] += w_ask * min(asked[p], 3)
        folder = p.rsplit("/", 1)[0] if "/" in p else p
        if any(q.startswith(folder + "/") for q in asked):
            boost[i] += w_ask / 2
    return boost


def reanchor(con, moved=False):
    """Stale-pin repair (reidmarlow's edge case): a pin whose target path left
    the index (rename/move) is re-anchored onto the same note instead of
    surfacing a dead path. Identity check order: unique content-hash match
    (free, exact — catches rename-only moves) -> semantic match of the stored
    title anchor against current title chunks (survives edits too), gated by
    the scale-free margin: best title hit must clear 0.60 AND beat the
    runner-up by 0.05. Semantics only run when THIS reindex saw a plausible
    move (files added AND removed together) — a deletion-only pass must never
    re-anchor, or a near-duplicate decoy file silently inherits the pin. No
    confident match = pin stays stale and audit keeps flagging it — a wrong
    auto-reanchor lies, a stale pin fails loudly."""
    if not moved or _NO_REANCHOR:
        return
    rows = _load_learned()
    live = {r[0]: r[1] for r in con.execute("SELECT path, hash FROM files")}
    titles = list(con.execute("SELECT path, text FROM chunks WHERE heading='(title)'"))
    changed = 0
    for row in rows:
        old = row.get("path", "")
        if row.get("fdigest"):
            # folder pin: healthy while the dir exists; on a real move,
            # re-resolve by unique basename + matching file-name-tree digest.
            # Never routed through the file-title semantic branch — a folder
            # name embedded against title chunks matches nothing trustworthy.
            if (VAULT / old).is_dir():
                continue  # healthy folder pin
            new_path = None
            same_name = [d for d in VAULT.rglob(Path(old).name)
                         if d.is_dir()]
            matches = [d for d in same_name
                       if hashlib.sha256("\n".join(sorted(
                           str(f.relative_to(d)) for f in d.rglob("*")
                           if f.is_file())).encode()).hexdigest()[:16]
                       == row["fdigest"]]
            if len(matches) == 1:
                new_path = rel_of(matches[0])
            if new_path and new_path != old:
                row.setdefault("history", []).append(old)
                row["path"] = new_path
                changed += 1
                log_edit("reanchor-folder", f"{old} -> {new_path}")
            continue  # no confident dir match = stale for audit, never guessed
        if old in live or not (row.get("hash") or row.get("anchor")):
            continue  # healthy pin, or legacy row without anchors
        new_path = None
        if row.get("hash"):
            hits = [lp for lp, lh in live.items() if lh == row["hash"]]
            if len(hits) == 1:
                new_path = hits[0]
        if new_path is None and row.get("anchor") and titles:
            try:
                av = embed([row["anchor"]])[0]
                tv = embed([t for _, t in titles])
            except (urllib.error.URLError, TimeoutError):
                continue  # no embedder: hash path already tried, leave stale for audit
            sims = tv @ av
            order = np.argsort(-sims)
            best = float(sims[order[0]])
            second = float(sims[order[1]]) if len(order) > 1 else 0.0
            if best > 0.60 and (len(order) == 1 or best - second >= 0.05):
                new_path = titles[int(order[0])][0]
        if new_path and new_path != old:
            row.setdefault("history", []).append(old)
            row["path"] = new_path
            changed += 1
            log_edit("reanchor", f"{old} -> {new_path}")
    if changed:
        LEARNED_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"reanchored {changed} stale pin(s) (see {LOG_DIR.name}/notes-editor.log)")


def reindex(con):
    # Probe the embedder BEFORE touching the index: a down endpoint must not
    # turn reindex into a mass delete of good chunks (every changed/removed
    # file is deleted first, and could not be re-embedded after).
    try:
        embed(["__probe__"])
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"embeddings endpoint unreachable ({str(e)[:80]}) — index left untouched")
        return False
    db_files = {r[0]: (r[1], r[2]) for r in con.execute("SELECT path, mtime, hash FROM files")}
    cur = con.cursor()
    n_new = n_del = 0
    seen = set()
    for p in walk():
        rel = rel_of(p)
        seen.add(rel)
        mt, h0 = db_files.get(rel, (0, None))
        raw = p.read_bytes()
        h = hashlib.sha256(raw).hexdigest()[:16]
        if h0 == h:
            continue
        _index_file(cur, p, rel, raw=raw)
        n_new += 1
    for rel in set(db_files) - seen:
        cur.execute("DELETE FROM chunks WHERE path=?", (rel,))
        cur.execute("DELETE FROM files WHERE path=?", (rel,))
        n_del += 1
    con.commit()
    if n_new or n_del or not con.execute("SELECT 1 FROM cluster_meta LIMIT 1").fetchone():
        cluster(con)
    reanchor(con, moved=(n_new > 0 and n_del > 0))
    if n_del:
        for rel in set(db_files) - seen:
            log_event(con, "move-out", rel)
    if n_new:
        log_event(con, "reindex", f"{n_new} updated, {n_del} removed")
    print(f"indexed: {n_new} updated, {n_del} removed, {sum(1 for _ in walk())} files")
    return True


def kmeans(mat, k, iters=12, seed=0):
    """Deterministic k-means (numpy only). Empty clusters re-seeded on farthest point."""
    rng = np.random.RandomState(seed)
    n = len(mat)
    k = max(2, min(k, n))
    cent = mat[rng.choice(n, k, replace=False)].copy()
    assign = np.zeros(n, dtype=int)
    for _ in range(iters):
        sims = mat @ cent.T
        assign = sims.argmax(axis=1)
        for c in range(k):
            mem = mat[assign == c]
            if len(mem):
                cent[c] = mem.mean(axis=0)
            else:
                cent[c] = mat[sims.min(axis=1).argmin()]
    return assign, cent


def cluster(con):
    """Semantic cluster pass over title-chunk embeddings (file-level). Pure
    numpy k-means; labels = most distinctive tokens inside vs corpus. The
    clusters table is the virtual semantic layer — physical folders untouched."""
    if not _cfg.get("clusters", {}).get("enable", False):
        return
    rows = list(con.execute("SELECT path, vec FROM chunks WHERE heading='(title)'"))
    if len(rows) < 8:
        return
    mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-8)
    paths = [r[0] for r in rows]
    k = int(_cfg.get("clusters", {}).get("k", 0)) or max(4, round(math.sqrt(len(rows))))
    assign, cent = kmeans(mat, k)
    cent = cent / np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-8)
    corpus = [t.lower() for t, in con.execute("SELECT text FROM chunks WHERE heading='(title)'")]
    labels = {}
    for c in range(len(cent)):
        members = [i for i in range(len(rows)) if assign[i] == c]
        if not members:
            continue
        toks = {}
        for i in members:
            for w in set(re.findall(r"\w{4,}", paths[i].lower() + " " + corpus[i])):
                if w in STOP:
                    continue
                toks[w] = toks.get(w, 0) + 1
        df = {w: sum(1 for t in corpus if w in t) for w in toks}
        top = sorted(toks, key=lambda w: (-toks[w] / max(1, df[w]), -toks[w]))[:3]
        labels[c] = "/".join(top)
    cur = con.cursor()
    cur.execute("DELETE FROM clusters")
    cur.execute("DELETE FROM cluster_meta")
    for i, p in enumerate(paths):
        cur.execute("INSERT INTO clusters VALUES(?,?)", (p, int(assign[i])))
    for c, lab in labels.items():
        cur.execute("INSERT INTO cluster_meta VALUES(?,?,?)",
                    (c, lab, cent[c].astype(np.float32).tobytes()))
    con.commit()
    log_event(con, "cluster", f"k={len(labels)}")


STOP = set("the a an of about my i me that this thing stuff should where do is are for on in to with and or".split())
if "urllib.request" not in sys.modules:
    import urllib.request
    import urllib.error


def tokens(text):
    """Lexical tokens incl. CamelCase segments: 'AntiSkillTree' also yields
    anti/skill/tree so prose queries ('anti skill tree') can lexically match
    identifier-style titles (probe 2026-11-15: title ranked 3rd, parts
    invisible to \\w+ tokenization)."""
    out = re.findall(r"\w{4,}", text.lower())
    for w in re.findall(r"[A-Z]?[a-z]{3,}|[A-Z]{3,}(?![a-z])", text):
        lw = w.lower()
        if lw not in out and len(lw) >= 4 and not any(lw in o or o in lw for o in out):
            out.append(lw)
    return out


def lexical_boost(text, texts):
    lowered = [t.lower() for t in texts]
    n = len(texts)
    raw = tokens(text)
    if n >= 50:
        # learned stopwording: words present in most of the corpus are
        # non-discriminative in ANY language (IDF floor, replaces the
        # hardcoded English STOP once the corpus is big enough)
        toks = [w for w in raw if w not in STOP]
        for w in set(raw):
            if sum(1 for t in lowered if w in t) > 0.5 * n:
                toks = [t for t in toks if t != w]
    else:
        toks = [w for w in raw if w not in STOP]
    if not toks:
        return np.zeros(len(texts))
    # IDF weighting: common words count little, distinctive ones count
    boost = np.zeros(n, dtype=np.float32)
    for w in set(toks):
        df = sum(1 for t in lowered if w in t) or 1
        idf = 0.25 * min(3.0, math.log(n / df) + 0.5)
        tf = np.minimum(np.array([t.count(w) for t in lowered], dtype=np.float32), 2.0)
        boost += idf * tf
    return 0.10 * boost


def cluster_boost(con, paths, q):
    """Query-vs-centroid sim boosts a cluster's members (semantic folder layer).
    Gated by margin above the mean centroid sim so mid-similarity clusters
    (bge unrelated ~0.5) stay untouched."""
    w = float(_cfg.get("clusters", {}).get("weight", 0.001))
    if not _cfg.get("clusters", {}).get("enable", False) or q is None:
        return np.zeros(len(paths), dtype=np.float32)  # q=None: embedder down (lexical-only path)
    meta = list(con.execute("SELECT cid, centroid FROM cluster_meta"))
    if not meta or len(meta) < 2:
        return np.zeros(len(paths), dtype=np.float32)
    cents = np.vstack([np.frombuffer(c, dtype=np.float32) for _, c in meta])
    cids = [cid for cid, _ in meta]
    sims = cents @ q
    if sims.max() - sims.mean() < 0.08:
        return np.zeros(len(paths), dtype=np.float32)
    best_c = cids[int(sims.argmax())]
    members = {p for p, cid in con.execute("SELECT path, cid FROM clusters") if cid == best_c}
    boost = np.zeros(len(paths), dtype=np.float32)
    for i, p in enumerate(paths):
        if p in members:
            boost[i] = w * float(sims.max())
        else:
            folder = p.rsplit("/", 1)[0] if "/" in p else p
            if any(m == folder or m.startswith(folder + "/") for m in members):
                boost[i] = w * float(sims.max()) / 2
    return boost


def load_all(con):
    """Chunk matrix, cached per (events-rowid, chunk-count). Mutations all go
    through reindex()/index_one() which log an event, so the rowid bump is the
    cross-process invalidation signal (a CLI reindex in another session
    invalidates a long-lived API server's cache). Content edits always touch
    mtime -> reindex re-logs. Single-slot: one corpus is live per process."""
    key = (con.execute("SELECT MAX(rowid) FROM events").fetchone()[0],
           con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    if _LOAD_CACHE["gen"] == key and _LOAD_CACHE["data"] is not None:
        return _LOAD_CACHE["data"]
    rows = list(con.execute("SELECT path, heading, vec, text FROM chunks"))
    paths = [r[0] for r in rows]
    heads = [r[1] for r in rows]
    if rows:
        mat = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
    else:
        mat = np.zeros((0, 384), dtype=np.float32)
    texts = [r[3] for r in rows]
    _LOAD_CACHE["gen"], _LOAD_CACHE["data"] = key, (paths, heads, mat, texts)
    return paths, heads, mat, texts


def rank(con, text, k=5):
    """RRF fusion (Cormack 2009; k=60 is the ES/Qdrant default) of the dense
    ranking and the lexical ranking, plus additive learned-correction boost.
    Rank-based fusion avoids the cosine-vs-BM25 scale-calibration problem."""
    paths, heads, mat, texts = load_all(con)
    if not paths:
        return np.array([], dtype=int), paths, heads, texts, np.array([])
    text = normalize_query(text)
    text = _rewrite_query(text)
    try:
        q = embed([text])[0]
    except (urllib.error.URLError, TimeoutError, IndexError, KeyError) as e:
        # R2 extended to the primary embedder: retrieval must never hard-depend
        # on a server being up. Without embeddings, rank lexically (weaker:
        # no paraphrase, but identifiers still hit) instead of crashing.
        log_edit("embed-fallback", str(e)[:80])
        q = None
    n = len(paths)
    lex = lexical_boost(text, texts)
    # field boost: title/top chunks dominate in both streams (WANDS: biggest gain)
    title_top = float(_cfg.get("ranking", {}).get("title_top", 1.15))
    title_mask = np.array([title_top if h in ("(title)", "(top)") else 1.0 for h in heads])
    lex_rank = np.empty(n, dtype=int)
    lex_rank[np.argsort(-(lex * title_mask))] = np.arange(n)
    K = float(_cfg.get("ranking", {}).get("rrf_k", 60.0))
    if q is not None:
        dense = mat @ q
        dense_rank = np.empty(n, dtype=int)
        dense_rank[np.argsort(-(dense * title_mask))] = np.arange(n)
        wv = float(_cfg.get("fusion", {}).get("dense_weight", 0.7))
        if _cfg.get("fusion", {}).get("adaptive_idf", False):
            # vstash Feb 2026: rare-term queries lean lexical, common-vocab lean dense
            dfs = []
            lowered_q = [t.lower() for t in texts]
            for w in set(tokens(text)) - STOP:
                dfs.append(sum(1 for t in lowered_q if w in t))
            if dfs:
                mean_df = sum(dfs) / len(dfs)
                wv = 1.0 / (1.0 + math.exp(-(mean_df - 3.0)))
                wv = min(max(wv, 0.2), 0.9)
        scores = (wv / (K + dense_rank + 1) + (1.0 - wv) / (K + lex_rank + 1)).astype(np.float32)
    else:
        dense = None
        scores = (1.0 / (K + lex_rank + 1)).astype(np.float32)
    # rare-token exact hit: identifiers win (financial-docs 2026: BM25 beats dense here)
    lowered = [t.lower() for t in texts]
    for w in set(tokens(text)) - STOP:
        df = sum(1 for t in lowered if w in t)
        if 0 < df <= 3:
            exact_hit = float(_cfg.get("ranking", {}).get("exact_hit", 0.03))
            scores += np.array([exact_hit if w in t else 0.0 for t in lowered], dtype=np.float32)
    # filename-segment completion: prose query ("anti skill tree") vs a
    # CamelCase filename stem ("AntiSkillTree" -> anti, skill, tree). When the
    # query covers ALL segments of a stem, that file IS the thing being named
    # — probe 2026-11-15: it ranked 3rd behind sibling files sharing its
    # substrings (identifier-bonus's substring match can't tell them apart).
    qt = set(tokens(text))
    if len(qt) >= 2:
        for i, p in enumerate(paths):
            stem = p.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            parts = [w.lower() for w in re.findall(r"[A-Z][a-z]{3,}|[A-Z]{3,}(?![a-z])", stem)]
            if len(parts) >= 2 and all(w in qt for w in parts):
                for j, h in enumerate(heads):
                    if paths[j] == p and h in ("(title)", "(top)"):
                        scores[j] += 0.04
    lboost = learn_lookup(con, text, paths, q, dense=dense)
    scores += lboost  # additive post-fusion
    scores += temporal_boost(con, text, paths)
    scores += cluster_boost(con, paths, q)
    # INDEX.md files are pointer hubs; the note they point to is the content.
    # Small demotion (NOT removal) so hub files stop outranking their targets.
    # Hub (INDEX.md) demotion as a TIE-BREAKER, not a rule: hubs mention
    # everything, so demote one only when a content chunk is competitive
    # (within the same 0.92 factor). A hub that stays clearly dominant after
    # no demotion is the semantic signal that the query asked FOR the hub —
    # no query-string matching involved (regex v1 regressed the eval).
    # superseded notes (frontmatter superseded_by:) are tombstones: kept
    # retrievable (auditability) but heavily demoted — the replacement note
    # must win. One multiply, deterministic, reversible by removing the line.
    sup = {p for p, s in con.execute(
        "SELECT path, superseded_by FROM files WHERE superseded_by IS NOT NULL")}
    if sup:
        for i, p in enumerate(paths):
            if p in sup:
                scores[i] *= float(_cfg.get("ranking", {}).get("superseded_factor", 0.40))
    hub = [i for i, p in enumerate(paths)
           if p.endswith("/INDEX.md") or p == "INDEX.md"]
    hub_set = set(hub)
    best_content = max((scores[i] for i in range(len(paths)) if i not in hub_set),
                       default=0.0)
    dominant_hubs = set()
    for i in hub:
        if best_content < 0.92 * scores[i]:
            dominant_hubs.add(i)
        else:
            scores[i] *= 0.92
    order = list(np.argsort(-scores))
    # teacher beats model: user-taught paths survive the cross-encoder's reordering
    # (pinned must be score-ordered or the "best" correction is a random chunk)
    pinned = sorted((i for i in range(len(paths)) if lboost[i] > 0), key=lambda i: -scores[i])
    order = rerank(con, text, order, texts, pinned=pinned, paths_rel=paths, allow_hub=dominant_hubs)
    # path diversity in top-k: a same-path duplicate can never add a path-level
    # hit, but it can OCCUPY slots and push a distinct candidate out (measured:
    # "distro comparison v2" -> 3x v2-sys chunks in top-3, cli-desktop doc at #4).
    # Max 2 chunks per path inside top-k; swapped-out chunks stay in order.
    max_per_path = int(_cfg.get("ranking", {}).get("max_per_path", 2))
    if max_per_path < k:
        kept, shown, deferred = [], Counter(), []
        for i in order:
            p = paths[i]
            if shown[p] < max_per_path:
                kept.append(i)
                shown[p] += 1
            else:
                deferred.append(i)
        kept.extend(deferred)
        order = kept
    top = order[:k]
    return top, paths, heads, texts, scores


def rerank(con, text, order, texts, pinned=(), paths_rel=(), allow_hub=()):
    """Cross-encoder rerank of the fused top (T2-RAGBench: Recall@5
    0.695 -> 0.816). Optional [rerank] url/model/top in config; the reranker
    only REORDERS (fusion scores stay the reported scores), and learned
    paths are pinned ahead of it — user corrections outrank any model. Any
    failure falls back to the fused order — retrieval must never hard-depend
    on a second server being up."""
    url = _cfg.get("rerank", {}).get("url", "")
    if not url or len(order) < 2:
        return order
    topn = int(_cfg.get("rerank", {}).get("top", 20))
    max_chars = int(_cfg.get("rerank", {}).get("max_chars", 600))
    pinned = [i for i in pinned if i in order[:topn]]
    order = [i for i in order if i not in pinned]
    # hub files (INDEX) mention everything, so the cross-encoder ranks them
    # highly on name-recognition alone — excluded from candidates (R5: the
    # content file they point to must be the answer)
    cand = [i for i in order[:topn * 2]
            if i in allow_hub or not paths_rel[i].endswith("INDEX.md")
            or paths_rel[i].count("/") == 0][:topn] if paths_rel else order[:topn]
    try:
        req = urllib.request.Request(
            url.rstrip("/") + "/rerank",
            json.dumps({"query": text, "documents": [texts[i][:max_chars] for i in cand]}).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            res = json.load(r)["results"]
    except Exception as e:  # degraded mode: fused order, but pins survive (R2)
        log_edit("rerank-fallback", str(e)[:80])
        return pinned + [i for i in order if i not in pinned]
    ranked = [cand[r["index"]] for r in res if r["index"] < len(cand)]
    tail = [i for i in order if i not in cand]
    return pinned + ranked + tail  # pinned = learned corrections, always first


def query(con, text, k=5, log=False):
    top, paths, heads, texts, scores = rank(con, text, k)
    for i in top:
        snip = re.sub(r"\s+", " ", str(texts[i])[:180])
        print(f"{paths[i]}\t{heads[i]}\t{scores[i]:.3f}\t{snip}")
    if log and len(top):
        log_event(con, "query", paths[int(top[0])], text)
    return top, paths


def recent(con, n=20, op=""):
    """Last n logged events (all ops, or one op). The query history powers
    temporal 'asked-before' ranking."""
    if op:
        rows = con.execute(
            "SELECT ts, op, path, text FROM events WHERE op=? ORDER BY ts DESC LIMIT ?",
            (op, n)).fetchall()
    else:
        rows = con.execute(
            "SELECT ts, op, path, text FROM events ORDER BY ts DESC LIMIT ?",
            (n,)).fetchall()
    for ts, o, p, t in rows:
        print(f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(ts))}\t{o}\t{p}\t{t}")


def conflicts(con, top=25, min_sim=0.80, verify=False):
    """Offline conflict-scan (report-only): same-topic chunk pairs across
    DIFFERENT files. Cosine pairing is necessary but insufficient — prior art
    (MemStrata 2025) shows similarity alone cannot separate contradictions
    from duplicates (AUROC ~0.59), and ContraDoc (NAACL 2024) shows
    contradicting passages often share zero content words. So this SHIPS
    CANDIDATES for human review; it never auto-judges. Resolution convention:
    edit the losing note or tombstone it with superseded_by frontmatter
    (one-truth-per-fact rule); superseded notes are demoted at rank time.
    --verify adds an offline d1 opinion per pair (--verify N caps it).
    Opinions are UNSCORED until the judge is benchmarked against hand labels
    (docs/surveys/eval-feedback-contradiction-survey.md)."""
    paths, heads, mat, texts = load_all(con)
    n = len(paths)
    if n < 2:
        print("nothing indexed")
        return
    # row-blocked upper triangle: bounds the n x n intermediate in memory
    # (full mat @ mat.T is O(n^2 x d) RAM at 10k chunks); exact results
    # identical, threshold short-circuits nothing below min_sim
    BLOCK = 512
    best = {}
    for lo in range(0, n, BLOCK):
        hi = min(lo + BLOCK, n)
        block = mat[lo:hi] @ mat.T                      # (B, n)
        bi, bj = np.nonzero(block >= min_sim)
        if not len(bi):
            continue
        s = block[bi, bj]
        iu, ju = bi + lo, bj
        up = ju > iu                                    # upper triangle only
        iu, ju, s = iu[up], ju[up], s[up]
        band = (s < 0.97)
        iu, ju, s = iu[band], ju[band], s[band]
        for a, b, v in zip(iu, ju, s):
            pa, pb = paths[a], paths[b]
            if pa == pb:
                continue
            key = tuple(sorted((pa, pb)))
            if key not in best or v > best[key][0]:
                best[key] = (v, a if pa < pb else b, b if pa < pb else a)
    ranked = sorted(best.values(), reverse=True)[:top]
    if not ranked:
        print(f"no cross-file pairs above {min_sim} similarity — nothing to review")
        return
    print(f"{len(ranked)} candidate pair(s) (cross-file, sim {min_sim}-0.97) — REVIEW, not verdicts:")
    for v, a, b in ranked:
        print(f"\n[{v:.3f}] {paths[a]}  #{heads[a]}")
        print(f"        {paths[b]}  #{heads[b]}")
        print(f"  A: {re.sub(chr(92) + 's+', ' ', str(texts[a])[:140])}")
        print(f"  B: {re.sub(chr(92) + 's+', ' ', str(texts[b])[:140])}")
        if verify:
            verdict = _llm(
                "Two note excerpts from the same knowledge base. Do they "
                "CONTRADICT each other, DUPLICATE each other, or are they "
                "complementary/neutral? Answer with exactly one word: "
                "CONTRADICT, DUPLICATE, or NEUTRAL.\n\nA: "
                + str(texts[a])[:600] + "\n\nB: " + str(texts[b])[:600],
                max_tokens=128).strip().splitlines()[0][:20]
            print(f"  d1 opinion (UNSCORED, benchmark pending): {verdict or 'no-response'}")


def list_clusters(con):
    for cid, label, n in con.execute(
            """SELECT m.cid, m.label, COUNT(c.path) FROM cluster_meta m
               LEFT JOIN clusters c ON c.cid = m.cid
               GROUP BY m.cid ORDER BY COUNT(c.path) DESC"""):
        members = [p for p, c in con.execute(
            "SELECT path, cid FROM clusters WHERE cid=?", (cid,))]
        print(f"[{cid}] {label}  ({n})")
        for p in members[:8]:
            print(f"    {p}")


def find_file(con, words):
    top, paths, _, _, _ = rank(con, " ".join(words), k=1)
    if len(top):
        print(str(real_path(paths[int(top[0])])))


def log_edit(op, detail):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "notes-editor.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {op} {detail}\n")


def _index_file(cur, p, rel, raw=None):
    """One file's index write: clear old rows, embed chunks, insert chunks
    + files row. Shared by reindex() and index_one() — one INSERT pattern,
    not two that can drift (the files-row-per-chunk bug lived here)."""
    cur.execute("DELETE FROM chunks WHERE path=?", (rel,))
    cur.execute("DELETE FROM files WHERE path=?", (rel,))
    cs = chunks_of(p, rel)
    h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    if cs:
        vecs, kept = embed_resilient([c[1] for c in cs])
        for pos, i in enumerate(kept):
            head, txt = cs[i]
            cur.execute("INSERT INTO chunks VALUES(?,?,?,?,?)",
                        (rel, head, h, vecs[pos].astype(np.float32).tobytes(), txt))
    m = re.search(r"^superseded_by:\s*(\S+)",
                  (raw or p.read_bytes()).decode("utf-8", "replace"), re.M)
    cur.execute("INSERT INTO files VALUES(?,?,?,?)",
                (rel, p.stat().st_mtime, h, m.group(1) if m else None))


def index_one(con, p):
    rel = rel_of(p)
    cur = con.cursor()
    _index_file(cur, p, rel)
    con.commit()
    log_event(con, "index", rel)  # bumps events rowid: invalidates load_all caches


def update_index(fpath):
    """Ensure INDEX.md has a line for fpath (only when index_convention=list)."""
    if INDEX_CONV != "list" or rel_of(fpath).startswith("external/"):
        return
    idx = VAULT / "INDEX.md"
    if not idx.exists():
        idx.write_text("# INDEX\n")
    rel = str(fpath.relative_to(VAULT))
    t = idx.read_text(errors="replace")
    if rel in t:
        return
    title = ""
    txt = fpath.read_text(errors="replace")
    if txt.startswith("---"):
        m = re.search(r'title:\s*"?([^"\n]+?)"?\s*$', txt.split("---")[1], re.M)
        title = m.group(1) if m else fpath.stem
    line = f"- [[{rel}]] — {title or fpath.stem} (auto-added {DATE})"
    idx.write_text(t.rstrip() + "\n" + line + "\n")


def append(file_ref, heading, text, dry=False):
    p = real_path(file_ref)
    if not p.exists():
        sys.exit(f"{file_ref}: not found")
    t = p.read_text(errors="replace")
    line = f"- {DATE} {text.strip()}\n"
    if heading == "(top)":
        new = t.rstrip() + "\n" + line
    else:
        m = (re.search(rf"^## {re.escape(heading)}\n", t, re.M)
             or re.search(rf"^# {re.escape(heading)}\n", t, re.M))
        if not m:
            sys.exit(f"{file_ref}: heading '{heading}' not found")
        new = t[:m.end()] + line + t[m.end():]
    if dry:
        print(f"[dry-run] would append under '## {heading}' in {p}:\n  {line.strip()}")
        return
    p.write_text(new)
    update_index(p)
    log_edit("append", f"{file_ref}#{heading} {text[:60]}")
    log_event(connect(), "append", str(rel_of(p)), text[:80])
    index_one(connect(), p)
    print(f"appended -> {file_ref} #{heading}")


def set_frontmatter(file_ref, kv, dry=False):
    p = real_path(file_ref)
    key, val = kv.split("=", 1)
    t = p.read_text(errors="replace")
    if not t.startswith("---"):
        new = f"---\n{key}: {val}\n---\n\n" + t
    else:
        head, rest = t.split("---", 2)[1], "---".join(t.split("---")[2:])
        if re.search(rf"^{key}:", head, re.M):
            head = re.sub(rf"^{key}:.*$", f"{key}: {val}", head, flags=re.M)
        else:
            head = head.rstrip() + f"\n{key}: {val}\n"
        new = "---" + head + "---" + rest
    if dry:
        print(f"[dry-run] would set {key}={val} in {p}")
        return
    p.write_text(new)
    update_index(p)
    log_edit("frontmatter", f"{file_ref} {key}={val}")
    log_event(connect(), "frontmatter", str(rel_of(p)), f"{key}={val}")
    index_one(connect(), p)
    print(f"{file_ref}: {key}={val}")


class ResolveError(RuntimeError):
    """A scripted note refused to run (missing script, no eval grant, unsafe path)."""


def _fm_parse(text):
    """Minimal frontmatter reader — stdlib only, no yaml dependency.

    Scalars stay strings; `key: [a, b]` and `key:` + `- item` blocks become
    list[str]. Anything unparseable is ignored rather than fatal: a broken
    `asks:` must never cost you the index."""
    if not text.startswith("---"):
        stripped = text.lstrip("\ufeff")     # BOM-prefixed notes resolve too
        if not stripped.startswith("---"):
            return {}
        text = stripped
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}
    fm, cur = {}, None
    for ln in parts[1].splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("- ") and cur:
            if not isinstance(fm.get(cur), list):
                fm[cur] = []
            fm[cur].append(s[2:].strip().strip("\"'"))
            continue
        if ":" not in s:
            continue
        k, v = s.split(":", 1)
        cur = k.strip()
        v = v.strip()
        if not v:
            fm[cur] = []
        elif v.startswith("[") and v.endswith("]"):
            fm[cur] = [x.strip().strip("\"'") for x in v[1:-1].split(",") if x.strip()]
        else:
            fm[cur] = v.strip("\"'")
    return fm


def frontmatter_of(p):
    try:
        return _fm_parse(p.read_text(errors="replace"))
    except OSError:
        return {}


def _inside(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or str(path).startswith(str(root) + os.sep)


def _exec_roots():
    return EXEC_ALLOW_DIRS or [VAULT.resolve()]


def _cache_ttl(val):
    """`cache:` frontmatter -> ttl seconds (0.0 = hash-keyed, no expiry)."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("", "no", "false", "off", "0", "none"):
        return None
    if s in ("yes", "true", "on", "always", "forever"):
        return 0.0
    try:
        return max(float(s), 0.0)
    except ValueError:
        return 0.0


def _cache_key(script_bytes, args, extras):
    """knitr's lesson: the key must cover what the script actually reads.
    Script content + argv + the declared `cache_extra:` inputs (mtime+size)."""
    h = hashlib.sha256(script_bytes)
    for a in args:
        h.update(b"\0" + str(a).encode())
    for f in extras:
        try:
            st = Path(f).stat()
            h.update(f"\0{f}:{st.st_mtime_ns}:{st.st_size}".encode())
        except OSError:
            h.update(f"\0{f}:missing".encode())
    return h.hexdigest()


def _clip(s):
    if len(s) <= MAX_CAPTURE:
        return s
    return s[:MAX_CAPTURE] + f"\n[truncated at {MAX_CAPTURE // 1024} KiB by haystack]"


def _materialize(con, p, out, key):
    """Write the answer back into the note between markers (org's #+RESULTS:).
    The answer then becomes ordinary indexed text: retrievable with no
    execution on the query path."""
    body = out["stdout"].rstrip("\n")
    if out["stderr"].strip():
        body += ("\n" if body else "") + "stderr: " + out["stderr"].strip()
    block = (f"<!-- hs:result hash={key[:12]} at={time.strftime('%Y-%m-%d %H:%M')} "
             f"exit={out['exit']} -->\n{body}\n<!-- /hs:result -->")
    try:
        txt = p.read_text(errors="replace")
        pat = re.compile(r"(?s)<!-- hs:result\b.*?<!-- /hs:result -->")
        new = pat.sub(lambda _m: block, txt, count=1) if pat.search(txt) \
            else txt.rstrip("\n") + "\n\n" + block + "\n"
        p.write_text(new)
        index_one(con, p)
    except OSError as e:
        raise ResolveError(f"{rel_of(p)}: cannot materialize ({e})") from e


def resolve_note(con, file_ref, args=(), materialize=False, use_cache=True, dry=False):
    """Run a note's declared script and return its output, unparsed.

    Contract: `script:`, `eval: yes`, optional `interpreter:`, `args:`,
    `timeout:`, `cache:`, `cache_extra:`. stdout is the answer, whatever the
    author decided an answer looks like — haystack never types or re-renders it.
    """
    if not EXEC_ENABLE:
        raise ResolveError("scripted notes disabled in config ([exec] enable = false)")
    p = real_path(file_ref)
    if not p.is_file():
        raise ResolveError(f"{file_ref}: not found")
    roots = _exec_roots()
    if not any(_inside(p, r) for r in roots):
        raise ResolveError(f"{file_ref}: note is outside allow_dirs")

    fm = frontmatter_of(p)
    script_rel = fm.get("script")
    if not isinstance(script_rel, str) or not script_rel.strip():
        raise ResolveError(f"{file_ref}: no `script:` declared in frontmatter")
    if str(fm.get("eval", "")).lower() not in ("yes", "true", "always"):
        raise ResolveError(f"{file_ref}: eval not granted — add `eval: yes` to the frontmatter")

    # script path: relative to the note first, then the vault root (a shared
    # `scripts/` dir referenced from many notes). Absolute paths only work if
    # they are already inside an allow_dir.
    raw = Path(str(script_rel)).expanduser()
    cands = [raw] if raw.is_absolute() else [p.parent / raw, VAULT / raw]
    sp, outside = None, None
    for c in cands:
        c = c.resolve()
        if not any(_inside(c, r) for r in roots):
            outside = outside or c
            continue
        if c.is_file():
            sp = c
            break
    if sp is None:
        if outside is not None:
            raise ResolveError(f"{file_ref}: script {script_rel} resolves outside allow_dirs")
        raise ResolveError(f"{file_ref}: script {script_rel} not found")
    interp = str(fm.get("interpreter") or INTERP_BY_EXT.get(sp.suffix, "")).strip()
    if not interp:
        raise ResolveError(f"{file_ref}: no interpreter for {sp.suffix} — set `interpreter:`")
    if interp not in EXEC_INTERPRETERS:
        raise ResolveError(f"{file_ref}: interpreter {interp!r} not in [exec] interpreters "
                           f"{EXEC_INTERPRETERS}")
    try:
        timeout = float(fm.get("timeout") or EXEC_TIMEOUT)
    except (TypeError, ValueError):
        timeout = EXEC_TIMEOUT

    dflt = fm.get("args") or []
    if isinstance(dflt, str):
        dflt = [dflt]
    argv = [interp, str(sp), *[str(x) for x in dflt], *[str(a) for a in args]]

    extras = fm.get("cache_extra") or []
    if isinstance(extras, str):
        extras = [extras]
    xpaths = [(p.parent / str(x)).resolve() for x in extras]
    try:
        key = _cache_key(sp.read_bytes(), argv[1:], xpaths)
    except OSError as e:
        raise ResolveError(f"{file_ref}: cannot read script ({e})") from e

    rel, srel = str(rel_of(p)), str(rel_of(sp))
    ttl = _cache_ttl(fm.get("cache"))
    if dry:
        print(f"[dry-run] would run in {p.parent}:\n  {' '.join(argv)}"
              f"\n  cache={'off' if ttl is None else ('hash-keyed' if ttl <= 0 else f'{ttl:g}s')}")
        return {"path": rel, "dry_run": True, "argv": argv}

    if use_cache and ttl is not None:
        row = con.execute("SELECT stdout, stderr, exit, ts FROM resolve_cache WHERE key=?",
                          (key,)).fetchone()
        if row and (ttl <= 0 or time.time() - row[3] <= ttl):
            out = {"path": rel, "stdout": row[0], "stderr": row[1], "exit": row[2],
                   "ms": 0.0, "cached": True, "computed_at": row[3], "script": srel}
            if materialize:
                _materialize(con, p, out, key)
            return out

    t0 = time.time()
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "HOME": str(p.parent),          # the note's dir, not the real home
           "LANG": os.environ.get("LANG", "C.UTF-8")}
    # new session per run: on timeout the whole process group dies, so a script
    # that spawned children cannot leave them running behind us
    try:
        pr = subprocess.Popen(argv, cwd=str(p.parent), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=env,
                              start_new_session=True)  # argv list: never shell=True
    except OSError as e:
        raise ResolveError(f"{file_ref}: cannot start {interp} ({e})") from e
    try:
        so, se = pr.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pr.pid, signal.SIGKILL)
        except OSError:
            pr.kill()
        pr.communicate()
        out = {"path": rel, "stdout": "", "stderr": f"timeout after {timeout:g}s",
               "exit": 124, "ms": round((time.time() - t0) * 1000, 1), "cached": False,
               "computed_at": time.time(), "script": srel, "timed_out": True}
        log_event(con, "resolve", rel, f"timeout {timeout:g}s {srel}")
        return out

    out = {"path": rel, "stdout": _clip(so), "stderr": _clip(se),
           "exit": pr.returncode, "ms": round((time.time() - t0) * 1000, 1),
           "cached": False, "computed_at": time.time(), "script": srel}
    if use_cache and ttl is not None:
        con.execute("INSERT OR REPLACE INTO resolve_cache VALUES(?,?,?,?,?,?)",
                    (key, rel, out["stdout"], out["stderr"], out["exit"], out["computed_at"]))
        con.commit()
    log_event(con, "resolve", rel, f"exit={pr.returncode} {len(so)}b {srel}")
    if materialize:
        _materialize(con, p, out, key)
    return out


def new_note(dirrel, name, title=None, dry=False):
    if "/" in name or "\\" in name or ".." in name or not name.strip():
        sys.exit(f"invalid note name: {name!r}")
    d = VAULT / dirrel
    p = d / f"{name}.md"
    if dry:
        print(f"[dry-run] would create {p} (templated frontmatter + INDEX line)")
        return
    d.mkdir(parents=True, exist_ok=True)
    if p.exists():
        sys.exit(f"{p} exists")
    p.write_text(f'---\ntitle: "{title or name}"\ndate: {DATE}\nstatus: active\n---\n\n# {title or name}\n\n')
    update_index(p)
    log_edit("new-note", str(p))
    log_event(connect(), "new-note", str(rel_of(p)))
    index_one(connect(), p)
    print(p)


def learn(con, qtext, path, commit=True):
    rp = real_path(path)
    # Containment: the resolved path must live inside the vault, or be one of
    # the config's explicitly listed EXTERNAL files. Existence alone is not
    # enough — VAULT/"../../etc/passwd" resolves to a real system file.
    allowed_external = rp in EXTERNAL.values() if EXTERNAL else False
    if not allowed_external:
        try:
            rp.resolve().relative_to(VAULT.resolve())
        except ValueError:
            sys.exit(f"{path}: not a vault path")
    if not (rp.is_file() or rp.is_dir()):
        sys.exit(f"{path}: not a vault path")
    # Identity snapshot for stale-pin re-anchoring: content hash (rename-only
    # moves) + title anchor text (semantic fallback that survives edits).
    # Folder pins: digest of the file-name tree + the dir basename — a folder
    # move keeps both, content edits keep the digest stable.
    fhash = fanchor = None
    fdigest = None
    if rp.is_file():
        fhash = hashlib.sha256(rp.read_bytes()).hexdigest()[:16]
        cs = chunks_of(rp)
        if cs and cs[0][0] == "(title)" and cs[0][1].strip():
            fanchor = cs[0][1]
    elif rp.is_dir():
        fanchor = rp.name
        fdigest = hashlib.sha256("\n".join(
            sorted(str(f.relative_to(rp)) for f in rp.rglob("*") if f.is_file())
        ).encode()).hexdigest()[:16]
    path = rel_of(rp)  # store index-relative paths only: absolute paths can
    # never match ranked paths (audit compares startswith) — a pin would be
    # dead on arrival. Real case: a pin learned with an absolute path sat
    # unmatchable until hand-normalized.
    rows = _load_learned()
    for row in rows:
        if row["qtext"] == qtext and row["path"] == path:
            row["hits"] = min(row["hits"] + 1, 3)
            break
    else:
        rows.append({"qtext": qtext, "path": path, "hits": 1,
                     "hash": fhash, "anchor": fanchor,
                     **({"fdigest": fdigest} if fdigest else {})})
    LEARNED_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    log_edit("learn", f"{qtext[:60]} -> {path}")
    print(f"learned: {qtext[:60]!r} -> {path}")


def unlearn(con, qtext, path):
    """Negative evidence: remove a wrong learned mapping (append-only record)."""
    rows = _load_learned()
    kept = [r for r in rows if not (r["qtext"] == qtext and r["path"] == path)]
    if len(kept) == len(rows):
        sys.exit(f"no learned entry for {qtext[:40]!r} -> {path}")
    LEARNED_FILE.write_text(json.dumps(kept, ensure_ascii=False, indent=1))
    log_edit("unlearn", f"{qtext[:60]} -> {path}")
    print(f"unlearned: {qtext[:60]!r} -> {path}")


def load_qa():
    if not QA_FILE.exists():
        sys.exit(f"no QA pairs yet ({QA_FILE}). Seed them: haystack.py learn "
                 "\"<query>\" <path>, or copy a qa.json template into that file.")
    try:
        data = json.loads(QA_FILE.read_text())
    except json.JSONDecodeError as e:
        sys.exit(f"{QA_FILE}: invalid JSON ({e})")
    return data.get("pairs", [])


def audit(con):
    # Learned corrections ARE ground truth: every `learn` (i.e. every real
    # "that's not what I want") automatically becomes a QA pair here — no
    # manual qa.json entry needed. qa.json stays as the seeded extra layer.
    pairs = load_qa() if QA_FILE.exists() else []
    learned = [(r["qtext"], r["path"]) for r in _load_learned()]
    if not pairs and not learned:
        sys.exit("no ground truth: qa.json empty and learned.json empty.")
    reindex(con)
    passed = failed = 0
    lpassed = lfailed = 0
    misses = []
    for qtext, expect in pairs:
        top, paths = query(con, qtext, k=5)
        ranked = [paths[i] for i in top]
        if any(p.startswith(expect) or p == expect for p in ranked[:3]):
            passed += 1
        else:
            failed += 1
            misses.append((qtext, expect, ranked[0]))
    for qtext, expect in learned:
        top, paths = query(con, qtext, k=5)
        ranked = [paths[i] for i in top]
        if any(p.startswith(expect) or p == expect for p in ranked[:3]):
            lpassed += 1
        else:
            lfailed += 1
            misses.append((qtext, expect, ranked[0]))
    line = (f"{time.strftime('%Y-%m-%d %H:%M')} audit: "
            f"{passed}/{passed + failed} qa.json, "
            f"{lpassed}/{lpassed + lfailed} learned passed")
    if misses:
        line += " | misses: " + "; ".join(
            f"{q[:40]!r} want {e[:50]} got {g}" for q, e, g in misses)
    with open(LOG_DIR / "audit.log", "a") as f:
        f.write(line + "\n")
    print(line)
    sys.exit(1 if misses else 0)


def _llm(prompt, max_tokens=200):
    """Query-generation backend: [eval] url/model in config (default
    127.0.0.1:8081 lfm3 — a 1.7B reasoning model is enough to paraphrase)."""
    sec = _cfg.get("eval", {})
    url = sec.get("url", "http://127.0.0.1:8081").rstrip("/")
    model = sec.get("model", "lfm3")
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens, "temperature": 0.7,
                    # reasoning models burn the whole budget thinking; eval-gen
                    # wants the answer, not the chain of thought
                    "chat_template_kwargs": {"enable_thinking": False}}).encode(),
        {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            msg = json.load(r)["choices"][0]["message"]
    except Exception:
        return ""  # gen is best-effort: an empty file yields no pairs, not a crash
    c = msg.get("content") or ""
    if not c.strip():
        # reasoning models can return the whole budget as reasoning_content
        # with empty content: salvage a final-answer block if one exists
        rc = msg.get("reasoning_content") or ""
        m = re.search(r"(?:final answer|answer)[:\s]*(.+)", rc, re.I | re.S)
        c = (m.group(1) if m else "").strip()
    return c


def eval_gen(con, limit=0, dest=None, workers=4):
    """P2: synthetic QA — for each (or N sampled) note, generate 2 natural
    queries (nickname-style + literal-style, no verbatim title reuse; arXiv
    2609.38473 protocol) -> qa_gen.json. Synthetic benchmarks reliably RANK
    retriever variants (arXiv 2508.11758) — exactly what the audit needs.
    Concurrent requests (workers=N): the server is the bottleneck either way,
    but overlapping streams cuts wall-clock when it has slots (-np)."""
    from concurrent.futures import ThreadPoolExecutor
    out = []
    files = [p for p in walk() if rel_of(p) not in SKIP_FILES]
    if limit:
        files = files[::max(1, len(files) // limit)]
    print(f"generating queries for {len(files)} files ({workers} workers, needs the LLM endpoint)...")

    def gen_one(p):
        head = "\n".join(p.read_text(errors="replace").split("\n")[:15])
        txt = _llm(
            "You generate test queries for a personal-notes search engine. "
            "Given a note's start, write 2 search queries the note's OWNER would type: "
            "one vague/nickname-style, one literal-style. NEVER reuse words from the title verbatim. "
            "Reply with ONLY the two queries, one per line.\n\n" + head, max_tokens=1024)
        return [x.strip("-*.0123456789. ") for x in txt.strip().split("\n") if x.strip()][:2]

    done = [0]
    def collect(fut):
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"  {done[0]}/{len(files)} files, {len(out)} queries")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(gen_one, p): p for p in files}
        for f in futs:
            f.add_done_callback(collect)
        for f, p in futs.items():
            try:
                for q in f.result():
                    if len(q.split()) >= 2:
                        out.append([q, rel_of(p)])
            except Exception as e:
                print(f"  skip {rel_of(p)}: {e}")
    gen_file = Path(str(dest) if dest else _cfg.get("audit", {}).get("qa_gen_file", str(CFG_PATH.parent / "qa_gen.json")))
    gen_file.write_text(json.dumps({"pairs": out}, ensure_ascii=False, indent=1))
    print(f"wrote {len(out)} synthetic pairs -> {gen_file}")


QUERY_FILLER = re.compile(
    r'^\s*(?:search|find|look(?:\s+for)?|check|show|get)\s*(?::|for|me|up)?\s*',
    re.I)

# Query-formation operators: A1 research-proven rewrite pass (filler + synonym).
QF_FILLERS = frozenset({
    'dude', 'bro', 'man', 'mate', 'hey', 'yo', 'eh',
    'whats', 'wont', 'cant', 'didnt', 'doesnt', 'isnt',
    'arent', 'couldnt', 'wouldnt', 'shouldnt',
    'gonna', 'wanna', 'gotta',
    'thats', 'heres', 'theres', 'wheres', 'whos', 'id',
    'ive', 'im', 'its',
    'again', 'already', 'still', 'yet', 'also',
    'stuff', 'things', 'bit', 'sort', 'type',
})
_QF_CONTRACTIONS = [
    (r'\bwhats\b', 'what'), (r"\bwont\b", "won't"),
    (r"\bcant\b", "can't"), (r"\bdidnt\b", "didn't"),
    (r"\bdoesnt\b", "doesn't"), (r"\bisnt\b", "isn't"),
    (r"\barent\b", "aren't"), (r"\bcouldnt\b", "couldn't"),
    (r"\bwouldnt\b", "wouldn't"), (r"\bshouldnt\b", "shouldn't"),
    (r"\bgonna\b", "going-to"), (r"\bwanna\b", "want-to"),
    (r"\bgotta\b", "got-to"), (r"\bthats\b", "that's"),
    (r"\bheres\b", "here's"), (r"\btheres\b", "there's"),
    (r"\bwheres\b", "where's"), (r"\bwhos\b", "who's"),
    (r"\bim\b", "I'm"), (r"\bive\b", "I've"), (r"\bits\b", "it's"),
]
_QF_SYNONYMS = {
    'fastest': {'performance'}, 'speed': {'performance'},
    'slow': {'laggy', 'latency'},
    'setup': {'configuration', 'config', 'tune', 'tuning'},
    'configure': {'configuration', 'config', 'tune', 'tuning'},
    'tune': {'configuration', 'config', 'tune', 'tuning'},
    'comparison': {'compare', 'versus', 'contrast'},
    'compare': {'compare', 'versus', 'contrast'},
    'deep': {'thorough', 'extensive', 'comprehensive', 'detail'},
    'diver': {'thorough', 'extensive', 'comprehensive', 'detail'},
    'dive': {'thorough', 'extensive', 'comprehensive', 'detail'},
    'overview': {'summary', 'survey'},
}


def _apply_filler_strip(text):
    """Remove filler words that carry no retrieval semantics."""
    t = text.lower()
    for pat, repl in _QF_CONTRACTIONS:
        t = re.sub(pat, repl, t)
    result_words = []
    for token in re.findall(r"[^\s]+", text):
        tl = token.lower()
        stripped = tl.rstrip(',.!?;:\'')
        if not stripped or stripped == tl:
            result_words.append(token)
            continue
        if stripped in QF_FILLERS:
            continue
        prefix = token[:len(token) - len(stripped)]
        suffix = token[len(stripped):]
        result_words.append(prefix + stripped + suffix)
    return ' '.join(result_words).strip()


def _apply_synonym_expansion(text):
    """Append synonym expansions as additional search tokens."""
    lower = text.lower()
    extra = []
    for k, v in _QF_SYNONYMS.items():
        if k in lower:
            extra.extend(v)
    if not extra:
        return text
    seen = set()
    unique = []
    for w in extra:
        if w not in seen:
            seen.add(w)
            unique.append(w)
    return text + ' ' + ' '.join(unique)


def _rewrite_query(text):
    """A1 chain: filler strip -> synonym expansion. Config-gated."""
    if not _cfg.get("query_formation", {}).get("enabled", False):
        return text
    t = _apply_filler_strip(text)
    t = _apply_synonym_expansion(t)
    return t


def normalize_query(text):
    """Strip search-verb prefixes and quote marks: 'Search: "foo" bar' ->
    'foo bar'. These tokens are query metadata, not content ('search' has
    df=848 in this corpus — pure dilution in both streams)."""
    t = text.replace('"', "").replace("\u201c", "").replace("\u201d", "")
    for _ in range(2):
        t2 = QUERY_FILLER.sub("", t)
        if t2 == t:
            break
        t = t2
    return t.strip() or text.strip()


def stale_pair(con, qtext, expect, paths, texts):
    """A pair is unanswerable when its target is gone or carries no lexical
    evidence for the query (translation-only targets, renamed notes). Stale
    pairs measure the eval, not the router — excluded and reported."""
    if expect not in set(paths) or not (VAULT / expect).exists():
        return "target-missing"
    toks = set(re.findall(r"\w{4,}", qtext.lower())) - STOP
    tgt = [t for p, t in zip(paths, texts) if p == expect]
    ev = [w for w in toks if any(w in t.lower() for t in tgt)]
    if len(toks) and not ev:
        return "no-target-evidence"
    return None


def eval_pairs(con, pairs):
    """R@3 + MRR for a pairs list. Shared by `eval` and `pick-encoder`.
    Stale pairs (unanswerable) are excluded from the score and listed."""
    all_paths, _, _, all_texts = load_all(con)
    recall = mrr = 0.0
    scored = stale = 0
    stale_list = []
    for qtext, expect in pairs:
        why = stale_pair(con, qtext, expect, all_paths, all_texts)
        if why:
            stale += 1
            stale_list.append(f"  [{why}] {qtext[:60]!r} -> {expect}")
            continue
        scored += 1
        top, qpaths = query(con, qtext, k=10)
        ranked = [qpaths[i] for i in top]
        for rank_i, p in enumerate(ranked[:3]):
            if p.startswith(expect) or p == expect:
                recall += 1
                mrr += 1.0 / (rank_i + 1)
                break
    for line in stale_list:
        print(line)
    n = max(1, scored)
    if stale:
        print(f"  ({stale} stale pair(s) excluded — see above)")
    return recall / n, mrr / n


def eval_run(con, qa_file=None):
    """Recall@3 + MRR over a synthetic (or any) pairs file. Diagnostic, not a gate."""
    f = Path(qa_file or _cfg.get("audit", {}).get("qa_gen_file", str(CFG_PATH.parent / "qa_gen.json")))
    if not f.exists():
        sys.exit(f"no {f} — run eval-gen first")
    pairs = json.loads(f.read_text()).get("pairs", [])
    recall, mrr = eval_pairs(con, pairs)
    print(f"eval {f.name}: Recall@3 {recall:.3f}  MRR {mrr:.3f}  ({len(pairs)} pairs)")


def pick_encoder(args):
    """A/B encoder candidates on THIS vault: score each on a throwaway DB over
    synthetic (or --pairs) queries, print the table, --yes swaps config and
    rebuilds. Encoder choice is corpus-shaped (same models, opposite verdicts
    on personal vs foreign vaults — RESEARCH.md), so candidates are measured,
    never predicted from model cards."""
    urls, pairs_file, limit, yes = [], None, 30, "--yes" in args
    rest = [x for x in args if x not in ("--yes",)]
    i = 0
    while i < len(rest):
        if rest[i] == "--pairs" and i + 1 < len(rest):
            pairs_file = rest[i + 1]
            i += 2
        elif rest[i] == "--limit" and i + 1 < len(rest):
            limit = int(rest[i + 1])
            i += 2
        else:
            urls.append(rest[i])
            i += 1
    if not urls:
        sys.exit("pick-encoder: give at least one embeddings url (current first)")
    # default candidate list: keep current first so ties keep the incumbent
    if EMBD_URL not in urls:
        urls = [EMBD_URL] + urls
    if not (pairs_file and Path(pairs_file).exists()):
        gen = Path(pairs_file or (Path(tempfile.mkdtemp(prefix="hay-pick-")) / "qa_gen.json"))
        print(f"no pairs file — generating ({limit} files, needs the LLM endpoint)...")
        eval_gen(connect(), limit=limit, dest=gen)
        pairs_file = str(gen)
    pairs = json.loads(Path(pairs_file).read_text()).get("pairs", [])
    if len(pairs) < 5:
        sys.exit(f"only {len(pairs)} pairs — too few to rank encoders; raise --limit")
    rows = []
    for url in urls:
        old = (EMBD_URL, EMBD_MODEL, DB)
        tmpdir = tempfile.mkdtemp(prefix="hay-pick-")
        try:
            globals()["EMBD_URL"], globals()["EMBD_MODEL"] = url, ""
            globals()["DB"] = Path(tmpdir) / "pick.sqlite"
            globals()["_NO_REANCHOR"] = True  # throwaway A/B: never rewrite real pins
            globals()["_PIN_VEC_CACHE"].clear()  # candidate encoder: cached pin vecs are invalid
            c = connect()
            if not reindex(c):
                print(f"  {url}: FAILED (embeddings unreachable)")
                continue
            r, m = eval_pairs(c, pairs)
            rows.append((url, r, m, len(pairs)))
            print(f"  {url}: Recall@3 {r:.3f}  MRR {m:.3f}")
        except Exception as e:
            print(f"  {url}: FAILED ({str(e)[:80]})")
        finally:
            globals()["EMBD_URL"], globals()["EMBD_MODEL"], globals()["DB"] = old
            globals()["_NO_REANCHOR"] = False
            globals()["_PIN_VEC_CACHE"].clear()
    if not rows:
        sys.exit("pick-encoder: every candidate failed")
    rows.sort(key=lambda x: (-x[1], -x[2]))
    print(f"\n{'url':<50} Recall@3   MRR")
    for url, r, m, n in rows:
        print(f"{url:<50} {r:.3f}      {m:.3f}   ({n} pairs)")
    win = rows[0]
    print(f"\nwinner: {win[0]}  (+{100 * (win[1] - rows[-1][1]):.1f}pp R@3 over worst)")
    if not yes:
        print("dry run — re-run with --yes to switch config and rebuild the index")
        return
    if win[0] == EMBD_URL:
        print("winner is the current encoder — config untouched")
        return
    t = CFG_PATH.read_text()
    m = re.search(r"^\[embeddings\]\n(?:(?!\[).*\n)*", t, re.M)
    if not m:
        sys.exit("no [embeddings] section in config")
    seg = m.group(0)
    new_seg = re.sub(r'^url\s*=\s*".*"$', f'url = "{win[0]}"', seg, flags=re.M)
    new_seg = re.sub(r'^model\s*=\s*".*"$', 'model = ""', new_seg, flags=re.M)
    CFG_PATH.write_text(t.replace(seg, new_seg))
    DB.unlink(missing_ok=True)  # embeddings swapped: full rebuild (learned pins live outside the cache)
    reindex(connect())
    print(f"switched to {win[0]}, index rebuilt ({CFG_PATH})")


def mine_aliases(con, min_folder_df=2, max_corpus_df=3, top=5):
    """Alias mining: tokens distinctive to one folder (frequent inside, rare
    outside) are likely the user's nicknames for that project. Candidate list
    for `learn` — nothing is auto-taught."""
    rows = list(con.execute("SELECT path, heading, text FROM chunks WHERE heading='(title)'"))
    corpus = [t.lower() for _, _, t in rows]
    n = len(corpus)
    leaf = {}
    for path, _, text in rows:
        folder = "/".join(path.split("/")[:-1]) if "/" in path else path
        leaf.setdefault(folder, []).append((path, text.lower()))
    out = []
    for folder, items in sorted(leaf.items()):
        nfiles = len(items)
        if nfiles < min_folder_df:
            continue
        cands = []
        for w in {x for _, t in items for x in re.findall(r"\w{4,}", t) if x not in STOP}:
            in_folder = sum(1 for _, t in items if w in t)
            df = sum(1 for t in corpus if w in t)
            # distinctive = repeated inside the folder, rare outside it
            if in_folder >= 2 and df <= max_corpus_df:
                cands.append((w, in_folder, df))
        cands.sort(key=lambda x: (-x[1], x[2]))
        if cands:
            out.append((folder, cands[:top]))
    for folder, cands in out:
        print(folder + "\t" + ", ".join(f"{w} (x{fi}, df{df})" for w, fi, df in cands))
    return out


def review(con, text):
    """Interactive feedback loop: rank, accept or teach."""
    top, paths, heads, texts, scores = rank(con, text, k=5)
    for n, i in enumerate(top, 1):
        snip = re.sub(r"\s+", " ", str(texts[i])[:100])
        print(f"{n}. {paths[i]}  ({heads[i]}, {scores[i]:.2f})\n   {snip}")
    print("Reply with the number that's right (1-5), 'q' to quit, or type the correct path.")
    try:
        ans = input("> ").strip()
    except EOFError:
        return
    if ans.isdigit() and 1 <= int(ans) <= len(top):
        learn(con, text, paths[int(top[int(ans) - 1])])
    elif ans and ans != "q":
        learn(con, text, ans)


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd = a[0]
    dry = "--dry-run" in a
    a = [x for x in a if x != "--dry-run"]
    con = connect()
    if cmd == "reindex":
        reindex(con)
    elif cmd == "query":
        k = 5
        if "-k" in a:
            k = int(a[a.index("-k") + 1])
            a = a[:a.index("-k")] + a[a.index("-k") + 2:]
        query(con, " ".join(a[1:]), k, log=True)
    elif cmd == "recent":
        args = a[1:]
        op = ""
        n = 20
        if args and args[0].lstrip("-").isdigit():
            n = abs(int(args[0]))
            args = args[1:]
        if args and args[0] in ("query", "append", "reindex", "move-out",
                                "new-note", "cluster", "learn"):
            op = args[0]
        recent(con, n, op)
    elif cmd == "conflicts":
        verify = "--verify" in a
        conflicts(con, verify=verify)
    elif cmd == "clusters":
        list_clusters(con)
    elif cmd == "find-file":
        find_file(con, a[1:])
    elif cmd == "append":
        append(a[1], a[2], " ".join(a[3:]), dry)
    elif cmd == "frontmatter":
        set_frontmatter(a[1], a[2], dry)
    elif cmd == "new-note":
        new_note(a[1], a[2], a[3] if len(a) > 3 and not a[3].startswith("-") else None, dry)
    elif cmd == "learn":
        learn(con, " ".join(a[1:-1]).strip('"'), a[-1])
    elif cmd == "unlearn":
        unlearn(con, " ".join(a[1:-1]).strip('"'), a[-1])
    elif cmd == "review":
        review(con, " ".join(a[1:]))
    elif cmd == "eval-gen":
        eval_gen(con, int(a[1]) if len(a) > 1 else 0,
                 workers=int(a[2]) if len(a) > 2 else 4)
    elif cmd == "pick-encoder":
        pick_encoder(a[1:])
    elif cmd == "eval":
        eval_run(con, a[1] if len(a) > 1 else None)
    elif cmd == "aliases":
        mine_aliases(con)
    elif cmd == "resolve":
        flags = [x for x in a[1:] if x.startswith("--")]
        rest = [x for x in a[1:] if not x.startswith("--")]
        if not rest:
            sys.exit("resolve: usage: resolve <file> [args...] [--materialize] [--no-cache]")
        try:
            out = resolve_note(con, rest[0], rest[1:],
                               materialize="--materialize" in flags,
                               use_cache="--no-cache" not in flags, dry=dry)
        except ResolveError as e:
            print(json.dumps({"error": str(e)}))
            sys.exit(2)
        print(json.dumps(out, indent=2))
        if out.get("timed_out"):
            sys.exit(124)
    elif cmd == "audit":
        audit(con)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
