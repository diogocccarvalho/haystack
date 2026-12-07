# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions are
`MAJOR.MINOR.PATCH`. `haystack.py` carries `__version__`, and `GET /health`
reports it, so a running server can be identified without reading the tree.

## [0.1.0] — 2026-12-07

First tagged release. Everything below shipped before tags existed, except the
scripted-notes block, which is the reason for tagging.

### Added — scripted notes (`resolve`)

A note can carry a handler instead of (or as well as) prose:

```markdown
---
title: "Project X package name"
script: scripts/pkg_name.py      # note-relative, else vault-relative
eval: yes                        # required, per note
cache: yes                       # hash-keyed; or a ttl in seconds
cache_extra: ["vars.yaml"]       # files hashed into the cache key
args: ["project.x.package"]      # default args, caller args are appended
asks: ["what package does project x use"]
---
```

- `haystack.py resolve <file> [args...] [--materialize] [--no-cache] [--dry-run]`
- `POST /resolve {"path","args":[],"materialize":false,"no_cache":false}` →
  `{stdout, stderr, exit, ms, cached, computed_at, script, path}`
- Output is **opaque**: haystack transports stdout verbatim and never parses,
  types or re-renders it. A table, a number, `true`/`false` — the author decides.
- `--materialize` writes the answer into the note between
  `<!-- hs:result hash=… -->` / `<!-- /hs:result -->` and reindexes that one
  file, so a computed answer becomes ordinary searchable text (the org-babel
  `#+RESULTS:` pattern). Retrieval then needs no execution.
- `asks:` is indexed as its own `(asks)` chunk — the question surface a computed
  answer needs in order to be retrievable at all. Absent key = unchanged chunking.
- Cache: `resolve_cache(key, path, stdout, stderr, exit, ts)`; the key is
  sha256(script bytes + argv + mtime/size of every `cache_extra:` file), so a
  changed input invalidates and an undeclared input is the author's documented
  risk (knitr's lesson).
- Rails: `[exec] enable/interpreters/timeout/allow_dirs` in config, `eval: yes`
  per note, interpreter allowlist, argv list (never a shell), cwd and HOME set to
  the note's directory, PATH/LANG only in the environment, `start_new_session` +
  `killpg` on timeout (no orphaned grandchildren), 256 KiB output cap, every run
  logged to `events`. `/resolve` is served outside the global request lock, so a
  slow script cannot stall `/query`. `/query` never executes anything.
- Tests: `tests/resolve.py`, 21 scenarios (gating, traversal, allowlist, verbatim
  stdout, nonzero exit, timeout, grandchild kill, no shell expansion, cache hit,
  `cache_extra` invalidation, materialize idempotency, `asks` retrieval,
  materialized answer searchable, API 200/400/400).

### Added — earlier, untagged

- Hybrid retrieval: RRF fusion of dense + lexical ranking, rare-token identifier
  bonus, title/top field boost; optional cross-encoder rerank.
- Learned corrections (`learn`/`unlearn`, append-only `learned.json`) with
  anchor-based re-anchoring across renames and moves, plus a two-call
  `/review` teach loop for headless agents.
- `superseded_by` frontmatter (one-truth rule), `conflicts` near-dupe scan,
  alias mining per folder, semantic cluster layer (off by default: measured
  neutral-negative on content alone).
- Temporal boosts (recency / asked-before) for relative-time queries.
- Query formation pass (normalization + gated rewrite), stale-pair guard in
  `audit`, evaluator harness (`eval`, `eval-gen`, `pick-encoder`).
- HTTP API (`server.py`): `/query /find /append /frontmatter /new-note /learn
  /review /unlearn /aliases /reindex /health`, optional bearer token.
- `tests/sim.py`: 78 adversarial CLI/API scenarios; `notes_remark`-style vault
  conventions (INDEX.md maintenance, edit log).

### Changed

- `GET /health` now also returns `"version"`.
- `server.py` docstring documents `/resolve` and the health shape.

### Notes

- Measured decisions and rejected changes: `docs/RESEARCH.md`.
- Failure catalog (each retrieval bug → a design rule): `docs/SHORTCOMINGS.md`.
- Install breakages hit on a real CachyOS box: `docs/SETUP-ISSUES.md`.
