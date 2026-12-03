# Setup issues found on a fresh CachyOS laptop (2026-11-30)

Environment: CachyOS, Hyprland/Wayland, Python 3.14 (PEP 668, no pip module, no
numpy), `llama-cpp` 1.0.0 from the distro repo, Hyprland user session (no X11
keymap inheritance). Install path: `~/src/haystack` + `uv venv` + systemd
`--user` unit. Everything below was hit for real during that install.

## 1. `setup.sh` is not executable in a fresh clone
`git clone` preserves mode 644 → `./setup.sh --start` fails with
`Permission denied`. The README's quickstart is `./setup.sh --start`.
Fix: `git update-index --chmod=+x setup.sh` and commit.

## 2. `--systemd` and the nohup server fight over the port
`setup.sh --start --systemd` first launches a `nohup llama-server` on :8082 and
*then* installs+enables the unit. The unit starts, cannot bind :8082, exits 1,
restarts 5×, ends in `start-limit-hit` — while `curl /health` still answers from
the nohup process, so the install looks fine until the next reboot.
Fix: when `SYSTEMD=1`, skip the nohup branch entirely (or kill it before
`systemctl --user start`), and verify `systemctl --user is-active` instead of
only curl.
Workaround used: `kill <nohup pid>; systemctl --user reset-failed
haystack-embd.service; systemctl --user start haystack-embd.service`.

## 3. Missing-vault is a silent no-op
`config.toml` defaults `vault.path = ~/notes`, which `setup.sh` never creates.
`reindex` then prints `indexed: 0 updated, 0 removed, 0 files` and exits 0 — an
agent or user sees "success" with an empty index.
Fix: create the vault dir in setup, and make reindex fail loudly (non-zero, with
`vault.path does not exist`) when the root is missing.

## 4. `reindex` hard-depends on the embedder, `rank` does not
`rank()` degrades to lexical with a logged `embed-fallback`, but `reindex`
refuses to run at all: `embeddings endpoint unreachable — index left untouched`.
That asymmetry means you cannot bootstrap or rebuild while the server is down,
and agents get an index that silently stops updating.
Fix: either index lexically-only with a warning (chunks get vectors later on the
next reindex), or exit non-zero with a message that names the config key.

## 5. Progress output goes to stdout
Every `reindex`/`learn`/`audit` print lands on stdout, which corrupts any
stdio JSON-RPC/MCP wrapper (newline-delimited framing) and complicates
`--json` consumers.
Fix: send progress to stderr, or gate on `NR_QUIET=1` / `--quiet`.

## 6. `audit` exits the process; library callers can't tell pass from crash
`audit` uses `sys.exit(0)` on pass and `sys.exit(n)` on failure; an embedded
caller has to catch `SystemExit` and guess. `learn`/`reindex` likewise use
`sys.exit(str)` for user errors.
Fix: return status codes from the functions, keep `sys.exit` only in `main()`,
and expose a documented error type.

## 7. No public config accessor
`CFG_PATH` is public but the parsed config is `_cfg` (private). Any integration
(MCP wrapper, server.py sibling, future plugin) either reaches into a private
name or re-parses the TOML.
Fix: `cfg = ...` / `get_config()` public accessor.

## 8. `setup.sh` prints a broken command when llama-server is absent
With no llama-server on PATH, the epilogue prints
`  -m /path/model.gguf --embeddings ...` — `$LLAMA_SERVE` is empty, so the
"run this" line starts mid-command.
Fix: branch the epilogue on `-n "$LLAMA_SERVE"`.

## 9. README/quickstart gaps (agent-facing)
- No mention that numpy is required (system python on Arch/CachyOS has none and
  PEP 668 blocks `pip install` — README says "stdlib + numpy only", quickstart
  never installs it).
- No "always on" recipe: `systemctl --user enable` alone does not survive
  logout; `loginctl enable-linger $USER` is required and undocumented.
- Ships an HTTP API but no MCP server, despite "built for AI agents". A ~180-line
  stdlib stdio MCP wrapper (7 tools: query/find/review/learn/reindex/health/
  audit) was written locally against the module — good candidate to upstream as
  `mcp_server.py` + a README section, since every MCP client then gets the
  query-before-grep behaviour for free.
