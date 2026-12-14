# Vendor CLI parity: codex & antigravity

Goal: the two external agent CLIs (`codex`, `agy`) are integrated through **one
adapter family**, with the same verbs, the same status semantics, and the same
error vocabulary. Auth stays vendor-owned in both cases: Hermes invokes the
vendor command or the ACP method and reads the result; it never parses, copies,
or proxies credentials.

## 1. What is wired today (verified from source)

| Side | Runtime seam | JSON-RPC / ACP methods actually used |
|---|---|---|
| codex | `agent/transports/codex_app_server.py` (`api_mode=codex_app_server`) | `initialize`, `thread/start`, `thread/resume`, `thread/compact/start`, `turn/start`, `turn/steer`, `turn/interrupt` + events `turn/started`, `turn/completed`, `thread/compacted` |
| antigravity | `agent/transports/antigravity_app_server*.py` (`api_mode=antigravity_app_server`, dev branch) | `initialize`, `session/new`, `session/resume`, `session/prompt`, `session/cancel`, `session/close` |

Neither runtime carries **account** operations, catalog listing, review, session
listing/fork/queue/archive, or extension management. Auth lives outside the
runtime: codex in `~/.codex/auth.json` (managed by `codex login`), antigravity in
the vendor credential store (managed by ACP `authenticate` / `agy login`).

`hermes auth status openai-codex` reports *logged out* while codex turns work:
that command inspects Hermes' own credential pool, not the vendor. The same
false negative applies to antigravity.

## 2. Vendor surface inventory

### codex

```
agents            command center / session browsing
exec  exec-server non-interactive execution
review            code review (optionally branch/commit scoped)
resume fork queue resume, fork, and queue a message into a thread
archive delete unarchive  session lifecycle
mcp list|get|add|remove|login|logout
plugin            plugin management
sandbox           run a command inside Codex's sandbox
doctor features debug completion update
app-server daemon|proxy|generate-ts|generate-json-schema
remote-control    app-server daemon with remote control
migrate-rollouts migrate-nfs-db
login status / login / logout
```

### agy

```
acp               ACP stdio server (what the runtime drives)
login (--status, --no-browser) / logout
usage             account quota usage
models            model catalog (id + display name)
agent(s)          available agents
conversations     list | clean | compact
mcp               add|remove|list|enable|disable
plugin(s)         install|uninstall|list|enable|disable
remote-control    start|status|stop
mic-serve         serve this host's microphone
changelog install update
```

Session flags: `--model --effort --mode(accept-edits|auto|plan) --sandbox
--add-dir --settings --project --new-project --continue --conversation
--remote-agent --json-schema --print-timeout --input-format/--output-format
(text|json|stream-json)`.

## 3. Gap → verb mapping

One verb table per family; each adapter implements the verbs the vendor supports
and reports `unsupported` for the rest (never fakes it).

| Family | Verbs | codex | antigravity | Status |
|---|---|---|---|---|
| auth | `status` `login` `logout` | CLI (`codex login status`, `codex login`, `codex logout`) | `agy login --status` / ACP `authenticate` / `agy logout` | **this cut** |
| catalog | `usage` `models` | `unsupported` (no CLI verb; model list comes from the app-server) | `agy usage`, `agy models` | **this cut** |
| session | `list` `resume` `fork` `queue` `archive` `delete` `compact` | `agents`, `resume`, `fork`, `queue`, `archive`, `delete`, `unarchive` | `conversations list/clean/compact`, `--continue`, `--conversation` | next |
| run | `exec` `exec-stream` `review` | `exec --json`, `review --base/--commit/--uncommitted` | `-p` + `--output-format json`, plan mode via `--extra` | **done** (`cli-run`, `cli-review`) |
| ext | `mcp-list`, `plugin-list` | `mcp list`, `plugin list` | `mcp list`, `plugin list` | **done** (`cli-ext`) |
| param | `mode` `sandbox` `add-dir` `settings` `project` | `-c`, `-s`, `-C` | `--mode --sandbox --add-dir --settings --project --new-project --remote-agent --continue --conversation` | **done** (`cli-run` flags) |
| diag | `doctor` `features` `version` `update` `changelog` | `doctor`, `features list`, `update` | `changelog`, `update` | **done** (`cli-diag`) |
| device | `remote-control` `mic-serve` | `remote-control` | `remote-control`, `mic-serve` | optional |

## 4. Rules the adapters must keep

1. **Vendor owns the token.** No adapter opens `auth.json`, `~/.gemini`, or the
   isolation home's credential files. Status comes from a vendor command or an
   ACP `initialize` + `session/new` probe.
2. **`unsupported` is a first-class answer.** A verb the vendor lacks must return
   `supported=False` with the vendor's own reason, never a silent no-op.
3. **Classify by code, not text.** antigravity: `-32000` needs auth, `-32602` bad
   params / unsupported method, `-32603` environment cannot complete the flow.
   codex: quota exhaustion is `usage_limit`, auth failure is `auth`.
4. **Never proxy.** Driving the official binary (or ACP) as a subagent is
   permitted by Google's FAQ; repurposing it as a raw model proxy, pooling
   accounts, or reselling entitlements is not.
5. **One status source of truth.** `hermes cli-auth status` must reflect the
   vendor, not Hermes' credential pool.

## 5. Commands added by this cut

```
hermes cli-auth status  <codex|antigravity> [--json]
hermes cli-auth login   <codex|antigravity> [--no-browser] [--timeout S]
hermes cli-auth logout  <codex|antigravity>
hermes cli-auth usage   <antigravity> [--json]
hermes cli-auth models  <antigravity> [--json]
```

Exit codes: `0` ok, `1` vendor reported failure / not authenticated,
`2` unsupported verb for that vendor, `3` vendor binary missing.
