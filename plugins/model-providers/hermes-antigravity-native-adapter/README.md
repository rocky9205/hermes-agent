# Hermes Antigravity native ACP adapter

An independent Hermes Agent model provider that connects to Google's official `agy acp` process. This is a fork of [rhgo1749/hermes-antigravity-acp](https://github.com/rhgo1749/hermes-antigravity-acp). It adds an opt-in path for Antigravity's native coding tools with one-time approval through a Hermes group. It is not affiliated with Google, Nous Research, or the upstream plugin author.

## What this fork adds

- Optional native `run_command`, `read_file`, `write_file`, and `edit_file` tools. The upstream provider's default Hermes-owned tool path remains the default here.
- A session-scoped permission bridge that binds the ACP tool call to its arguments, working directory, and Hermes approval decision. Missing, expired, or malformed approvals are denied.
- A required Antigravity `force_ask` workspace hook for commands and writes. The adapter refuses native mode when the hook is absent or changed.
- A separate ACP resume scope for native mode, so it does not reuse checkpoints from the upstream tool mode.
- Optional workspace permissions: edits inside the workspace and terminal commands inside Antigravity's sandbox can run without a prompt; permission requests outside that boundary still reach Hermes for one-time approval.
- In native mode, the adapter opens the Antigravity ACP session without a Hermes MCP server. The official Antigravity runtime owns its coding tool loop; the adapter returns the completed turn to Hermes. This is an intermediate step toward a dedicated Hermes ACP agent runtime, not that runtime itself.

## Requirements and installation

Requires Hermes Agent `>=0.21.6`, Python 3, and the official Antigravity CLI (`agy`) installed separately. The plugin does not include the CLI or Google credentials. Sign in to the official CLI using an access method permitted by your account terms.

```bash
hermes plugins install https://github.com/rocky9205/hermes-antigravity-native-adapter.git --enable
```

The included `launch_config.json` starts `agy acp` from `PATH`. If `agy` is elsewhere, set `HERMES_ANTIGRAVITY_ACP_COMMAND` to its path through the Hermes profile configuration.

Native tools are **off by default**. To enable them for a dedicated Hermes profile, create a workspace, install the hook, and set the following profile environment variables:

```bash
mkdir -p /absolute/path/to/workspace
python3 install_workspace_hook.py /absolute/path/to/workspace
HERMES_ANTIGRAVITY_NATIVE_TOOLS=1
HERMES_ANTIGRAVITY_NATIVE_CWD=/absolute/path/to/workspace
```

The last two lines are configuration values, not shell commands. Restart the Hermes profile after changing them. The exact method for setting profile environment variables depends on the Hermes installation.

For workspace permissions, use `"process_args": ["acp", "--sandbox", "--add-dir", "/absolute/path/to/workspace"]` in `launch_config.json` and remove this plugin's `hermes-native-approval` force-ask hook from the workspace. The `--add-dir` path must match `HERMES_ANTIGRAVITY_NATIVE_CWD` after resolving symlinks. The ACP server reads its policy from `~/.gemini/antigravity-cli/settings.json`; set `"agentMode": "accept-edits"`, `"enableTerminalSandbox": true`, `"toolPermission": "proceed-in-sandbox"`, and `"permissions": {"allow": ["write_file(/absolute/path/to/workspace)"]}`. The exact `write_file` rule makes ACP mount the workspace read-write in the sandbox. This is a user-level Antigravity CLI setting, so it affects other CLI sessions for that OS user. The plugin checks these values on each turn and refuses workspace mode if the policy becomes more permissive or contains broader allow rules. Without this setup, keep the force-ask hook and the default `agy acp` arguments for one-time approval of each command and write.

## Permissions and limits

The adapter asks Hermes for each native command or write and denies it unless an approval is returned. Read access, Antigravity CLI authentication, and the official CLI process itself are separate boundaries. A working directory selects where commands start; it does **not** confine file or network access. For actual command isolation, enable and verify the Antigravity terminal sandbox on the host. Hermes approval and OS sandboxing are distinct controls.

The plugin launches a long-running local `agy acp` child process and uses a local loopback MCP endpoint in its default tool mode. The official CLI may contact Google services. This repository does not redistribute Google's binary, read or store its tokens, or provide Google login credentials. Optional session state and traces are stored locally by the adapter; tracing is off by default. Review Google's terms before using a personal subscription through third-party software.

## Validation

```bash
hermes plugins validate . --install-deps
python3 -m unittest -v test_native_approval.py
python3 -m unittest -v test_native_agent_boundary.py test_workspace_permissions.py
```

The native approval path was exercised on Ubuntu 24.04 in a Hermes group with one-time approval, denial, file write, and conversation resume. Portability across other Hermes versions and operating systems is not yet established for this fork.

## License and origin

MIT. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). This fork contains substantial code from the upstream project; original author attribution is retained.
