# This machine

An instabox sandbox: a Linux VM (Firecracker) in the cloud, not your laptop.
Written by instabox at 2026-12-22T14:26:02Z; rewritten for every new machine and at every start from stopped.

| | |
| --- | --- |
| Machine ID | `m_agrj4jiruh5c7djbjxoeultiz4` |
| Created | 2026-12-22T14:25:59Z |
| Name | et-f1db00dbe3ba896737bd6899 |
| Template | agent-browser@2026-12-17.t48ed459b |
| Size | 4 vCPU, 8192 MiB memory, 16 GiB root disk, 20 GiB /data |

## Facts

- User `user`, passwordless `sudo`. Home is /data/home; persistent work directory: /data/workspace.
- Both disks, the root disk and /data, are this machine's own and survive a stop.
  A stop ends every process; a suspend keeps memory and processes; a snapshot saves the root disk, and /data unless it is root-only.
- Outbound internet works. No port is reachable from the internet: people reach the
  machine through instabox (SSH, exec, the dashboard's Terminal and Computer tabs).

## How to use it

People, from their own computer:

- Dashboard: this machine's Terminal tab is a shell; its Computer tab shows the desktop.
- CLI: `instabox ssh m_agrj4jiruh5c7djbjxoeultiz4` for a shell (or VS Code / Cursor through `instabox ssh-config m_agrj4jiruh5c7djbjxoeultiz4`),
  `instabox exec m_agrj4jiruh5c7djbjxoeultiz4 -- <cmd>` to run one command, `instabox files m_agrj4jiruh5c7djbjxoeultiz4 [PATH]` to browse files.

Agents running on this machine:

This is reference, not a to-do list. Nothing below has to be checked, run or asked
for unless a task needs it.

- An agent on this machine is already inside it: its shell commands execute here
  directly, with no `instabox ssh` or `exec` in between. Persistent work directory: /data/workspace.
- Keep instabox's way in working: SSH, exec and the Terminal and Computer tabs log in as `user`
  with a key sshd reads from /etc/instabox. Loosening permissions on `/`, `/etc`, `/etc/ssh`,
  `/etc/instabox` or `/usr` (`chmod -R 775`, `chmod 777`, `chown -R`), renaming, deleting or
  renumbering `user`, or editing /etc/ssh makes sshd refuse that key and locks everyone out,
  the person included. For npm `EACCES` on a global install, `npm config set prefix ~/.npm-global`
  avoids touching /usr/local.
- Sign-ins: this machine may already be signed in to git, gh, clouds or agents (from
  before a stop, or copied from a snapshot's source). When a task needs one, it may
  already work (`gh auth status`, `git config --get user.email`).
- Public ports, when configured: `instabox-port publish 3000` gives a running HTTP service
  a public URL that stays until unpublished; `instabox-port serve ./report` serves a directory.
  With `--private` only the printed link (its `_token`) opens the URL; the link is printed
  once (`--private --rotate-token` prints a new one). URLs answer only while this sandbox runs.
  `instabox-port list` and `instabox-port unpublish <port>` manage them, as does its Ports
  tab in the dashboard.
- A browser people can watch: while the desktop runs (the Computer tab starts it), browsers that
  Playwright or Puppeteer launch from a new shell show on it, headed on `DISPLAY=:1`, even when
  asked for headless (`INSTABOX_HEADLESS=1` keeps them headless); `DISPLAY=:1 chromium &` opens one there too.
  The computer-use MCP (`instabox-computer-use`) drives the same desktop.
- The `instabox` MCP (Claude Code, Codex, OpenCode) answers how to work on this machine and, with a
  scoped API key in `INSTABOX_API_KEY`, lists, creates, starts, stops and runs commands on
  the person's other sandboxes.

## Found on this machine

- `git` (/usr/bin/git)
- `gh` (/usr/bin/gh)
- `curl` (/usr/bin/curl)
- `jq` (/usr/bin/jq)
- `rg` (/usr/bin/rg)
- `node` (/usr/local/bin/node)
- `npm` (/usr/local/bin/npm)
- `pnpm` (/usr/local/bin/pnpm)
- `yarn` (/usr/local/bin/yarn)
- `bun` (/usr/local/bin/bun)
- `python3` (/usr/bin/python3)
- `uv` (/usr/local/bin/uv)
- `go` (/usr/local/bin/go)
- `cargo` (/usr/local/bin/cargo)
- `java` (/usr/bin/java)
- `javac` (/usr/bin/javac)
- `zip` (/usr/bin/zip)
- `docker` (/usr/bin/docker)
- `claude` (/usr/local/bin/claude)
- `codex` (/usr/local/bin/codex)
- `opencode` (/usr/local/bin/opencode)
- `chromium` (/usr/bin/chromium)
- `docker compose`

Desktop: installed. The Computer tab of the dashboard starts it (display :1, Xvnc on 127.0.0.1:5901).
