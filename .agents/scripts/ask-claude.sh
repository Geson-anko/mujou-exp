#!/usr/bin/env bash
# Ask Claude Code (Anthropic CLI) a question from Antigravity (Gemini), read-only.
#
# Usage:
#   ask-claude.sh [-r SESSION_ID] [-e EFFORT] [PROMPT...]
#   echo "PROMPT" | ask-claude.sh [-r SESSION_ID] [-e EFFORT]
#
#   -r SESSION_ID  continue an earlier discussion (the id printed on the last line)
#   -e EFFORT      reasoning effort (low|medium|high|xhigh|max); default: claude config
#
# Env: CLAUDE_MODEL (default opus).
# Prints Claude's final answer, then a last line "claude-session: <id>".
# Claude runs read-only (Read/Grep/Glob only) at the git toplevel of the current directory.
set -euo pipefail

model="${CLAUDE_MODEL:-opus}"
session=""
effort=""
while getopts "r:e:h" opt; do
  case "$opt" in
    r) session="$OPTARG" ;;
    e) effort="$OPTARG" ;;
    h) sed -n '2,13p' "$0"; exit 0 ;;
    *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))

command -v claude >/dev/null || { echo "ask-claude: claude CLI not found" >&2; exit 127; }

if [ $# -gt 0 ]; then
  question="$*"
elif [ ! -t 0 ]; then
  question="$(cat)"
else
  echo "ask-claude: no prompt (pass it as arguments or on stdin)" >&2
  exit 2
fi
[ -n "$question" ] || { echo "ask-claude: empty prompt" >&2; exit 2; }

root="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

opts=(
  -p
  --output-format json
  --model "$model"
  --permission-mode dontAsk
  --allowedTools "Read,Grep,Glob"
  --disallowedTools "Edit,Write,NotebookEdit,Bash"
)
[ -n "$effort" ] && opts+=(--effort "$effort")

if [ -z "$session" ]; then
  # First turn: tell Claude who is asking and how to answer.
  cat >"$work/prompt.md" <<EOF
You are being consulted by Gemini (Google Antigravity), another AI agent working in this
repository (${root}). Act as a peer reviewer and discussion partner.

- Read AGENTS.md first; it holds the project's conventions. Read any files you
  need, but do not modify anything (read-only consultation).
- Think independently. If Gemini's premise, hypothesis or reading of results
  looks wrong, say so plainly and explain why. Do not just agree.
- Ground claims in the code, theory or numbers; say what you are unsure of and
  what experiment or check would settle it.
- Answer in Japanese (keep code, identifiers and paths as-is). Be concise.

--- Question from Gemini ---
${question}
EOF
else
  opts+=(--resume "$session")
  printf '%s\n' "$question" >"$work/prompt.md"
fi

(cd "$root" && claude "${opts[@]}" <"$work/prompt.md") \
  >"$work/response.json" 2>"$work/stderr.log" || {
  echo "ask-claude: claude exec failed" >&2
  tail -20 "$work/stderr.log" >&2
  exit 1
}

python3 - "$work/response.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)

if data.get("is_error"):
    print(data.get("result", "ask-claude: error response"), file=sys.stderr)
    sys.exit(1)

result = data.get("result", "")
session_id = data.get("session_id", "")
print(result)
print()
print(f"claude-session: {session_id}")
PY
