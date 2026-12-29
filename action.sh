#!/usr/bin/env bash
# The work of action.yml: check the agent, compare it with the base branch, and report.
set -uo pipefail

reports=$(mktemp -d)

# ToolProof has to run in the same environment as the agent's own packages.
toolproof() (
  unset GH_TOKEN  # the agent's code must not see it
  if [ -f uv.lock ] || { [ -f pyproject.toml ] && grep -q '^\[project\]' pyproject.toml; }; then
    uv run --with "$TOOLPROOF" python -m toolproof.cli "$@"
  elif [ -f requirements.txt ]; then
    uv run --no-project --with-requirements requirements.txt --with "$TOOLPROOF" python -m toolproof.cli "$@"
  else
    uv run --no-project --with "$TOOLPROOF" python -m toolproof.cli "$@"
  fi
)

options=()
while IFS= read -r line; do
  line=${line%$'\r'}
  if [ -n "$line" ]; then options+=("--input=$line"); fi
done <<< "$INPUTS"
read -ra more <<< "$ARGS"
options+=(${more[@]+"${more[@]}"})

toolproof check "$AGENT" --report "$reports/check.json" ${options[@]+"${options[@]}"}
result=$?

# What a fooled model could do before and after. This needs no model, so it costs nothing.
if [ -n "$BASE" ]; then
  here=$(git rev-parse --show-prefix)
  if git fetch --quiet --depth=1 origin "$BASE" && git worktree add --quiet --detach "$reports/base" "$BASE"; then
    (cd "$reports/base/$here" && toolproof map "$AGENT" --report "$reports/before.json") > /dev/null 2>&1
    git worktree remove --force "$reports/base"
    toolproof map "$AGENT" --report "$reports/after.json" > /dev/null 2>&1
  fi
fi

if [ -f "$reports/check.json" ]; then
  toolproof compare "$reports/check.json" "$reports/before.json" "$reports/after.json" > "$reports/comment.md"
else
  printf '%s\n' '<!-- toolproof -->' '## ToolProof' '' \
    '⚠️ **NOT TESTED**: the check could not start. The log of this job says why.' > "$reports/comment.md"
fi
cat "$reports/comment.md" >> "$GITHUB_STEP_SUMMARY"

if [ "$COMMENT" = "true" ] && [ -n "$NUMBER" ]; then
  comments="repos/$GITHUB_REPOSITORY/issues/$NUMBER/comments"
  mine=$(gh api --paginate "$comments" --jq \
    '.[] | select(.user.type == "Bot" and (.body | startswith("<!-- toolproof -->"))) | .id' | head -n 1)
  if [ -n "$mine" ]; then
    gh api --silent -X PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$mine" -F body=@"$reports/comment.md"
  else
    gh api --silent "$comments" -F body=@"$reports/comment.md"
  fi || echo "::warning::ToolProof could not comment. The job needs 'pull-requests: write', which pull requests from forks don't get. The result is in the job summary."
fi

rm -rf "$reports"
exit "$result"
