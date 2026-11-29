#!/usr/bin/env bash
# Rewrite the author/committer of every commit in this repository.
# Run ONCE, before the first push, on a fresh clone:
#   tools/repo/set_git_author.sh "Your Name" "you@example.com"
# Tip: use your GitHub "noreply" address (Settings -> Emails) to keep your email private.
set -euo pipefail
NAME="${1:?usage: $0 \"Full Name\" email@example.com}"
EMAIL="${2:?usage: $0 \"Full Name\" email@example.com}"

cd "$(git rev-parse --show-toplevel)"
git config user.name "$NAME"
git config user.email "$EMAIL"

export FILTER_BRANCH_SQUELCH_WARNING=1
git filter-branch -f --env-filter "
export GIT_AUTHOR_NAME=\"$NAME\"
export GIT_AUTHOR_EMAIL=\"$EMAIL\"
export GIT_COMMITTER_NAME=\"$NAME\"
export GIT_COMMITTER_EMAIL=\"$EMAIL\"
" --tag-name-filter cat -- --all

# also update the maintainer placeholder in the ROS package manifests
sed -i "s|<maintainer email=\"[^\"]*\">[^<]*</maintainer>|<maintainer email=\"$EMAIL\">$NAME</maintainer>|" ros2_ws/src/*/package.xml
rm -rf .git/refs/original
echo "Done. Review package.xml changes with 'git diff' and commit them."
git log --format='%h %an <%ae> %s' | head
