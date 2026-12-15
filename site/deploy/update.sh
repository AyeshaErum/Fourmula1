#!/usr/bin/env bash
# Update the site to the newest version on GitHub. Teams, uploads and scores are kept.
set -euo pipefail
APP=/opt/sdl-filter-challenge
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
git -C "$APP" pull -q
"$APP/.venv/bin/pip" -q install -r "$APP/requirements-leaderboard.txt" starlette uvicorn
systemctl restart sdl-filter-site
sleep 8
systemctl is-active sdl-filter-site
