#!/usr/bin/env bash
# Install the SDL Filter Challenge site on an Ubuntu server (the Azure VM), next to what already runs there.
#
#   sudo DOMAIN=filters.aiscia.com ADMIN_PASSWORD='a long password' bash site/deploy/install.sh /path/to/SDL_Filter_Challenge_leaderboard_photos.zip
#
# Safe to run again (it updates). It does not touch your other sites. Afterwards: DNS and HTTPS (printed at the end).
set -euo pipefail
PHOTOS_ZIP="${1:?give the path of SDL_Filter_Challenge_leaderboard_photos.zip}"
DOMAIN="${DOMAIN:?set DOMAIN, e.g. DOMAIN=filters.aiscia.com}"
APP=/opt/sdl-filter-challenge
STATE=/var/lib/sdl-filter-site
PORT="${PORT:-8960}"
REPO="${REPO:-https://github.com/souhilsid/SDL-Filter-Challenge}"
NGINX="${NGINX:-1}"
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }

echo "== packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq bubblewrap python3-venv python3-pip git unzip >/dev/null
[ "$NGINX" = 1 ] && apt-get install -y -qq nginx >/dev/null

echo "== user and folders"
id filtersite >/dev/null 2>&1 || useradd --system --home "$STATE" --shell /usr/sbin/nologin filtersite
mkdir -p "$STATE"
if [ -d "$APP/.git" ]; then git -C "$APP" pull -q; else git clone -q "$REPO" "$APP"; fi
rm -rf "$STATE/leaderboard" && unzip -q -o "$PHOTOS_ZIP" -d "$STATE"
[ -f "$STATE/leaderboard/index.json" ] || { echo "the zip has no leaderboard/index.json"; exit 1; }
chown -R filtersite:filtersite "$STATE"; chmod 750 "$STATE"

echo "== Python (this takes a few minutes the first time: PyTorch)"
[ -d "$APP/.venv" ] || python3 -m venv "$APP/.venv"
"$APP/.venv/bin/pip" -q install --upgrade pip
"$APP/.venv/bin/pip" -q install -r "$APP/requirements-leaderboard.txt" starlette uvicorn

echo "== sandbox"
# Ubuntu 23.10+ only lets programs with an AppArmor rule create the namespaces bubblewrap needs.
if ! sudo -u filtersite bwrap --unshare-all --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin true 2>/dev/null; then
  if [ -d /etc/apparmor.d ]; then
    cat > /etc/apparmor.d/bwrap-sdl-filter <<'RULE'
abi <abi/4.0>,
include <tunables/global>
profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,
  include if exists <local/bwrap>
}
RULE
    apparmor_parser -r /etc/apparmor.d/bwrap-sdl-filter
  fi
  sudo -u filtersite bwrap --unshare-all --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin true \
    || { echo "bubblewrap still cannot create a sandbox for the user filtersite: stop here"; exit 1; }
fi
echo "sandbox ok"

echo "== settings"
if [ ! -f /etc/sdl-filter-site.env ]; then
  : "${ADMIN_PASSWORD:?set ADMIN_PASSWORD the first time (10+ characters)}"
  umask 077
  cat > /etc/sdl-filter-site.env <<ENV
FILTER_SITE_ADMIN_PASSWORD=$ADMIN_PASSWORD
FILTER_SITE_STATE=$STATE
PORT=$PORT
ENV
fi

echo "== service"
cat > /etc/systemd/system/sdl-filter-site.service <<UNIT
[Unit]
Description=SDL Filter Challenge site (uploads and leaderboard)
After=network-online.target

[Service]
User=filtersite
Group=filtersite
WorkingDirectory=$APP
EnvironmentFile=/etc/sdl-filter-site.env
ExecStart=$APP/.venv/bin/python $APP/site/server.py
Restart=always
RestartSec=3
# the site itself is kept away from the rest of the server; uploaded code is in a further sandbox (bubblewrap)
ProtectSystem=full
ProtectHome=yes
PrivateTmp=yes
ReadWritePaths=$STATE
MemoryMax=12G

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable -q sdl-filter-site
systemctl restart sdl-filter-site
sleep 8
systemctl is-active --quiet sdl-filter-site || { journalctl -u sdl-filter-site -n 30 --no-pager; exit 1; }
curl -fsS "http://127.0.0.1:$PORT/api/config" >/dev/null && echo "site running on 127.0.0.1:$PORT"

if [ "$NGINX" = 1 ]; then
  echo "== nginx ($DOMAIN)"
  cat > /etc/nginx/sites-available/sdl-filter-challenge <<SITE
server {
    listen 80;
    server_name $DOMAIN;
    client_max_body_size 60m;          # filters with a model: up to 50 MB

    location / {
        proxy_pass http://127.0.0.1:$PORT;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 300s;
    }
}
SITE
  ln -sf /etc/nginx/sites-available/sdl-filter-challenge /etc/nginx/sites-enabled/sdl-filter-challenge
  nginx -t && systemctl reload nginx
fi

cat <<DONE

Installed. Still to do:
 1. DNS: an A record for $DOMAIN pointing at this server's public IP (where your other sites point).
 2. HTTPS:  sudo certbot --nginx -d $DOMAIN        (as for your other sites)
 3. Open https://$DOMAIN, sign in as team "admin" with your admin password.
Update later:  sudo bash $APP/site/deploy/update.sh
Logs:          sudo journalctl -u sdl-filter-site -f
DONE
