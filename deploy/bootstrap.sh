#!/usr/bin/env bash
# Set up the steatosis app on a fresh Debian/Ubuntu server. Run as root:
#
#   bash bootstrap.sh steatosis.mashai.org
#
# Safe to run twice: it skips what is already there. It does not touch DNS and
# it does not start Caddy on a name that does not resolve yet.
set -euo pipefail

HOSTNAME="${1:?give the host name, e.g. steatosis.mashai.org}"
REPO=https://github.com/DavidGeorge25/LiverSteatosisCNN.git
ROOT=/srv/mashai
APP=$ROOT/steatosis

say() { printf '\n== %s\n' "$*"; }

say "user and folders"
id -u mashai >/dev/null 2>&1 || adduser --system --group --home "$ROOT" --shell /usr/sbin/nologin mashai
mkdir -p "$APP/data" "$ROOT/landing"
chown -R mashai:mashai "$ROOT"

say "system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git python3-venv python3-dev build-essential \
    libopenslide0 libgl1 libglib2.0-0 curl ca-certificates

# The proxy. If something already holds 80/443, that box is serving somebody
# else's live site: leave it alone and join it instead of installing Caddy.
PROXY=caddy
if ss -lnt 2>/dev/null | grep -qE ':(80|443) ' && ! command -v caddy >/dev/null; then
  PROXY=existing
  say "a web server already holds 80/443 -- not installing caddy"
  ss -lntp 2>/dev/null | grep -E ':(80|443) ' | sed 's/^/    /'
elif ! command -v caddy >/dev/null; then
  say "caddy"
  apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key \
    | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt \
    | tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
  apt-get update -qq && apt-get install -y -qq caddy
fi

say "code"
if [ -d "$APP/Liver/.git" ]; then
  sudo -u mashai git -C "$APP/Liver" fetch --quiet origin
  sudo -u mashai git -C "$APP/Liver" checkout --quiet ballooning-study-9-batches
  sudo -u mashai git -C "$APP/Liver" pull --quiet --ff-only
else
  sudo -u mashai git clone --quiet --branch ballooning-study-9-batches "$REPO" "$APP/Liver"
fi

say "model weights"
WEIGHTS="$APP/Liver/models/steatosis_final/best.keras"
if [ ! -f "$WEIGHTS" ]; then
  cat <<MISSING
The weights are not here, and the app will not start without them. They are 89 MB
and are not in git. From a machine that has them:

  rsync -av --rsync-path="sudo -u mashai rsync" \\
      models/steatosis_final/ root@THIS-SERVER:$APP/Liver/models/steatosis_final/

Then run this script again. Everything up to here is done and will be skipped.
MISSING
  exit 1
fi
chown -R mashai:mashai "$APP/Liver/models"

say "python environment (this is the slow part: tensorflow is ~600 MB)"
[ -d "$APP/venv" ] || sudo -u mashai python3 -m venv "$APP/venv"
sudo -u mashai "$APP/venv/bin/pip" install --quiet --upgrade pip
sudo -u mashai "$APP/venv/bin/pip" install --quiet -r "$APP/Liver/requirements.txt"

say "first password"
if [ ! -f "$APP/auth.json" ]; then
  PW=$(python3 -c "import secrets,string; a=string.ascii_letters+string.digits; print(''.join(secrets.choice(a) for _ in range(20)))")
  sudo -u mashai "$APP/venv/bin/python" -c "
import sys; sys.path.insert(0, '$APP/Liver')
from mashpath.webapp import auth
auth.set_password('$APP/auth.json', 'mashai', '''$PW''')"
  umask 077; printf 'user: mashai\npassword: %s\n\nChange it with:\n  sudo -u mashai %s/venv/bin/python -m mashpath.webapp.auth %s/auth.json mashai\n' \
      "$PW" "$APP" "$APP" > /root/mashai-first-password.txt
  chmod 600 /root/mashai-first-password.txt
  unset PW
  echo "written to /root/mashai-first-password.txt (root only) -- read it, then change it"
else
  echo "auth.json already there, leaving the password alone"
fi

say "service"
sed "s/steatosis\.mashai\.org/$HOSTNAME/" "$APP/Liver/deploy/mashai-steatosis.service" \
    > /etc/systemd/system/mashai-steatosis.service
systemctl daemon-reload
systemctl enable --now mashai-steatosis

if [ "$PROXY" = caddy ]; then
  say "landing page"
  cp -r "$APP/Liver/deploy/landing/." "$ROOT/landing/"
  chown -R mashai:mashai "$ROOT/landing"
fi

say "waiting for the app"
for i in $(seq 1 60); do
  if curl -fsS -m 3 http://127.0.0.1:8081/api/session >/dev/null 2>&1; then
    echo "app is answering on 127.0.0.1:8081"; break
  fi
  [ "$i" = 60 ] && { echo "the app did not come up:"; journalctl -u mashai-steatosis -n 40 --no-pager; exit 1; }
  sleep 2
done

say "done"
cat <<'NEXT'
The app is running on 127.0.0.1:8081 and nothing is open to the internet yet.

Still to do, in this order:
  1. Point the DNS A records at this server.
  2. Once they resolve, put the proxy in front. On a box that already runs
     nginx, add a site rather than installing anything:
       ln -s /srv/mashai/steatosis/Liver/deploy/nginx-steatosis.conf \
             /etc/nginx/sites-available/steatosis
       ln -s /etc/nginx/sites-available/steatosis /etc/nginx/sites-enabled/
       nginx -t && systemctl reload nginx
       certbot --nginx -d steatosis.mashai.org
     On an empty box, use deploy/Caddyfile instead.
Nothing else. The weights are already in place or this script would have stopped.
NEXT
