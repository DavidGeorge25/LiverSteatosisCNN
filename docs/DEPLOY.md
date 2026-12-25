# Putting the app on mashai.org

The app was written to run on one laptop, where whoever is at the keyboard is
the owner and no sign-in is needed. A server anyone can reach is not that, so
two things changed:

- `--auth FILE` turns on a sign-in. Without it the server refuses to start on
  anything but 127.0.0.1, so it cannot be put on the open internet by accident.
- `--allow-host NAME` adds the host name it answers to. Anything else gets a 403.

It still listens on 127.0.0.1. A reverse proxy sits in front, holds the
certificate, and passes requests through. Nothing else is open.

**Check what is already on the server before installing anything.** A shared box
may already run a web server with its own certificates and live sites, and Caddy
would fight it for ports 80 and 443. Where something already holds those ports,
add a site to it instead — `deploy/nginx-steatosis.conf` is that site for nginx.
`deploy/Caddyfile` is for a server of our own. `bootstrap.sh` works out which
case it is and leaves a running web server alone.

```
ss -lntp | grep -E ':(80|443) '      # who holds the ports
ls /etc/nginx/sites-enabled/         # what is already served
```

Give every name that resolves to the server a block of its own, even the ones
with nothing behind them yet. A name with no block falls through to whatever
nginx treats as the default site, which on a shared box is somebody else's
app. `deploy/nginx-mashai.conf` keeps the domain and the two apps that do not
exist yet on our own landing page.

## Before anything else: change both passwords

The server password and the Namecheap password came by email in plain text and
have been read by at least four people. Change both, and keep the new ones in a
password manager rather than a message:

- Namecheap: sign in, Profile → Security, change the password and switch on
  two-factor. The domain is the one thing that cannot be rebuilt from a backup.
  The confirmation address on the account is the lab gmail, so whoever reads
  that mailbox can reset it; that is worth knowing.
- The server: `passwd` over SSH, then turn off password logins entirely once a
  key works (`PasswordAuthentication no` in `/etc/ssh/sshd_config`).

The password the server shipped with is six digits. A scanner would find it
within hours of the host being reachable, so change it before the DNS points
anywhere.

## DNS

At Namecheap, Domain List → mashai.org → Advanced DNS. Five A records, all
pointing at the server:

| Host | Type | Value |
|---|---|---|
| `@` | A | the server's address |
| `www` | A | the server's address |
| `steatosis` | A | the server's address |
| `inflammation` | A | the server's address |
| `ballooning` | A | the server's address |

**This repository is public.** The address, the user names and the passwords
are in Dr. Wang's email of 14 December 2026 and in the lab's password manager.
Do not put them in a file here, and do not paste them into an issue.

A subdomain each, rather than `mashai.org/steatosis`. The app serves its own
pages from `/`, so a path prefix would need every URL inside it rewritten; a
subdomain needs nothing. `mashai.org` itself is a plain page listing the three.

Give it an hour before expecting the certificates to work.

## Folder layout on the server

```
/srv/mashai/
├── landing/                 the page at mashai.org
├── steatosis/
│   ├── Liver/               this repository
│   ├── venv/
│   ├── models/              weights, copied from Fir
│   ├── data/                uploads, results, the database
│   └── auth.json            who may sign in
├── inflammation/            same shape, when there is a model for it
└── ballooning/
```

## Setting it up

`deploy/bootstrap.sh` does all of this in one go and can be run twice without
harm. As root on the server:

```
curl -fsSL https://raw.githubusercontent.com/DavidGeorge25/LiverSteatosisCNN/ballooning-study-9-batches/deploy/bootstrap.sh -o bootstrap.sh
less bootstrap.sh          # read it before running it
bash bootstrap.sh steatosis.mashai.org
```

It stops with instructions if the model weights are not there yet — they are
89 MB, they are not in git, and the app will not start without them. It also
makes a random 20-character password for the app and writes it to
`/root/mashai-first-password.txt`, readable only by root.

The rest of this section is what the script does, for when something goes wrong.


Run these on the server as a user with sudo. One app first; the other two are
the same with different ports.

```
sudo adduser --system --group --home /srv/mashai mashai
sudo apt update && sudo apt install -y python3-venv python3-dev build-essential \
    libopenslide0 libgl1 libglib2.0-0 caddy
sudo -u mashai mkdir -p /srv/mashai/steatosis/data
cd /srv/mashai/steatosis
sudo -u mashai git clone https://github.com/DavidGeorge25/LiverSteatosisCNN.git Liver
sudo -u mashai python3 -m venv venv
sudo -u mashai venv/bin/pip install -r Liver/requirements.txt
```

`libopenslide0` is the native library behind `openslide-python`; without it the
import fails at startup. TensorFlow pulls in about 600 MB, so watch the disk —
there are 40 GB in total and slides are large.

Copy the weights and the model list across (from a machine that has them):

```
rsync -av models/steatosis_final/ mashai@SERVER:/srv/mashai/steatosis/models/steatosis_final/
```

Set the sign-in password. It is never stored, only a scrypt hash of it:

```
sudo -u mashai venv/bin/python -m mashpath.webapp.auth \
    /srv/mashai/steatosis/auth.json mashai
```

Then the service and the proxy:

```
sudo cp Liver/deploy/mashai-steatosis.service /etc/systemd/system/
sudo cp Liver/deploy/Caddyfile /etc/caddy/Caddyfile
sudo cp -r Liver/deploy/landing /srv/mashai/landing
sudo systemctl daemon-reload
sudo systemctl enable --now mashai-steatosis
sudo systemctl reload caddy
```

Check it:

```
curl -s https://steatosis.mashai.org/api/session       # {"signin": true, "user": null}
journalctl -u mashai-steatosis -f
```

## What to expect once it is up

- **A slide takes about ten minutes.** Measured on the lab server: 144 fields
  in 61 seconds, 0.42 s a field, so a 1,485-field slide is around ten minutes.
  Fields sent one at a time look worse, 1.16 s against 0.25 s on an M4, because
  each pays the start-up cost alone. The measurements themselves are identical
  to six decimal places. Analysis runs in a queue and not during the
  request, so nothing is waiting on an HTTP connection; the proxy timeouts are
  for the upload of a large slide.
- **Uploads are large.** Caddy is set to accept 8 GB and to wait 30 minutes.
- **One password for everybody** is what this is. It says who signed in, not
  who did what — the reviewer name on a report is still typed by hand. If the
  lab needs real per-person accounts, that is a different piece of work.
- **Back up `data/`.** It holds the database, the uploads and every signed
  report. Nothing else on the box matters; all of it can be rebuilt.

## What is deliberately not here

No patient data, and no claim of clinical use. The pages say research use only
in both places a reader will look. If human slides ever go on this server, the
sign-in above is not enough on its own and it needs a conversation with whoever
handles research data at McMaster first.
