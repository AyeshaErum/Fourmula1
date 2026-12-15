# The challenge site (for the organisers)

Teams sign up (team name, members, password), upload their filter, and see a live leaderboard. You sign in as
**admin** to see every team and download all filters for the final test on the robot.

## How a filter is scored
`server.py` scores each upload with the repository's `scoring.py` on the photos in `site/state/leaderboard/`: frames the
teams do not have, each with new light and planted anomalies (secret seed in `site/state/seed.txt`). Each team's best
upload counts. One upload is scored at a time, in about 1 to 3 minutes.

**The team's code runs in a sandbox** (bubblewrap): no network, no access to files, the leaderboard photos or other
teams' filters. It only receives one photo at a time and returns it. Limits: 10 s a photo, 25 minutes in all, 8 GB of
address space, 3 minutes to start (PyTorch is slow to import). Uploads: a .py file (300 KB) or a .zip with filter.py and
model files (50 MB). Never run the site on a server without bubblewrap.

## Install on the Azure server (Ubuntu)
Copy `SDL_Filter_Challenge_leaderboard_photos.zip` to the server (it is not on GitHub), then:
```bash
git clone https://github.com/souhilsid/SDL-Filter-Challenge && cd SDL-Filter-Challenge
sudo DOMAIN=filters.aiscia.com ADMIN_PASSWORD='a long password' bash site/deploy/install.sh ~/SDL_Filter_Challenge_leaderboard_photos.zip
```
The script installs bubblewrap, nginx, Python with PyTorch and ONNX Runtime; creates the user `filtersite`, the service
`sdl-filter-site` (restarts by itself, also after a reboot) and an nginx site for your address. It does not touch your
other sites. Then:
1. **DNS:** an A record for the new address pointing at the server's public IP (the same IP as your other sites).
2. **HTTPS:** `sudo certbot --nginx -d filters.aiscia.com`, as for your other sites. Ports 80 and 443 are already open.
3. Open the address and sign in as team `admin` with your admin password.

Update later with `sudo bash /opt/sdl-filter-challenge/site/deploy/update.sh` (teams and scores are kept).
Logs: `sudo journalctl -u sdl-filter-site -f`. Data: `/var/lib/sdl-filter-site/` (back it up; never publish it).

On Ubuntu 23.10 or newer, bubblewrap needs an AppArmor rule to make sandboxes; the install script adds it when needed.
The site checks the sandbox when it starts and refuses to start without it.

Settings live in `/etc/sdl-filter-site.env`; restart the service after a change:

| Setting | Meaning |
|---|---|
| `FILTER_SITE_ADMIN_PASSWORD` | required, 10+ characters: sign in as team name `admin` |
| `FILTER_SITE_SIGNUP_CODE` | optional: teams need this code to sign up |
| `FILTER_SITE_PER_HOUR`, `FILTER_SITE_PER_DAY` | uploads per team (default 3 and 12) |
| `PORT` | default 8960 |

`site/state/` (on the server: `/var/lib/sdl-filter-site/`) holds the database, the uploaded filters, the secret seed and
the leaderboard photos: back it up, never publish it. To try the site on your own computer without bubblewrap: `FILTER_SITE_SANDBOX=none FILTER_SITE_UNSAFE_LOCAL=1`
(only with your own filters).
