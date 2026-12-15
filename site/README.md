# The challenge site (for the organisers)

Teams sign up (team name, members, password), upload their filter, and see a live leaderboard. You sign in as
**admin** to see every team and download all filters for the final test on the robot.

## How a filter is scored
`server.py` scores each upload with the repository's `scoring.py` on the photos in `site/state/leaderboard/`: frames the
teams do not have, each with new light and planted anomalies (secret seed in `site/state/seed.txt`). Each team's best
upload counts. One upload is scored at a time, in about 1 to 3 minutes.

**The team's code runs in a sandbox** (bubblewrap): no network, no access to files, the leaderboard photos or other
teams' filters. It only receives one photo at a time and returns it. Limits: 10 s a photo, 20 minutes in all, 3 GB of
memory. Never run the site on a server without bubblewrap.

## Install (Ubuntu)
```bash
sudo apt install bubblewrap python3-venv
git clone https://github.com/souhilsid/SDL-Filter-Challenge && cd SDL-Filter-Challenge
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt starlette uvicorn
mkdir -p site/state && cp -r /path/to/leaderboard site/state/leaderboard     # the photos kept back, from the organisers
FILTER_SITE_ADMIN_PASSWORD='a long password' .venv/bin/python site/server.py
```
It listens on 127.0.0.1:8960. Put it behind your web server (HTTPS) and keep it running with your service manager.

| Setting | Meaning |
|---|---|
| `FILTER_SITE_ADMIN_PASSWORD` | required, 10+ characters: sign in as team name `admin` |
| `FILTER_SITE_SIGNUP_CODE` | optional: teams need this code to sign up |
| `FILTER_SITE_PER_HOUR`, `FILTER_SITE_PER_DAY` | uploads per team (default 3 and 12) |
| `PORT` | default 8960 |

`site/state/` holds the database, the uploaded filters, the secret seed and the leaderboard photos: back it up, never
publish it. To try the site on your own computer without bubblewrap: `FILTER_SITE_SANDBOX=none FILTER_SITE_UNSAFE_LOCAL=1`
(only with your own filters).
