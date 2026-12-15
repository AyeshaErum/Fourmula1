# The data

All photos are the lab's original phone-camera frames (DroidCam, 1280 x 720, JPEG), not re-encoded. `index.json`
describes every photo.

## Six photo sets

| Set | Photos | What |
|---|---|---|
| `production_green` | 75 | 28 Oct. Reference plate (target recipe in 10 wells), then 24 trials chosen by CEID |
| `production_orange` | 69 | 29 Oct. Reference plate (5 wells), 21 trials, and a photo of the whole finished plate |
| `production_blue` | 75 | 29 Oct. Reference plate (4 wells), 16 trials; plate emptied and washed; 8 more trials in reused wells |
| `stability_green` | 72 | 7 to 9 Dec. 24 wells of one paint, one photo every 20 minutes over 24 hours, lamp off |
| `stability_orange` | 72 | 10 to 11 Dec. The same with orange |
| `stability_blue` | 72 | 9 to 10 Dec. The same with blue; the camera was moved twice |

Production photos: frames 01, 05 and 10 of each capture (ten frames taken over a few seconds). The other frames, and
one photo an hour of the 24-hour recordings, are kept back for the leaderboard.

## index.json

```
plastic_rgb           how the white plate plastic looks in good light
sets                  each set: kind, colour, target recipe (production), notes
liquids               "green:trial-12": {"recipe": [R, Y, B, W] in units of 10 parts, "is_target_recipe": true, ...}
photos[]              file, set, id (one id per capture), time (UTC), wells (centres), radius,
                      liquids: {"B6": "green:trial-12", ...} what is in each well at that moment (empty wells are left out),
                      anomalies: wells spoiled in this frame (found by comparing the frames of one capture)
```

A recipe `[0, 5, 2, 3]` means 0 parts red, 5 yellow, 2 blue, 3 white (water). Two wells with the same recipe were
pipetted separately, so they can differ a little for real.

## What we know about it (please read)

- **The core problem is in all three runs.** CEID made the exact target recipe (green trial 12, orange trial 14, blue trial 24),
  and the camera read it 3.5 to 7 ΔE00 away from the reference wells.
- **Light changes.** Between the reference photo and the production photos the white plastic itself moved by 4.4 ΔE00
  (green) and 3.9 (orange): the room light changed. Balancing on the plastic (the starter filter) removes part of the error.
- **Reference wells are not identical.** Wells of one recipe in one photo differ by about 1 to 2.5 ΔE00 (pipetting,
  position on the plate). That is the floor for Match.
- **Fresh paint changes.** A well gets lighter in the hour after mixing (about 1 ΔE00 after 4 minutes, 3 after 30, 7 after
  an hour): the pigment settles. That is real, so production photos count as "same liquid" for 10 minutes only.
- **Orange is near the camera's limit.** The red channel is at or near 255, so very different orange recipes can look alike.
- **Blue trial 24** was made in a washed, reused well: part of its difference may be real dilution.
- **Real anomalies:** in blue trial 6 a hand covers the plate in frames 01 to 04. The "using droidcam.app" text
  crosses row C or row A/B. Every well has small reflections of the lamp.
- **24-hour recordings:** the orange paint visibly settles after about 8 hours (pale patches), so only its first 8 hours
  count. The blue camera was moved at frames 20 and 99 (new grid): same liquids, new view. Green paused overnight.
- Camera RGB is treated as sRGB. It is not a calibrated colour measurement.

## Where it comes from

`tools/build_dataset.py` builds this folder from the lab's original archives (three production runs, three 24-hour
recordings, October and December 2026).
