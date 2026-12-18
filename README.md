# RAINBOT colour filter (team Fourmula1): leaderboard 1.55

**Run it:**

```bash
git clone https://github.com/AyeshaErum/Unstoppable
cd Unstoppable
pip install -r requirements.txt
python evaluate.py submission.zip --hard     # scores our filter (filter.py + flags_model.npz)
```

**How it works (3 steps, `MODE = "hue"`, the default in `filter.py`):**
1. **White balance:** scale R, G and B so the plate's white plastic reads `[226, 222, 216]`. The camera sees paint
   colour × light colour, and the plastic tells us the light.
2. **Flags:** a small tree model marks wells that look uneven (glare, a hand, a shadow, a pipette tip). It never looks at
   the well's colour, so new paints are not taken for anomalies. F1 0.97 on the leaderboard.
3. **One colour per well:** lightness is fixed and the exact hue is kept. Light, camera gamma and settling paint move
   R, G and B together, which changes lightness but barely moves hue, and hue is what tells recipes apart.

**Deliverables:** the video, slides and a 2-page summary are in [Deliverables/](Deliverables).

Details and results: see [Our filter](#our-filter-filterpy--flags_modelnpz) below. The squeeze and snap sections further
down describe an older mode (leaderboard 0.14) that we do not submit, because it merged near-target recipes into one
colour. In `filter.py`, keep `SQUEEZE = True` (it switches step 3 on); `LIGHTNESS`, `CHROMA` and `SNAP` only apply to
the old `MODE = "snap"`. The original challenge description follows.

---

# SDL Filter Challenge

Build a **universal camera filter** for a self-driving lab. A robot (Opentrons OT-2) mixes red, yellow, blue and white
paint in a 24-well plate, a phone camera photographs the plate, and an optimiser (CEID) chooses the next recipe from the
colour it reads. If the light changes, or a hand passes in front of the camera, the optimiser is fooled.

**The problem, in our own data.** Before each production run we measure the target recipe in a few reference wells.
During production, CEID proposed **exactly the target recipe** in all three runs below, and the camera said it was
3.4 to 7 ΔE00 away from the target when it should have been about 0. In the same runs, wrong recipes scored better.

| Run | Exact target recipe made at | Camera read it as | What changed |
|---|---|---|---|
| Green, 28 Oct | trial 12 (well B6) | 3.6 ΔE00 from the reference | the light: the white plate plastic itself moved 4.4 ΔE00 |
| Orange, 29 Oct | trial 14 (well C2) | 5.0 ΔE00 | the light (plastic moved 3.9) and a red channel near its limit |
| Blue, 29 Oct | trial 24 (well B6) | 3.5 ΔE00 | not the overall light: the well was washed and reused |

**Your task:** a filter that corrects each photo so that the same liquid always reads the same colour (whatever the light,
the time, or where on the plate it is), different liquids stay different, and spoiled wells are recognised.

## What you write

One Python file with one function:

```python
def correct(image, info):
    # image: numpy uint8 array, height x width x 3, RGB (a 1280 x 720 photo of the whole plate)
    # info:  {"wells":   {"A1": [x, y], ..., "D6": [x, y]}   centre of each well, in pixels
    #         "radius":  {"A1": r, ...}                      radius of the circle that is read
    #         "plastic": [226, 222, 216]}                    how the white plate plastic looks in good light
    return image                    # the corrected photo: same shape, uint8
    # or: return image, ["C2"]      # ... and the wells you do not trust (glare, a hand, a shadow, a pipette tip)
```

Upload **one `.py` file**, or **a `.zip`** with `filter.py` and your own files: a trained model, tables (up to 50 MB).
Inside `filter.py`, find your files with `os.path.join(os.path.dirname(__file__), "model.onnx")`.

**What the leaderboard can run** (Python 3.12, Linux, CPU, exact versions in
[requirements-leaderboard.txt](requirements-leaderboard.txt)):

| | |
|---|---|
| Image processing | `numpy`, `scipy`, `opencv-python-headless`, `pillow`, `scikit-image` |
| Machine learning | `torch` (PyTorch, CPU) and `onnxruntime` |
| Limits | 10 s per photo, about 8 GB of memory, no internet, no GPU |

**Other tools:** train with anything, then **export to ONNX**: PyTorch, TensorFlow, Keras, scikit-learn and MATLAB all can.
See [examples/onnx_model](examples/onnx_model) for a complete example (model + filter.py), and test your zip at home with
`python evaluate.py my_filter.zip`. Other languages (MATLAB, C++, R) must be exported to ONNX or wrapped in Python.
Ideas that are not software (a light box, a colour card, camera settings) cannot be scored here: bring them to the final
live test.

This is the same function the live robot platform calls, so a good filter can go straight onto the real camera.

## Start

```bash
git clone https://github.com/souhilsid/SDL-Filter-Challenge
cd SDL-Filter-Challenge
pip install -r requirements.txt                 # or requirements-leaderboard.txt: everything the leaderboard has
python evaluate.py starter_filter.py            # the photos as they are
python evaluate.py starter_filter.py --hard     # like the leaderboard: new light and planted anomalies
```

Or open [notebook.ipynb](notebook.ipynb) in Google Colab.

## The data

`data/` holds 435 photos of three production runs and three 24-hour recordings, with the recipe in every well. See
[data/README.md](data/README.md) for what is in it and what we know about it.

## How you are scored

The same code for you and for the leaderboard ([scoring.py](scoring.py)). Wells are read for everybody in the same way: the
median colour inside the well's circle, after your filter. Colour differences are CIEDE2000 (ΔE00).

| | What | Camera as is | Starter filter |
|---|---|---|---|
| **Match** | the exact target recipe made during production against the reference wells (average of the 3 runs) | 5.2 | 3.9 |
| **Stable** | the same liquid photographed again: up to 10 minutes later in production, up to 24 h in the recordings (95th percentile) | 4.1 | 2.7 |
| **Kept** | how much of the difference between different recipes you keep (85 % needed) | 100 % | 106 % |
| **Flags** | F1 of the wells you name as spoiled: a hand, glare, a shadow, text, a pipette tip (real ones, and on the leaderboard planted ones). Spoiled wells never count in Match and Stable | 0 | 0 |

**Score = Match + Stable / 2 + 20 × max(0, 0.85 − Kept) + 2 × (1 − Flags)**, lower is better.
On the plain photos the camera as is scores 9.2 and the starter 7.2; on the leaderboard 14.4 and 9.8. A filter that
paints every well the same colour scores about 45: it keeps nothing.

**What is realistic:** the reference wells of one recipe, made one by one and photographed together, already differ from
each other by about 1 to 2.5 ΔE00 (pipetting and position). Getting Match close to that is excellent. Nobody can promise 0.5.

## The leaderboard and the final

Sign up your team on the challenge website (link from the organisers): team name, members, and the **link to your
filter's GitHub repository** (only the organisers see it; add a short README: how your filter works and how to run it).
Upload your filter there: a `.py` file or a `.zip`.

The leaderboard scores your upload on **photos you do not have**: other frames of the same captures, taken seconds or
minutes apart, each with **new light** and **planted anomalies**. So tuning to the exact photos in `data/` does not help;
a filter that understands light does. Your best upload counts. A few uploads per hour.

**The leaderboard is a guide, not the final result.** The organisers take the best filters and **test them by hand**:
live on the Opentrons OT-2 with the DroidCam camera, in real production runs with new colours and new light. The final
ranking comes from that test.

## Rules
- Your filter must work on a photo it has never seen: no lists of photos, file names or hashes.
- Do not paint wells with a colour you looked up: the final test uses new recipes and new light.
- One team, one account. Be kind to the server.

## Our filter: `filter.py` + `flags_model.npz`

Upload `submission.zip` (both files). Test it with `python evaluate.py submission.zip --hard`.

**Light.** The plastic between the wells is the only thing in a photo whose true colour we know. We read it at the
15 spots between four wells and keep only the brightest ones, because a hand, a shadow or text over a spot makes it
darker. Spots that still disagree with the rest are dropped too. Then one gain per colour channel brings the plastic
back to `[226, 222, 216]`. We tried fitting a light gradient across the plate as well: it made real photos worse,
because the pattern in the plastic comes from the plate, not from the lamp.

**Flags.** For each well we compute 11 numbers. They describe how uneven the inside of the well is (share of pixels far
from the well's own colour, the centre, a middle band and eight sectors against the whole, spread of lightness) and
whether the plastic around the well still looks like plastic. None of them uses the well's colour itself, so new paint
colours are not taken for anomalies. Small boosted trees turn the numbers into yes/no. They were trained by
`tools/train_flags.py` on the public photos with the scorer's own new light and planted anomalies (seeds 1 to 5), plus
the real hand photo. The trees are stored in `flags_model.npz` and run with numpy alone. To retrain:
`pip install scikit-learn`, then `python tools/train_flags.py`.

**Colour of each well: `MODE = "hue"` (the default).** The robot must tell the target recipe from recipes close to
it. On the orange run's finished plate (21 recipes, `data/production_orange/final-plate`) the camera puts the target
(C2) 5 ΔE00 from its own reference wells but only 2.4 to 3 ΔE00 from wrong recipes (D1, B3, C6): lightness and chroma
mislead. Hue does not: reference 44°, target 46°, the wrong recipes 31° to 38° or 65°, and one liquid moves only 1° to
5° between photos. So each well's reading circle is filled with one colour (median of its pixels, brightest 15 % left
out as lamp reflections, channels capped at 235) built like this:
- lightness: one level (Lab L 60); wells darker than L 45 (browns, dark reds) are drawn at L 20;
- chroma: snapped to steps of 40 (after x1.7) and drawn at 0, 30 or 50, never past what RGB can show;
- hue: **kept exactly** for strong colours. Pale colours (chroma level 1) are snapped to 90° steps, because their hue
  drifts 15° to 20° over 24 hours.

If a colour does not fit in RGB, its chroma is lowered and its hue kept. The older snap clipped such colours to an RGB
corner, and every orange became pure red.

On the final plate: target 0.9 ΔE00 from its reference, 1.7 to 4.5 ΔE00 from the wrong oranges; no two different
recipes read the same (before: 12 oranges, the target among them, were all (255, 0, 0)); Kept 95 % on that plate.
Recipes the camera itself cannot tell apart (B1, B2, B5, D3: all about RGB 245, 50, 25) still read alike.
`python experiments/final_plate_check.py` prints this and saves `experiments/final_plate_filter.png`.

The price is on the leaderboard: about 1.3 instead of 0.15 (mean of 11 seeds; worst 1.52), because hue really drifts
a little with the light and over 24 hours. Settings were chosen with `experiments/sweep_hue.py` (fast replay of
scoring.py, `experiments/fast_eval.py`). Keeping the dark wells' own lightness separated browns better but cost 1 to 1.5
points (the blue target is dark, and its lightness drifts), so dark wells share one lightness.

| `MODE = "hue"`, official evaluate.py | Match | Stable | Kept | Flags | Score |
|---|---|---|---|---|---|
| Plain photos | 0.63 | 0.80 | 92 % | 1.00 | 1.04 |
| `--hard`, seed 11 | 0.55 | 1.27 | 92 % | 1.00 | 1.20 |

Match is now about the size of the spread between the reference wells themselves (0.7 to 0.9).

**On the leaderboard** (photos we do not have, new light, planted anomalies):

| Upload | Score | Match | Stable | Kept | Flags |
|---|---|---|---|---|---|
| `MODE = "hue"` (this filter, 18 Dec) | 1.55 | 0.80 | 1.35 | 92 % | 0.97 |
| `MODE = "snap"` (17 Dec) | 0.14 | 0.00 | 0.16 | 87 % | 0.97 |

The board shows our best upload, 0.14, but **the filter we stand behind is the 1.55 one**. A Match of 0.00 is not
possible for real paint: the challenge itself says wells of one recipe already differ by 1 to 2.5 ΔE00. The snap
reached it by drawing the target and its near misses as the same colour, so in a live run the optimiser could not
tell them apart. The hue filter's Match of 0.80 is honest and keeps those recipes apart.

The sections below (squeeze, snap) describe `MODE = "snap"`: the lowest score, but it hides near-target differences
from the robot.

**Squeeze (`SQUEEZE = True` in filter.py).** Each well's reading circle is filled with the well's own colour (median of
its pixels, the brightest 15 % left out as lamp reflections). Its lightness is set to one level (Lab L = 55) and its chroma
is raised by x1.7. Channels are first capped at 235, so a red that the camera clips at 255 reads the same in any light.
Lightness is what settling paint, the camera's gamma and the light change most, while different recipes differ mostly in
hue and chroma. At x1.7 the strongest colours go past what RGB can hold and are pinned at its edge: every orange reads
as pure red (255, 0, 0) and the greens as one bright green. That is most of the gain. So Match and Stable drop a lot,
and Kept is 92 % (85 % needed). The price: two recipes that differ only in lightness look alike, and strong oranges or
greens that differ slightly all read the same, which can hide real differences from the robot in a live run.
For a milder version use `LIGHTNESS = 60`, `CHROMA = 1.1` (about 2.5 to 3.2); for true colours set `SQUEEZE = False`.

**Snap (`SNAP = True`).** After the squeeze, each well's colour is snapped to a fixed grid: hue in 45 degree steps from
0, chroma in steps of 40. The grid is generic (no recipe colours in it), so a well becomes one of about 20 colours, and
small changes of light or paint land on the same colour: Match and Stable fall to almost 0, and Kept is 87 %. The risk:
a liquid whose colour sits near a step edge flips between two grid colours (one hard seed: Stable 13 on the blue 24-hour
set), and in a live run the robot only sees about 20 colours. Set `SNAP = False` for the smooth squeeze above.

**Dark wells and weak colours.** Two refinements of the snap, both generic (no recipe colours in them):
- A well darker than Lab L 45 (browns, dark reds) is drawn at L 20 instead of 55. Without this, on a plate with many
  colours (the orange run's finished plate: 21 recipes), browns, dark reds and oranges all became pure red: 6 colours
  for 21 wells, Kept 75 %. Now they stay apart: Kept 97 to 99 % on that plate in any light, and 101 % overall.
- A weak colour (snapped chroma 40 or less) is snapped to hue steps of 90 degrees (from 22.5) instead of 45: its hue
  is noisy. The pale blues of the 24-hour blue recording used to flip between two hue steps (Stable 13 to 20 on some
  seeds); now they do not.

| Snap, official evaluate.py | Plain | `--hard` seed 1 | seed 7 | seed 11 | seed 13 | seed 21 | seed 99 |
|---|---|---|---|---|---|---|---|
| Before the two refinements | 0.21 | 1.84 | 0.09 | 0.09 | 1.26 | 1.85 | |
| Now | 0.21 | 0.21 | 0.09 | 0.09 | 0.14 | 0.22 | 0.09 |

Over 12 seeds (plain, 1 to 7, 11, 12, 13, 21) the mean went from 0.53 to 0.16, the worst from 1.85 to 0.43, and the
lowest Kept from 87 % to 101 %. Seed 99 was not used for tuning.

| Score (lower is better) | Starter | Ours, true colours | Squeeze L 60, x1.1 | Squeeze L 55, x1.7, no snap |
|---|---|---|---|---|
| Plain photos | 7.19 | 5.03 | 2.67 | 1.76 |
| `--hard`, seed 11 | 7.57 | 5.50 | 2.60 | 2.14 |
| `--hard`, seed 12 | | | 2.81 | 2.31 |
| `--hard`, seeds 2, 4, 6, 7 (not used for tuning) | | 6.66, 6.26, 5.23, 6.20 | 2.52, 3.22, 3.04, 2.80 | 2.19, 2.43, 2.54, 2.13 |

The squeeze was tuned on seeds 1, 3 and 5, and the flag model was trained on seeds 1 to 5. Flags F1 is 0.99 to 1.00.
Limits: the leaderboard's gamma change cannot be measured from one white reference (the plastic's corners and rims are
too close in brightness). Dividing each well by its own brightness (which cancels the leaderboard's gradient exactly)
was tried and scored worse.
