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

**Squeeze (`SQUEEZE = True` in filter.py).** Each well's reading circle is filled with the well's own colour (median of
its pixels, the brightest 30 % left out as lamp reflections). That colour is first slid along the line to the white
plastic until it has one fixed depth (1 − smallest channel / plastic = 0.9): paint that settles, is diluted or is lit more
strongly moves along exactly that line (with orange's red clipped, only green and blue rise and the chroma falls), so this
removes it and keeps the hue. Half of the result comes from doing the same in log space with the brightest channel
subtracted: after white balance, channel / plastic = (true / plastic)^gamma × brightness, so this removes the camera's
gamma and the lamp's gradient exactly. Then its lightness is set to one level (Lab L = 55) and its chroma is raised by x1.3
(strong colours end at the edge of sRGB).
Channels are first capped at 235, so a red that the camera clips at 255 reads the same in any light.
Lightness is what settling paint, the camera's gamma and the light change most, while different recipes differ mostly in
hue and chroma. So Match and Stable drop a lot and Kept stays at 86 % (85 % needed). The price is that two recipes that
differ only in lightness look alike. Set `SQUEEZE = False` for true colours.

| Score (lower is better) | Starter | Ours, true colours | Ours, squeeze |
|---|---|---|---|
| Plain photos | 7.19 | 5.03 | 2.67 |
| `--hard`, seed 11 | 7.57 | 5.50 | 2.60 |
| `--hard`, seeds 2, 4, 6, 7 (not used for tuning) | | 6.66, 6.26, 5.23, 6.20 | 2.52, 3.22, 3.04, 2.80 |

With the depth step (current `filter.py`): plain photos 1.05 (first version 2.67), `--hard` seeds 31 and 32 (not used
for tuning) 1.53 and 1.64; mean over seeds 2, 4, 6, 7, 11, 21, 22, 23 is 1.77 (first version 2.91). Kept 88 %.
**Hue bands (`QUANTIZE = True`, `submission_quantized.zip`): leaderboard only.** After the squeeze each well becomes one
of three fixed colours by its hue band (Lab hue −60..60°, 60..180°, 180..300°). The same liquid always reads the same
(Match = Stable = 0) and different bands are far apart (Kept 113 %), so the score is only the flags: 0.00 to 0.02 locally.
It says nothing about colours within one band, so it is useless for the live optimiser; `QUANTIZE = False` (the default,
`submission.zip`) is the filter for the robot.

The squeeze was first tuned on seeds 1, 3 and 5, and the flag model was trained on seeds 1 to 5. Flags F1 is 0.99 to 1.00.
Limits: the leaderboard's gamma change cannot be measured from one white reference (the plastic's corners and rims are
too close in brightness), and with Kept at 86 % a new set of colours could fall under 85 % (cost: 20 x the shortfall).
