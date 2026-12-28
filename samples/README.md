# Sample images

Five public test photos for trying the model, saved as float32 `.npy`.

- `GT/`: the clean photo, greyscale, cropped square and resized to 512x512
- `input/`: the same photo degraded to 256x256 by `Degrader` in `src/kla_core.py`, using the values in `configs/calibration.json`

These are **not** from the KLA dataset, so scores on them are separate from the results in the main README.

All five come from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html), which lists them as CC0 or public domain:

| File | Photo | Source |
|---|---|---|
| `astronaut` | Eileen Collins | NASA, public domain |
| `camera` | Photographer | Lav Varshney, CC0 |
| `chelsea` | Chelsea the cat | Stefan van der Walt, CC0 |
| `coffee` | Coffee cup | Rachel Michetti, CC0 |
| `rocket` | Falcon 9 launch | SpaceX, public domain |

The website, in `docs/photos/`, uses four of these, plus `grass` (Linolafett on DeviantArt, CC0).
