# Northern Lights — model

Model that predicts the chance of active aurora for a place and hour, from space weather, magnetic latitude and time of night. Final project for ES A603 (Fundamentals of Data Science and Engineering), Fall 2026.

The website that uses this model lives in a separate repo: `northernlights-web`.

## Final model

`python src/train.py` repeats the notebook's cleaning and split and trains the combination the search chose, with the notebook's first seed: 4 hidden layers of 128 tanh neurons, dropout 0.2, Adam with learning rate 0.000578, batch size 64, early stopping on validation loss (best epoch 15, cut-off 0.25, test ROC-AUC 0.929). It saves the Keras network and scaler, and the same weights as plain numpy arrays (`model/aurora_ann.npz`), which the app uses; it checks that the two give the same chances.

Training runs on the CPU with TensorFlow's deterministic ops, so with the versions in `requirements.txt` it gives exactly the notebook's network, every time. Another TensorFlow version or another kind of computer rounds a little differently and gets a slightly different network; the notebook reports averages over 5 seeds for that reason, and its conclusions hold for every setup I ran (TensorFlow 2.16 and 2.22).


## The app
Training and prediction are separate: the app only loads `model/aurora_ann.npz` and `model/config.json`, and computes the network with numpy (`src/network.py`), so it needs no TensorFlow.

```bash
python src/app.py
PORT=5050 python src/app.py
```
Routes:
- **`/`**: a form with labeled inputs and units (place, time in UTC, Bz, By, Bt, speed, density, Kp, Kp before). It starts filled with the live NOAA readings. Submitting it shows the chance of aurora, whether it is above the model's cut-off, and the 19 inputs the network received (moonlight set to 0). The form takes the solar wind as steady over the last 6 hours.
- **`/predict?lat=&lon=`**: JSON for the website. The app downloads the live solar wind and Kp from NOAA (cached 5 minutes), builds the inputs for the current hour and the next two, and returns for each hour:
  - `model_probability`: the network's chance of aurora overhead in a dark, clear, moonless sky
  - `probability`: that chance times `darkness` (0 in daylight, 1 once the sun is 12° below the horizon) times the share of clear sky from the Open-Meteo cloud forecast
  - `reason`: `daylight`, `twilight`, `clouds` or null
  - also `cloud_cover`, `moonlight`, `sun_elev`, `likely` (above the cut-off), and `solar_wind` (`measured`, or `latest` when the hour's solar wind has not reached the satellite yet)
  - with `place` (inside the supported area or not), `inputs` (the first hour's 19 inputs, with moonlight set to 0: the network is asked about a moonless sky) and `threshold`
- **`/health`**: `ok`.
- `ALLOWED_ORIGINS` (comma separated) limits which websites may call `/predict` from a browser.

### Hosting

The app runs as a Vercel function, with no server to look after (`index.py`, `pyproject.toml`, `vercel.json`, `.vercelignore`). In Vercel: **Add New → Project**, import this repo, keep the defaults, **Deploy**. Every push to `main` redeploys it. The address it gets (`https://<project>.vercel.app`) serves the form at `/` and the website's API at `/predict`; point the website's `PUBLIC_API_URL` at it.

- Only the app's files are uploaded (about 270 KB plus flask, numpy, pandas and requests, from `pyproject.toml`). `requirements.txt` is for the notebook and training, and is not uploaded.
- The function sleeps when nobody calls it, so the first request after a quiet spell takes a few seconds longer.
- The Hobby plan is free and needs no card; it is for personal, non-commercial use.

## Data sources

- **Aurora labels:** Johnson et al. (2024), *Classifications of auroral phenomena in THEMIS All-Sky images obtained via self-supervised learning*, Dryad, https://doi.org/10.5061/dryad.sbcc2frft (CC0)
- **Solar wind and Kp:** NASA OMNI2 hourly data, https://omniweb.gsfc.nasa.gov/ow.html
- **Camera locations:** THEMIS ground-based observatories, https://themis.ssl.berkeley.edu/gmag/asi_list.php

### Where it works

Reliable for **Alaska, Yukon, western and central Canada and the Hudson Bay area, between 58.5° and 72° magnetic latitude, east to the east shore of Hudson Bay**. The app only offers that area, and the network is trained only on the 15 cameras inside it (notebook section 3.5).

**Per camera, on the test years (2019-2022), the saved network.** Prince George, Fort Simpson, Fort Yukon, Yellowknife and Snap Lake have no test hours.

| Camera | Mag. lat | Test hours | ROC-AUC | Aurora actual | Predicted |
|---|---|---|---|---|---|
| Kapuskasing, ON | 58.8° | 1,226 | 0.986 | 0.2% | 1.7% |
| Pinawa, MB | 58.8° | 1,718 | 0.978 | 0.2% | 1.6% |
| Athabasca, AB | 61.4° | 2,036 | 0.974 | 0.9% | 2.3% |
| Gillam, MB | 65.0° | 266 | 0.951 | 9.4% | 7.7% |
| The Pas, MB | 62.1° | 1,558 | 0.950 | 4.0% | 2.8% |
| Gakona, AK | 63.8° | 1,470 | 0.933 | 2.6% | 4.2% |
| Inuvik, NT | 71.2° | 1,867 | 0.886 | 31.1% | 28.7% |
| Rankin Inlet, NU | 71.6° | 1,939 | 0.855 | 23.5% | 28.4% |
| Fort Smith, NT | 66.7° | 1,942 | 0.794 | 13.4% | 16.0% |
| Whitehorse, YT | 64.1° | 348 | 0.786 | 2.3% | 4.4% |

- **Outside the area** (never trained on): Kuujjuaq, east of Hudson Bay, scores 0.742 and is predicted 20.4% against 3.0% actual; Taloyoak (78°) scores 0.756 and is predicted 44.8% against 6.7%. Chibougamau, Goose Bay and Narsarsuaq have no test hours.
- **Places the model never saw, inside the area** (notebook section 9): with Gakona, Fort Smith and The Pas left out of training, the network still scores 0.863 there, against 0.870 when it trained on them, and predicts 8.8% aurora against 8.4% (actual 7.3%). Both are 5-seed averages. A place between cameras gets about the same quality as a camera's own site.
- **Dropped labels:** McGrath, Kiana and Sanikiluaq, and Fort Simpson from 2017 on, were left out because their labels don't behave like aurora (notebook section 3.5). Those places are still inside the area, but there are no usable labels to check the model against there.
- **Below about 59°** (lower-48 US, central Europe): outside the training range. The model says near 0% and misses the rare big-storm displays.
- **Southern hemisphere:** not supported. The model never saw negative latitudes or flipped seasons.
- **`mag_lat` is a centered-dipole approximation.** Against the standard coordinates (AACGM, 110 km, 2015) it is within 0.9° at all 15 cameras the model uses, but 1.6-4.2° off at the cameras east of Hudson Bay and up to 5° elsewhere:

| Place | Dipole (model) | AACGM | Error |
|---|---|---|---|
| Fairbanks, AK | 65.6° | 65.3° | 0.3° |
| Anchorage, AK | 61.9° | 61.2° | 0.7° |
| Gillam, MB | 65.0° | 65.6° | -0.6° |
| Tromso, Norway | 67.3° | 66.9° | 0.4° |
| Kuujjuaq, QC | 67.7° | 66.1° | 1.6° |
| Goose Bay, NL | 62.7° | 60.0° | 2.7° |
| Narsarsuaq, Greenland | 69.3° | 65.1° | 4.1° |
| Reykjavik, Iceland | 69.0° | 64.5° | 4.5° |
| Edinburgh, UK | 58.2° | 53.2° | 5.0° |
| Yakutsk, Russia | 53.0° | 57.0° | -4.1° |

Northern Scandinavia is probably fine but there is no camera data to confirm it. Switching `mag_lat` to AACGM would be the fix for the rest of the northern aurora zone; that is not built or tested.

### How far ahead

The model predicts the same hour its inputs describe. Test ROC-AUC when the 12 space weather inputs are older than that (place and time stay exact; the same 14,074 test hours in every row, those with space weather data at every delay; retrained networks are 5-seed averages):

| Space weather is this old | Network retrained for that delay | Saved network fed old inputs |
|---|---|---|
| Current | 0.931 | 0.931 |
| 1 hour | 0.928 | 0.922 |
| 2 hours | 0.919 | 0.907 |
| 3 hours | 0.910 | 0.896 |
| 6 hours | 0.899 | 0.876 |
| 12 hours | 0.890 | 0.862 |
| 24 hours | 0.883 | 0.848 |
| 48 hours | 0.878 | 0.835 |
| Place and time only | 0.877 | |

- 1-3 hours ahead holds up. The app reuses the newest reading for later hours, like the saved network fed old inputs: by 6 hours that is no better than place and time alone, and after that it is worse. A network trained for a longer delay does a little better, but a day ahead adds almost nothing over place and time.

### Live inputs for the app

12 of the 19 inputs are the same for everyone and come from NOAA SWPC (free JSON, no key). The other 7 (`mag_lat`, `mlt_sin`, `mlt_cos`, `sun_elev`, `doy_sin`, `doy_cos`, `moonlight`) are calculated from latitude, longitude and the clock. The network learned from `moonlight` how a faint moon changes the camera labels; the app sets it to 0 and returns the real value separately.

- speed, density, by, bz, bt (one row per minute, 7 days) - https://services.swpc.noaa.gov/products/geospace/propagated-solar-wind.json
- Kp, past 7 days - https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json
- Kp, running estimate for the current 3-hour block - https://services.swpc.noaa.gov/json/planetary_k_index_1m.json
- Kp forecast, 3 days forward only - https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Where the dataset came from

`data/aurora_hourly.csv.gz` was built from the 23 GB Dryad label archive (see Data sources) joined with NASA OMNI hourly solar wind and the THEMIS camera locations.
