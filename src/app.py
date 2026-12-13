"""
Serve the trained network. It never trains; it loads model/ once.

Routes
    GET  /          a form: enter a place, a time and the space weather, get the chance of aurora
                    (the fields start filled with the live readings)
    POST /          the prediction for the entered values
    GET  /predict   JSON for the website: the next 3 hours at ?lat=&lon=, from live data
    GET  /health    "ok", for checking the server is up
"""

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from flask import Flask, jsonify, render_template, request
import forecast
from features import FEATURES, add_solar_wind_features, model_inputs
from network import Network

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'model'
NOAA = 'https://services.swpc.noaa.gov'
SOLAR_WIND_URL = f'{NOAA}/products/geospace/propagated-solar-wind.json'
KP_3H_URL = f'{NOAA}/products/noaa-planetary-k-index.json'
KP_1M_URL = f'{NOAA}/json/planetary_k_index_1m.json'
KP_FORECAST_URL = f'{NOAA}/products/noaa-planetary-k-index-forecast.json'
CLOUDS_URL = 'https://api.open-meteo.com/v1/forecast'

# Which websites may call /predict from the browser (comma separated); * for any
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get('ALLOWED_ORIGINS', '*').split(',') if o.strip()]

# ---- the trained model, loaded once (numpy copy of the Keras network, see network.py) ----
model = Network(MODEL_DIR / 'aurora_ann.npz')
config = json.loads((MODEL_DIR / 'config.json').read_text())
THRESHOLD = config['threshold']

def network_inputs(rows):
    """The raw inputs the network gets: moonlight is set to 0, so the answer is the chance of
    aurora in a moonless sky (moonlight only changes how the camera labels looked)."""
    return rows[FEATURES].assign(moonlight=0.0)

def model_probability(rows):
    """The network's chance of aurora for each row (rows hold the raw inputs)."""
    return model.predict(model_inputs(network_inputs(rows)))

# ---- live data, cached so many visitors don't each call NOAA ---------------------
_cache = {}

# a copy older than this is never used, even when the feed is down
STALE_LIMIT = 3 * 3600

def _cached(key, seconds, load):
    """load() at most once every `seconds`. If a refresh fails, the last good copy
    (up to 3 hours old) is used instead, so a slow feed doesn't break the page."""
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < seconds:
        return hit[1]
    try:
        value = load()
    except requests.RequestException:
        if hit and time.time() - hit[0] < STALE_LIMIT:
            return hit[1]
        raise
    _cache[key] = (time.time(), value)
    return value

def _get_json(url, **params):
    response = requests.get(url, params=params, timeout=45)
    response.raise_for_status()
    return response.json()

def fetch_live():
    """The newest solar wind and Kp from NOAA (cached for 5 minutes)."""
    return _cached('noaa', 300, lambda: {
        'solar_wind': _get_json(SOLAR_WIND_URL),
        'kp_3h': _get_json(KP_3H_URL),
        'kp_1m': _get_json(KP_1M_URL),
        'kp_forecast': _get_json(KP_FORECAST_URL),
    })

def fetch_clouds(lat, lon):
    """Open-Meteo cloud cover forecast, or None when it can't be reached (cached 30 minutes)."""
    key = f'clouds:{lat:.1f},{lon:.1f}'
    try:
        return _cached(key, 1800, lambda: _get_json(
            CLOUDS_URL, latitude=round(lat, 2), longitude=round(lon, 2),
            hourly='cloud_cover', timezone='UTC', past_days=1, forecast_days=2))
    except requests.RequestException:
        return None

def utc_now():
    return datetime.now(timezone.utc)

def _warm_up():
    """Download the NOAA feeds once in the background, so the first visitor doesn't wait."""
    try:
        fetch_live()
    except requests.RequestException:
        pass

# ---- the app -----------------------------------------------------------------
app = Flask(__name__, template_folder=str(Path(__file__).resolve().parent))
if os.environ.get('WARM_UP', '1') == '1':
    threading.Thread(target=_warm_up, daemon=True).start()

@app.after_request
def allow_website(response):
    origin = request.headers.get('Origin')
    if '*' in ALLOWED_ORIGINS:
        response.headers['Access-Control-Allow-Origin'] = '*'
    elif origin in ALLOWED_ORIGINS:
        response.headers['Access-Control-Allow-Origin'] = origin
        response.headers['Vary'] = 'Origin'
    return response

def _coordinates(source):
    """lat and lon from a form or query string, or an error message."""
    values = {}
    for name, label, limit in (('lat', 'Latitude', 90), ('lon', 'Longitude', 180)):
        try:
            values[name] = float(source.get(name, ''))
        except ValueError:
            return None, f'{label} must be a number.'
        if not -limit <= values[name] <= limit:
            return None, f'{label} must be between -{limit} and {limit}.'
    return values, None

def _reason(dark, cloud):
    if dark == 0:
        return 'daylight'
    if dark < 1:
        return 'twilight'
    if cloud is not None and cloud >= 80:
        return 'clouds'
    return None

def _round(value, digits=3):
    return None if value is None or pd.isna(value) else round(float(value), digits)

def _iso(timestamp):
    return pd.Timestamp(timestamp).strftime('%Y-%m-%dT%H:%M:%SZ')

@app.get('/predict')
def predict_api():
    place, error = _coordinates(request.args)
    if error:
        return jsonify(error=error), 400
    asked = None
    if request.args.get('time'):
        try:
            asked = pd.Timestamp(request.args['time'])
            asked = asked.tz_convert('UTC').tz_localize(None) if asked.tzinfo else asked
        except ValueError:
            return jsonify(error='time must be an ISO date and time.'), 400

    try:
        live = fetch_live()
    except requests.RequestException:
        return jsonify(error='The NOAA space weather feed could not be reached. Try again in a minute.'), 503

    now = utc_now()
    horizon = forecast.forecast_horizon(live.get('kp_forecast'))
    if asked is not None and horizon is not None and asked.floor('h') >= horizon:
        return jsonify(error=f'NOAA forecasts Kp about 3 days ahead, to {_iso(horizon)}. '
                             'Pick an earlier time.', horizon=_iso(horizon)), 400

    rows = forecast.build_inputs(forecast.hourly_solar_wind(live['solar_wind']), live['kp_3h'],
                                 live['kp_1m'], place['lat'], place['lon'], now=now, start=asked,
                                 kp_forecast=live.get('kp_forecast'))
    if rows[FEATURES].isna().any().any():
        return jsonify(error='Some space weather readings are missing right now.'), 503

    probabilities = model_probability(rows)
    cloud_payload = fetch_clouds(place['lat'], place['lon'])
    clouds = forecast.cloud_cover(cloud_payload, rows.index)

    hours = []
    for (hour, row), p, cloud in zip(rows.iterrows(), probabilities, clouds):
        dark = forecast.darkness(row['sun_elev'])
        clear = 1.0 if cloud is None else 1 - cloud / 100
        hours.append({
            'time': _iso(hour),
            'probability': round(float(p) * dark * clear, 4),
            'model_probability': round(float(p), 4),
            'likely': bool(p >= THRESHOLD),
            'darkness': round(dark, 2),
            'cloud_cover': cloud,
            'moonlight': _round(row['moonlight'], 2),
            'sun_elev': _round(row['sun_elev'], 1),
            'solar_wind': row['solar_wind'],
            'reason': _reason(dark, cloud),
            'lead_hours': int(row['lead_hours']),
            'confidence': forecast.confidence(int(row['lead_hours'])),
            'sources': {
                'solar_wind': row['solar_wind'],
                'kp': row['kp_source'],
                'clouds': None if cloud is None else 'forecast',
                'place_and_time': 'calculated',
            },
            'inputs': {name: _round(value, 4) for name, value in network_inputs(rows.loc[[hour]]).iloc[0].items()},
        })

    return jsonify(
        hours=hours,
        place={**place, **forecast.coverage(place['lat'], place['lon'])},
        inputs=hours[0]['inputs'],
        threshold=THRESHOLD,
        horizon=None if horizon is None else _iso(horizon),
        generated_at=now.strftime('%Y-%m-%dT%H:%M:%SZ'),
    )

@app.get('/health')
def health():
    return 'ok'

# ---- the HTML form -------------------------------------------------------------
FORM_FIELDS = [
    # name, label, unit, help
    ('bz', 'Bz', 'nT', 'North-south part of the solar wind magnetic field. Negative (south) lets energy in.'),
    ('by', 'By', 'nT', 'East-west part of the field.'),
    ('bt', 'Bt', 'nT', 'Total strength of the field.'),
    ('speed', 'Speed', 'km/s', 'Solar wind speed, usually 300 to 800.'),
    ('density', 'Density', 'particles/cm³', 'Protons per cubic centimetre, usually 1 to 20.'),
    ('kp', 'Kp', '0 to 9', 'Global geomagnetic activity in this 3-hour block.'),
    ('kp_prev', 'Kp, 3 hours before', '0 to 9', 'Kp of the block before.'),
]
DEFAULTS = {'lat': 64.84, 'lon': -147.72, 'bz': -3.0, 'by': 2.0, 'bt': 6.0, 'speed': 450.0, 'density': 4.0, 'kp': 3.0, 'kp_prev': 2.67}

def _live_defaults(now):
    """The form's starting values: the newest live readings, or typical ones if NOAA is down."""
    values = dict(DEFAULTS, time=now.strftime('%Y-%m-%dT%H:%M'))
    try:
        live = fetch_live()
        rows = forecast.build_inputs(forecast.hourly_solar_wind(live['solar_wind']), live['kp_3h'],
                                     live['kp_1m'], DEFAULTS['lat'], DEFAULTS['lon'], now=now, hours=1)
        first = rows.iloc[0]
        for name in ('bz', 'by', 'bt', 'speed', 'density', 'kp', 'kp_prev'):
            if not pd.isna(first[name]):
                values[name] = round(float(first[name]), 2)
        values['source'] = 'live'
    except (requests.RequestException, KeyError, ValueError):
        values['source'] = 'typical'
    return values

def _predict_form(form):
    """One prediction from the form. The solar wind is taken as steady over the last 6 hours."""
    place, error = _coordinates(form)
    if error:
        return None, error
    values = {}
    for name, label, *_ in FORM_FIELDS:
        try:
            values[name] = float(form.get(name, ''))
        except ValueError:
            return None, f'{label} must be a number.'
    if values['speed'] <= 0 or values['density'] < 0 or values['bt'] < 0:
        return None, 'Speed must be above 0, and density and Bt can not be negative.'
    if not (0 <= values['kp'] <= 9 and 0 <= values['kp_prev'] <= 9):
        return None, 'Kp must be between 0 and 9.'
    try:
        when = pd.Timestamp(form.get('time', ''))
    except ValueError:
        return None, 'Time must be a date and time.'
    if pd.isna(when):
        return None, 'Time must be a date and time.'
    hour = when.floor('h')

    # Six steady hours give the rolling averages; Kp of the block before is entered separately
    wind = pd.DataFrame({k: [values[k]] * 6 for k in ('bz', 'by', 'bt', 'speed', 'density', 'kp')},
                        index=pd.date_range(end=hour, periods=6, freq='h'))
    row = add_solar_wind_features(wind).iloc[[-1]]
    row = row.join(forecast.place_features(place['lat'], place['lon'], [hour]))
    row['kp_prev'] = values['kp_prev']

    p = float(model_probability(row)[0])
    dark = forecast.darkness(row['sun_elev'].iloc[0])
    return {
        'place': {**place, **forecast.coverage(place['lat'], place['lon'])},
        'hour': hour,
        'model_probability': p,
        'probability': p * dark,
        'likely': p >= THRESHOLD,
        'darkness': dark,
        'reason': _reason(dark, None),
        'inputs': [(name, float(value)) for name, value in network_inputs(row).iloc[0].items()],
    }, None

@app.route('/', methods=['GET', 'POST'])
def form_page():
    if request.method == 'POST':
        values = dict(request.form)
        result, error = _predict_form(request.form)
    else:
        values, result, error = _live_defaults(utc_now()), None, None
    return render_template('index.html', fields=FORM_FIELDS, values=values, result=result,
                           error=error, threshold=THRESHOLD, scores=config['test_scores'])

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)), debug=False)
