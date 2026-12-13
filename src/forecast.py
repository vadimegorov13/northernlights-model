"""
Turn live space weather into the model's 19 inputs for the next few hours.

Sources (free):
    NOAA SWPC propagated solar wind: one reading a minute for the last 7 days, each
        with the time it reaches Earth (about 30-60 minutes after it is measured)
    NOAA SWPC Kp: the official 3-hour values, and a running estimate of the
        current 3-hour block, one value a minute
    Open-Meteo: cloud cover forecast for the place
"""

import numpy as np
import pandas as pd
from features import (add_solar_wind_features, add_time_features, geomagnetic, magnetic_local_time, moon_position, sun_elevation)

WIND = ['bz', 'by', 'bt', 'speed', 'density']

# Supported area: the same rule as the website's coverage.ts (reasons in README)
MIN_MAG_LAT, MAX_MAG_LAT = 58.5, 72.0
WEST_MAG_LON = float(geomagnetic(63.5, -172.5)[1])  # Bering Strait
EAST_MAG_LON = float(geomagnetic(56.5, -77.0)[1])   # east shore of Hudson Bay

def _naive_utc(values):
    """Times as UTC without a time zone, the way the training data stores them."""
    if isinstance(values, str):
        return pd.Timestamp(values).tz_localize(None) if pd.Timestamp(values).tzinfo is None \
            else pd.Timestamp(values).tz_convert('UTC').tz_localize(None)
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_localize(None)

def hourly_solar_wind(rows):
    """NOAA propagated solar wind -> hourly averages."""
    table = pd.DataFrame(rows[1:], columns=rows[0])
    hour = _naive_utc(table['propagated_time_tag']).floor('h')
    values = table[WIND].apply(pd.to_numeric, errors='coerce')
    hourly = values.groupby(hour).mean()
    return hourly.asfreq('h')

def kp_by_hour(kp_3h, kp_1m, hours, kp_forecast=None, with_source=False):
    """
    Kp for each hour, from the 3-hour block it falls in:
    observed - the official value, once NOAA has published it
    estimate - the block that is running now: NOAA's minute-by-minute estimate, averaged over the last hour (it restarts near 0 when a block begins)
    forecast - a later block: NOAA's 3-day Kp forecast
    latest - a later block with no forecast: the newest estimate
    """
    official = {}
    for row in kp_3h:
        if row.get('Kp') is not None:
            official[_naive_utc(row['time_tag'])] = float(row['Kp'])
    predicted = {}
    for row in kp_forecast or []:
        if row.get('observed') == 'predicted' and row.get('kp') is not None:
            predicted[_naive_utc(row['time_tag'])] = float(row['kp'])
    estimates = [float(r['estimated_kp']) for r in kp_1m if r.get('estimated_kp') is not None]
    latest = float(np.mean(estimates[-60:])) if estimates else (
        list(official.values())[-1] if official else np.nan)
    newest_minute = _naive_utc(kp_1m[-1]['time_tag']) if kp_1m else None
    current_block = newest_minute.floor('3h') if newest_minute is not None else None

    hours = pd.DatetimeIndex(hours)
    values, sources = [], []
    for block in hours.floor('3h'):
        if block in official:
            values.append(official[block]); sources.append('observed')
        elif current_block is not None and block <= current_block:
            values.append(latest); sources.append('estimate')
        elif block in predicted:
            values.append(predicted[block]); sources.append('forecast')
        else:
            values.append(latest); sources.append('latest')
    kp = pd.Series(values, index=hours, dtype=float)
    return (kp, pd.Series(sources, index=hours)) if with_source else kp

def forecast_horizon(kp_forecast):
    """The end of the last block NOAA forecasts Kp for (about 3 days ahead)."""
    blocks = [_naive_utc(r['time_tag']) for r in kp_forecast or [] if r.get('observed') == 'predicted']
    return max(blocks) + pd.Timedelta(hours=3) if blocks else None

def confidence(lead_hours):
    """How much to trust an hour, from how far ahead it is. The solar wind is only
    measured about an hour before it arrives; later hours reuse the newest reading.
    Measured on the test years with the saved network fed old inputs: ROC-AUC 0.93 now,
    0.90 three hours ahead, 0.88 at six hours (no better than place and time alone,
    0.88) and 0.86 at twelve hours (README, "How far ahead")."""
    if lead_hours <= 3:
        return 'high'
    if lead_hours <= 12:
        return 'medium'
    return 'low'

def place_features(lat, lon, hours):
    """Inputs that depend only on the place and the time (taken at the middle of each hour)."""
    hours = pd.DatetimeIndex(hours)
    middle = hours + pd.Timedelta(minutes=30)
    n = len(hours)
    lats, lons = np.full(n, float(lat)), np.full(n, float(lon))
    moon_alt, moon_illum = moon_position(lats, lons, middle)
    out = pd.DataFrame({
        'time': hours,
        'mag_lat': geomagnetic(lats, lons)[0],
        'mlt': magnetic_local_time(lats, lons, middle),
        'sun_elev': sun_elevation(lats, lons, middle),
        'moon_alt': moon_alt,
        'moon_illum': moon_illum,
    }, index=hours)
    out['moonlight'] = out['moon_illum'] * np.sin(np.radians(out['moon_alt'].clip(lower=0)))
    return add_time_features(out)

def build_inputs(sw_hourly, kp_3h, kp_1m, lat, lon, now, hours=3, start=None, kp_forecast=None):
    """
    The model's inputs for `hours` hours, from `start` (default: the current hour).

    Solar wind is only measured up to about an hour ahead. Later hours reuse the
    newest reading (solar_wind = 'latest'; measured hours are 'measured'). Kp comes
    from the block each hour falls in (kp_source, see kp_by_hour).
    """
    now = pd.Timestamp(now)
    now = now.tz_convert('UTC').tz_localize(None) if now.tzinfo else now
    start = now.floor('h') if start is None else max(pd.Timestamp(start).floor('h'), now.floor('h'))
    grid = pd.date_range(now.floor('h') - pd.Timedelta(hours=48),
                         start + pd.Timedelta(hours=hours - 1), freq='h')

    sw = sw_hourly.reindex(grid)
    measured = sw[WIND].notna().all(axis=1)
    sw = sw.ffill()
    sw['kp'], kp_source = kp_by_hour(kp_3h, kp_1m, grid, kp_forecast, with_source=True)
    sw = add_solar_wind_features(sw)

    wanted = pd.date_range(start, periods=hours, freq='h')
    rows = sw.loc[wanted].join(place_features(lat, lon, wanted))
    rows['solar_wind'] = np.where(measured.loc[wanted], 'measured', 'latest')
    rows['kp_source'] = kp_source.loc[wanted].to_numpy()
    rows['lead_hours'] = ((wanted - now.floor('h')) / pd.Timedelta(hours=1)).astype(int)
    return rows

def darkness(sun_elev):
    """1 when the sky is dark enough to see aurora (sun 12 degrees or more below the
    horizon), 0 in daylight and bright twilight (sun above -6), a ramp in between."""
    return float(np.clip((-6.0 - sun_elev) / 6.0, 0.0, 1.0))

def cloud_cover(payload, hours):
    """Cloud cover (%) from an Open-Meteo answer for each hour, or None when unknown."""
    if not payload:
        return [None] * len(hours)
    hourly = payload.get('hourly', {})
    table = dict(zip(_naive_utc(hourly.get('time', [])), hourly.get('cloud_cover', [])))
    return [None if table.get(h) is None else int(round(table[h])) for h in pd.DatetimeIndex(hours)]

def coverage(lat, lon):
    """Whether a place is inside the area the model can be trusted in, and why not."""
    mag_lat, mag_lon = (float(v) for v in geomagnetic(lat, lon))
    result = {'inside': False, 'mag_lat': round(mag_lat, 2)}
    if mag_lat < MIN_MAG_LAT:
        return {**result, 'reason': 'south'}
    if mag_lat > MAX_MAG_LAT:
        return {**result, 'reason': 'north'}
    if not WEST_MAG_LON <= mag_lon <= EAST_MAG_LON:
        return {**result, 'reason': 'elsewhere'}
    return {**result, 'inside': True}
