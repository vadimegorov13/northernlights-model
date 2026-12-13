"""
Feature engineering shared by the dataset build, the training script and the Flask app.

Everything here needs only a location, a UTC time and hourly solar wind values,
so the exact same inputs can be computed live for any point on the map.
"""

import numpy as np
import pandas as pd

# Geomagnetic north pole of the centered dipole (IGRF-13, epoch 2015)
POLE_LAT, POLE_LON = 80.37, -72.63

def geomagnetic(lat, lon):
    """Geographic lat/lon (deg) -> geomagnetic (dipole) latitude/longitude (deg)."""
    lat, dlon = np.radians(lat), np.radians(np.asarray(lon) - POLE_LON)
    plat = np.radians(POLE_LAT)
    x = np.cos(lat) * np.cos(dlon) * np.sin(plat) - np.sin(lat) * np.cos(plat)
    y = np.cos(lat) * np.sin(dlon)
    z = np.cos(lat) * np.cos(dlon) * np.cos(plat) + np.sin(lat) * np.sin(plat)
    return np.degrees(np.arcsin(np.clip(z, -1, 1))), np.degrees(np.arctan2(y, x))

def subsolar_point(time):
    """Latitude/longitude (deg) of the point where the sun is overhead, for UTC times."""
    time = pd.DatetimeIndex(time)
    hour = time.hour + time.minute / 60 + time.second / 3600
    g = 2 * np.pi / 365 * (time.dayofyear - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))  # minutes
    return np.degrees(np.asarray(decl)), np.asarray(-15 * (hour - 12) - eqt / 4)

def sun_elevation(lat, lon, time):
    """Height of the sun above the horizon (deg). Below about -12 the sky is dark enough for aurora."""
    slat, slon = subsolar_point(time)
    lat, slat, dlon = np.radians(lat), np.radians(slat), np.radians(np.asarray(lon) - slon)
    cosz = np.sin(lat) * np.sin(slat) + np.cos(lat) * np.cos(slat) * np.cos(dlon)
    return 90 - np.degrees(np.arccos(np.clip(cosz, -1, 1)))

def moon_position(lat, lon, time):
    """
    Height of the moon above the horizon (deg) and the lit share of its disk (0 = new, 1 = full).

    Short series from Meeus, Astronomical Algorithms (ch. 47-48). Good to about 0.3 deg, which is plenty for
    deciding whether moonlight washes out the sky.
    """
    time = pd.DatetimeIndex(time)
    days = time.to_julian_date().to_numpy() - 2451545.0  # days since 2000-01-01 12:00
    t = days / 36525
    mean_lon = 218.3164477 + 481267.88123421 * t
    d = np.radians(297.8501921 + 445267.1114034 * t)      # moon's mean elongation from the sun
    m_sun = np.radians(357.5291092 + 35999.0502909 * t)   # sun's mean anomaly
    m = np.radians(134.9633964 + 477198.8675055 * t)      # moon's mean anomaly
    f = np.radians(93.2720950 + 483202.0175233 * t)       # moon's argument of latitude
    ecl_lon = np.radians(mean_lon + 6.289 * np.sin(m) + 1.274 * np.sin(2 * d - m) + 0.658 * np.sin(2 * d)
                         + 0.214 * np.sin(2 * m) - 0.186 * np.sin(m_sun) - 0.114 * np.sin(2 * f))
    ecl_lat = np.radians(5.128 * np.sin(f) + 0.281 * np.sin(m + f) + 0.278 * np.sin(m - f) + 0.173 * np.sin(2 * d - f)
                         + 0.055 * np.sin(2 * d + f - m) + 0.046 * np.sin(2 * d - f - m))
    sun_lon = np.radians(280.46646 + 36000.76983 * t + 1.914602 * np.sin(m_sun) + 0.019993 * np.sin(2 * m_sun))

    # Ecliptic -> equatorial -> height above the horizon
    tilt = np.radians(23.4393)
    ra = np.arctan2(np.sin(ecl_lon) * np.cos(tilt) - np.tan(ecl_lat) * np.sin(tilt), np.cos(ecl_lon))
    dec = np.arcsin(np.sin(ecl_lat) * np.cos(tilt) + np.cos(ecl_lat) * np.sin(tilt) * np.sin(ecl_lon))
    hour_angle = np.radians(280.46061837 + 360.98564736629 * days + np.asarray(lon)) - ra
    lat = np.radians(lat)
    alt = np.degrees(np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(hour_angle)))
    alt = alt - 0.95 * np.cos(np.radians(alt))  # the moon is close enough that parallax lowers it by up to 1 deg

    lit = (1 - np.cos(ecl_lat) * np.cos(ecl_lon - sun_lon)) / 2
    return alt, lit

def magnetic_local_time(lat, lon, time):
    """Magnetic local time in hours (0 = magnetic midnight, when aurora is most likely)."""
    _, mlon = geomagnetic(lat, lon)
    _, sun_mlon = geomagnetic(*subsolar_point(time))
    return (12 + (mlon - sun_mlon) / 15) % 24

def add_solar_wind_features(sw):
    """
    Add derived columns to an hourly solar wind table (index = UTC hour, no gaps).

    Needs: bz, by, bt (nT, GSM), speed (km/s), density (1/cm^3), kp.
    """
    sw = sw.copy()
    sw["pressure"] = 2e-6 * sw["density"] * sw["speed"] ** 2  # nPa
    # Newell coupling: how much solar wind energy gets into the magnetosphere (large when Bz is south)
    clock = np.arctan2(sw["by"], sw["bz"])
    b_perp = np.hypot(sw["by"], sw["bz"])
    sw["coupling"] = sw["speed"] ** (4 / 3) * b_perp ** (2 / 3) * np.abs(np.sin(clock / 2)) ** (8 / 3) / 1000
    # The aurora reacts to the last few hours, not only to this hour
    sw["coupling_3h"] = sw["coupling"].rolling(3, min_periods=2).mean()
    sw["coupling_6h"] = sw["coupling"].rolling(6, min_periods=4).mean()
    sw["bz_3h"] = sw["bz"].rolling(3, min_periods=2).mean()
    # Kp is one value per 3-hour block; shifting by 3 hours always lands in the previous block
    sw["kp_prev"] = sw["kp"].shift(3)
    return sw

FEATURES = ['bz', 'by', 'bt', 'speed', 'density', 'pressure', 'coupling',
    'coupling_3h', 'coupling_6h', 'bz_3h', 'kp', 'kp_prev',
    'mag_lat', 'mlt_sin', 'mlt_cos', 'doy_sin', 'doy_cos', 'sun_elev', 'moonlight']

# Right-skewed inputs get a log transform before scaling
LOG_FEATURES = ['bt', 'density', 'pressure', 'coupling', 'coupling_3h', 'coupling_6h']

# Cameras that are not used (notebook section 3.5)
OUTSIDE_AREA = ['talo', 'chbg', 'gbay', 'kuuj', 'nrsq']  # Taloyoak (above 72°) and four cameras east of Hudson Bay
UNRELIABLE = ['mcgr', 'kian', 'snkq']                    # their aurora labels fail the quiet-night check

def clean(df, outside_area=False):
    """Clear, dark hours with little or no moonlight from reliable cameras inside the app's area,
    with the aurora target (notebook section 3). outside_area=True gives the same hours from the
    cameras outside the area instead (only used to check the area's edges)."""
    df = df.copy()
    df['blocked'] = df['frac_cloudy'] + df['frac_moon']
    df['moonlight'] = df['moon_illum'] * np.sin(np.radians(df['moon_alt'].clip(lower=0)))
    clear = df[(df['blocked'] < 0.2) & (df['sun_elev'] < -12) & (df['moonlight'] < 0.1)].copy()
    clear['aurora'] = (clear['frac_discrete'] >= 0.1).astype(int)
    clear = clear[clear['site'].isin(OUTSIDE_AREA) == outside_area].copy()
    clear['year'] = clear['time'].dt.year

    hours_in_year = clear.groupby(['site', 'year'])['aurora'].transform('size')
    broken = clear['site'].isin(UNRELIABLE) | ((clear['site'] == 'fsim') & (clear['year'] >= 2017))
    return clear[(hours_in_year >= 100) & ~broken].copy()

def add_time_features(df):
    """sin/cos of magnetic local time and day of year (needs columns mlt and time)."""
    df = df.copy()
    df['mlt_sin'] = np.sin(2 * np.pi * df['mlt'] / 24)
    df['mlt_cos'] = np.cos(2 * np.pi * df['mlt'] / 24)
    day_of_year = pd.DatetimeIndex(df['time']).dayofyear
    df['doy_sin'] = np.sin(2 * np.pi * day_of_year / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * day_of_year / 365.25)
    return df

def model_inputs(df):
    """The 19 inputs in the model's order, with the log transform applied (still unscaled)."""
    X = df[FEATURES].astype(float).copy()
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES])
    return X
