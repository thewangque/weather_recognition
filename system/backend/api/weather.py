"""City forecasts from Open-Meteo; local boundary centers avoid geocoding ambiguity."""
from functools import lru_cache
import json
from pathlib import Path
import requests
from django.core.cache import cache
from django.utils import timezone

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def cities():
    features=json.loads((ROOT/'data/cities.geojson').read_text(encoding='utf-8'))['features']
    return [dict(code=str(f['properties']['adcode']),name=f['properties']['name'],
                 province=f['properties']['province_name'],coordinates=f['properties'].get('center') or f['properties'].get('centroid'))
            for f in features if f['properties'].get('center') or f['properties'].get('centroid')]


def resolve_city(value):
    matches=[row for row in cities() if value in (row['code'],row['name'],(row['name'][:-1] if row['name'].endswith('\u5e02') else row['name']))]
    if len(matches)!=1:
        raise ValueError('Select a complete city name or administrative code.')
    return matches[0]


def get_forecast(value='350200'):
    city=resolve_city(value)
    key='weather-forecast-v1:'+city['code']
    cached=cache.get(key)
    if cached is not None:
        return cached
    lon,lat=city['coordinates']
    try:
        response=requests.get('https://api.open-meteo.com/v1/forecast',params={
            'latitude':lat,'longitude':lon,'timezone':'Asia/Shanghai','forecast_days':7,
            'current':'temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,is_day,wind_speed_10m',
            'hourly':'temperature_2m,precipitation_probability,weather_code',
            'daily':'weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max,sunrise,sunset',
            'wind_speed_unit':'kmh'},timeout=(3,12))
        response.raise_for_status()
        data=response.json()
        if not isinstance(data,dict):
            raise ValueError('invalid weather data')
        current=data['current']
        daily=data['daily']
        hourly=data['hourly']
        if not all(isinstance(row,dict) for row in (current,daily,hourly)):
            raise ValueError('invalid weather fields')
        if not isinstance(current.get('time'),str) or not daily.get('time'):
            raise ValueError('missing weather data')
        daily_keys=('weather_code','temperature_2m_max','temperature_2m_min','precipitation_probability_max','uv_index_max','sunrise','sunset')
        days=[dict(date=stamp,**{k:daily[k][i] for k in daily_keys}) for i,stamp in enumerate(daily['time'])]
        hours=[dict(time=stamp,temperature=hourly['temperature_2m'][i],rain_probability=hourly['precipitation_probability'][i],weather_code=hourly['weather_code'][i])
               for i,stamp in enumerate(hourly['time']) if stamp>=current['time']][:24]
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
        raise RuntimeError('The weather service is temporarily unavailable. Try again later.') from exc
    result=dict(city={k:city[k] for k in ('code','name','province')},current=current,daily=days,hourly=hours,
                fetched_at=timezone.now().isoformat(),timezone='Asia/Shanghai',
                source={'name':'Open-Meteo','url':'https://open-meteo.com/','description':'Numerical weather forecast. Current conditions are model estimates.'})
    cache.set(key,result,600)
    return result
