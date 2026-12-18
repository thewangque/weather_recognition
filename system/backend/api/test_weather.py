import unittest
from unittest.mock import Mock, patch
from django.core.cache import cache
from django.test import SimpleTestCase, override_settings
import requests
from .weather import get_forecast


def provider_data():
    return {'current':{'time':'2026-10-21T17:15','temperature_2m':24,'weather_code':2},
            'daily':{'time':['2026-10-21'],'weather_code':[2], 'temperature_2m_max':[26],
                     'temperature_2m_min':[20], 'precipitation_probability_max':[None],
                     'uv_index_max':[4], 'sunrise':['2026-10-21T06:10'], 'sunset':['2026-10-21T17:30']},
            'hourly':{'time':['2026-10-21T17:00','2026-10-21T18:00'], 'temperature_2m':[24,23],
                      'precipitation_probability':[None,10], 'weather_code':[2,3]}}


@override_settings(ALLOWED_HOSTS=['testserver'])
class WeatherTests(SimpleTestCase):
    def setUp(self):
        cache.clear()

    @patch('api.weather.requests.get')
    def test_default_xiamen_forecast_cache_and_city_switch(self,get):
        get.return_value=Mock(json=Mock(return_value=provider_data()))
        first=get_forecast()
        self.assertEqual(first['city']['name'],'\u53a6\u95e8\u5e02')
        self.assertEqual(len(first['hourly']),1)
        self.assertIsNone(first['daily'][0]['precipitation_probability_max'])
        self.assertEqual(get_forecast('\u53a6\u95e8'),first)
        self.assertEqual(get.call_count,1)
        second=get_forecast('\u5408\u80a5')
        self.assertEqual(second['city']['code'],'340100')
        self.assertEqual(get.call_count,2)
        self.assertEqual(get.call_args.kwargs['params']['timezone'],'Asia/Shanghai')
        self.assertEqual(get.call_args.kwargs['params']['forecast_days'],7)

    @patch('api.weather.requests.get',side_effect=requests.Timeout())
    def test_upstream_failure_returns_503_without_fake_weather(self,get):
        response=self.client.get('/api/weather/forecast/')
        self.assertEqual(response.status_code,503)
        self.assertIn('temporarily unavailable',response.json()['error'])
        self.assertNotIn('current',response.json())

    @patch('api.weather.requests.get')
    def test_malformed_response_not_cached(self,get):
        get.return_value=Mock(json=Mock(return_value={'current':None,'daily':None}))
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                get_forecast()
        self.assertEqual(get.call_count,2)

    @patch('api.weather.requests.get')
    def test_unknown_city_never_calls_upstream(self,get):
        response=self.client.get('/api/weather/forecast/',{'city':'\u4e0d\u5b58\u5728\u7684\u57ce\u5e02'})
        self.assertEqual(response.status_code,400)
        get.assert_not_called()
        response=self.client.get('/api/weather/cities/',{'q':'\u53a6\u95e8'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['cities'][0]['code'],'350200')
