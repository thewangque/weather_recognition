from unittest.mock import patch
from django.test import TestCase,override_settings
from .models import RecognitionJob

@override_settings(ALLOWED_HOSTS=['testserver'])
class RadarPlayerApiTests(TestCase):
    def test_catalog_returns_only_public_frame_urls_and_handles_bad_date(self):
        value={'days':[{'date':'2026-10-20','count':1}],'date':'2026-10-20',
               'frames':[{'time':'2026-10-20T14:12:00'}]}
        with patch('system.radar_archive.RadarArchive.catalog',return_value=value):
            response=self.client.get('/api/radar/catalog/?date=2026-10-20')
        self.assertEqual(response.status_code,200)
        self.assertTrue(response.json()['frames'][0]['url'].startswith('/api/radar/frame/'))
        self.assertNotIn('path',response.json()['frames'][0])
        with patch('system.radar_archive.RadarArchive.catalog',side_effect=ValueError('\u65e0\u6570\u636e')):
            self.assertEqual(self.client.get('/api/radar/catalog/?date=invalid').status_code,400)

    def test_frame_rejects_unknown_or_missing_timestamp(self):
        self.assertEqual(self.client.get('/api/radar/frame/').status_code,404)
        self.assertEqual(self.client.get('/api/radar/frame/?time=../../secret').status_code,404)

    def test_question_context_is_persisted_and_mixed_sources_rejected(self):
        with patch('system.radar_archive.RadarArchive.frame'),patch('api.views.reserve_slot',return_value=True), \
             patch('api.views.enqueue_job') as enqueue:
            with self.captureOnCommitCallbacks(execute=True):
                response=self.client.post('/api/questions/',data={'question':'\u5408\u80a5\u96e8\u5927\u5417','archive_time':'2026-10-20T14:12:00'},content_type='application/json')
            self.assertEqual(response.status_code,202)
            job=RecognitionJob.objects.get(pk=response.json()['id'])
            self.assertEqual(job.archive_time,'2026-10-20T14:12:00')
            enqueue.assert_called_once()
            self.assertEqual(self.client.post('/api/questions/',data={'question':'\u5408\u80a5\u96e8\u5927\u5417',
                'archive_time':'2026-10-20T14:12:00','image_id':'unused'},content_type='application/json').status_code,400)
