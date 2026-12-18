import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase,Client,override_settings,SimpleTestCase
from .models import RadarImage,RecognitionJob

class WebApiTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.temp=tempfile.TemporaryDirectory(dir=settings.SYSTEM_DIR,prefix='web-api-')
        cls.overrides=override_settings(MEDIA_ROOT=cls.temp.name,ALLOWED_HOSTS=['testserver'])
        cls.overrides.enable()

    @classmethod
    def tearDownClass(cls):
        cls.overrides.disable()
        cls.temp.cleanup()
        super().tearDownClass()

    def setUp(self):
        self.client=Client(enforce_csrf_checks=True)
        self.client.get('/api/health/')
        self.token=self.client.cookies['csrftoken'].value

    def post(self,url,data,**kwargs):
        return self.client.post(url,data,HTTP_X_CSRFTOKEN=self.token,**kwargs)

    def image(self,size=(960,859)):
        content=io.BytesIO()
        Image.new('RGB',size,'white').save(content,format='PNG')
        return SimpleUploadedFile('radar.png',content.getvalue(),content_type='image/png')

    def test_post_requires_csrf(self):
        response=Client(enforce_csrf_checks=True).post('/api/questions/',
            json.dumps({'question':'\u5408\u80a5\u4e0b\u96e8\u5417？'}),content_type='application/json')
        self.assertEqual(response.status_code,403)

    def test_valid_upload_is_normalized_and_retrievable(self):
        response=self.post('/api/images/',{'image':self.image()})
        self.assertEqual(response.status_code,201)
        data=response.json()
        self.assertEqual(data['width'],960)
        self.assertNotIn('path',data)
        response=self.client.get(data['url'])
        try:
            self.assertEqual(response.status_code,200)
        finally:
            response.close()

    def test_corrupt_and_wrong_template_uploads_are_rejected(self):
        for image in [self.image((100,100)),SimpleUploadedFile('fake.png',b'not-an-image')]:
            self.assertEqual(self.post('/api/images/',{'image':image}).status_code,400)
        self.assertEqual(RadarImage.objects.count(),0)

    def test_questions_bind_image_and_enqueue_after_commit(self):
        radar_id=self.post('/api/images/',{'image':self.image()}).json()['id']
        with patch('api.views.reserve_slot',return_value=True),patch('api.views.enqueue_job') as enqueue:
            with self.captureOnCommitCallbacks(execute=True):
                response=self.post('/api/questions/',json.dumps({'question':'\u5408\u80a5\u4e0b\u96e8\u5417？','image_id':radar_id}),
                                   content_type='application/json')
            self.assertEqual(response.status_code,202)
            job=RecognitionJob.objects.get(pk=response.json()['id'])
            self.assertEqual(str(job.radar_id),radar_id)
            enqueue.assert_called_once_with(job.id)

    def test_bad_question_or_image_id_rejected_before_queue(self):
        for data in [{'question':''},{'question':['bad']},{'question':'\u6d4b\u8bd5','image_id':'../secrets'}]:
            response=self.post('/api/questions/',json.dumps(data),content_type='application/json')
            self.assertEqual(response.status_code,400)
        self.assertEqual(RecognitionJob.objects.count(),0)

    def test_queue_backpressure(self):
        with patch('api.views.reserve_slot',return_value=False):
            response=self.post('/api/questions/',json.dumps({'question':'\u4f60\u80fd\u505a\u4ec0\u4e48？'}),
                               content_type='application/json')
        self.assertEqual(response.status_code,429)

    def test_job_polling_and_asset_allowlist(self):
        job=RecognitionJob.objects.create(question='\u6d4b\u8bd5',state='completed',result={'status':'unsupported'})
        response=self.client.get(f'/api/jobs/{job.id}/')
        self.assertEqual(response.json()['state'],'completed')
        self.assertEqual(self.client.get(f'/api/jobs/{job.id}/assets/result.json').status_code,404)
        self.assertEqual(self.client.get(f'/api/jobs/{job.id}/assets/city_only.png').status_code,404)

    def test_asset_directory_cannot_escape_job_folder(self):
        job=RecognitionJob.objects.create(question='\u6d4b\u8bd5',state='completed',artifact_directory=str(settings.SYSTEM_DIR))
        self.assertEqual(self.client.get(f'/api/jobs/{job.id}/assets/city_only.png').status_code,404)

class HistoricalRoutingTests(SimpleTestCase):
    def runtime(self):
        from unittest.mock import Mock
        from .services import RecognitionRuntime
        runtime=RecognitionRuntime.__new__(RecognitionRuntime)
        runtime.llm=Mock()
        runtime.analyzer=Mock()
        runtime.analyzer.analyze.return_value={'status':'resolved','adcode':'340100'}
        runtime.prepare=Mock(side_effect=lambda path:path)
        runtime.recognizer=Mock()
        runtime.recognizer.recognize.return_value={
            'status':'classified','city':'\u5408\u80a5\u5e02','adcode':'340100','rainfall_class':'\u5c0f\u96e8',
            'confidence':.8,'statistics':{},'classified_tiles':1,'classified_city_fraction':.5,
            'classification_source':'fusion_model','tiles':[{}], 'input_mode':'temporal_three_frames',
            'output':'test-output'}
        return runtime

    def test_explicit_time_overrides_uploaded_image_and_passes_real_history(self):
        from types import SimpleNamespace
        runtime=self.runtime()
        selection={'requested_time':'2026-10-20T14:12:00','matched_time':'2026-10-20T14:12:00',
                   'frame_times':['2026-10-20T14:00:00','2026-10-20T14:06:00','2026-10-20T14:12:00']}
        with patch('system.radar_archive.RadarArchive.select', return_value=([Path('a'),Path('b'),Path('c')],selection)), \
             patch('system.llm_service.summarize_result', return_value={'answer':'\u6839\u636e\u4e0a\u4f20\u7684\u96f7\u8fbe\u56fe\u8bc6\u522b\u4e3a\u5c0f\u96e8','answer_source':'template_fallback'}):
            response,_=runtime.answer(SimpleNamespace(question='2026\u5e7410\u670820\u65e514\u70b912\u5206\u5408\u80a5\u964d\u96e8',radar_id=123,id='test'))
        self.assertEqual(runtime.recognizer.recognize.call_args.args[:2],('c','340100'))
        self.assertEqual(runtime.recognizer.recognize.call_args.kwargs['history'],['a','b'])
        self.assertEqual(response['recognition']['temporal_selection'],selection)
        self.assertIn('frame_0',response['recognition']['assets'])
        self.assertIn('answer',response)

    def test_missing_historical_frames_does_not_fall_back_to_upload(self):
        from types import SimpleNamespace
        runtime=self.runtime()
        with patch('system.radar_archive.RadarArchive.select', side_effect=ValueError('\u524d\u4e24\u5e27\u4e0d\u8db3')):
            response,_=runtime.answer(SimpleNamespace(question='2026\u5e7410\u670820\u65e514\u70b9\u5408\u80a5\u964d\u96e8',radar_id=123,id='test'))
        self.assertEqual(response['status'],'clarification')
        runtime.recognizer.recognize.assert_not_called()

    def test_incomplete_time_requires_clarification_without_model(self):
        from types import SimpleNamespace
        runtime=self.runtime()
        response,_=runtime.answer(SimpleNamespace(question='14\u70b9\u5408\u80a5\u964d\u96e8',radar_id=None,id='test'))
        self.assertEqual(response['status'],'clarification')
        runtime.analyzer.analyze.assert_not_called()
        runtime.recognizer.recognize.assert_not_called()

    def test_player_timestamp_supplies_context_without_modifying_question(self):
        from types import SimpleNamespace
        runtime=self.runtime()
        selection={'requested_time':'2026-10-20T14:12:00','matched_time':'2026-10-20T14:12:00'}
        with patch('system.radar_archive.RadarArchive.select',return_value=([Path('a'),Path('b'),Path('c')],selection)) as select, \
             patch('system.llm_service.summarize_result',return_value={'answer':'\u5c0f\u96e8','answer_source':'template_fallback'}):
            response,_=runtime.answer(SimpleNamespace(question='\u5408\u80a5\u96e8\u5927\u5417',radar_id=None,id='test',archive_time='2026-10-20T14:12:00'))
        self.assertEqual(select.call_args.args[0]['requested_time'],'2026-10-20T14:12:00')
        runtime.analyzer.analyze.assert_called_once_with('\u5408\u80a5\u96e8\u5927\u5417',runtime.llm)
        self.assertEqual(response['recognition']['temporal_selection'],selection)
