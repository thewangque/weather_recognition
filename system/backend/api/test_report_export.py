from io import BytesIO
from zipfile import ZipFile
from xml.etree import ElementTree
from django.test import TestCase,override_settings
from .models import RecognitionJob

@override_settings(ALLOWED_HOSTS=['testserver'])
class ReportExportTests(TestCase):
    def test_saved_report_download_matches_record_and_is_valid_docx(self):
        report={'title':'\u5408\u80a5\u5e02Regional rainfall report','region':'\u5408\u80a5\u5e02','observation_time':'2026-10-20T14:12:00',
            'observation_time_label':'2026-10-20 14:12:00','status_label':'Rainfall classified','rainfall_class':'\u5c0f\u96e8',
            'sections':[{'title':title,'text':text} for title,text in [('Rainfall interpretation','\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5c0f\u96e8。'),('Practical advice','\u6ce8\u610f\u9632\u6ed1。'),('Scope','\u4ec5\u9488\u5bf9\u8be5\u65f6\u523b\u7684\u56fe\u50cf。')]],
            'metrics':[{'label':'\u6709\u6548\u56de\u6ce2\u5360\u6bd4','value':44.3,'unit':'%'}],'generation':{'fallback':False}}
        job=RecognitionJob.objects.create(question='\u5408\u80a5\u964d\u96e8',state='completed',result={'report':report})
        response=self.client.get(f'/api/jobs/{job.id}/report.docx')
        try:
            self.assertEqual(response.status_code,200)
            self.assertIn('attachment;',response['Content-Disposition'])
            with ZipFile(BytesIO(b''.join(response.streaming_content))) as archive:
                root=ElementTree.fromstring(archive.read('word/document.xml'))
                text=''.join(root.itertext())
                for expected in ['\u5408\u80a5\u5e02Regional rainfall report','2026-10-20 14:12:00','Rainfall interpretation','Practical advice','Scope','44.3%']:
                    self.assertIn(expected,text)
                ElementTree.fromstring(archive.read('word/styles.xml'))
        finally:response.close()

    def test_pending_or_non_report_task_cannot_be_exported(self):
        job=RecognitionJob.objects.create(question='\u6d4b\u8bd5')
        self.assertEqual(self.client.get(f'/api/jobs/{job.id}/report.docx').status_code,409)
        job.state='completed';job.result={'status':'unsupported'};job.save()
        self.assertEqual(self.client.get(f'/api/jobs/{job.id}/report.docx').status_code,404)
