import unittest
from unittest.mock import Mock
from system.rainfall_assistant import RainfallAssistant


class QuestionRoutingTests(unittest.TestCase):
    def test_unsupported_question_needs_no_upload_and_never_calls_classifier(self):
        assistant=RainfallAssistant(enable_llm=False)
        assistant.recognizer=Mock()
        result=assistant.ask('\u5408\u80a5\u7684\u4eba\u53e3\u662f\u591a\u5c11？')
        self.assertEqual(result['status'],'unsupported')
        self.assertIn('archived observations',result['answer'])
        assistant.recognizer.recognize.assert_not_called()

    def test_rainfall_question_requests_upload_after_analysis(self):
        assistant=RainfallAssistant(enable_llm=False)
        result=assistant.ask('\u5408\u80a5\u4e0b\u96e8\u4e86\u5417？')
        self.assertEqual(result['status'],'needs_image')
        self.assertEqual(result['question_analysis']['adcode'],'340100')


if __name__=='__main__':
    unittest.main()
