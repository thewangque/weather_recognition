import unittest
from unittest.mock import Mock

import requests

from system.llm_service import (LocalLLM,LLMError,CityResolver,summarize_result,
                                recognition_facts)


def fake_llm(value=None,error=None):
    client=Mock()
    client.config={'fallback_on_error':True}
    if error:
        client.chat_json.side_effect=error
    else:
        if isinstance(value,dict) and 'answer' in value:
            value=dict(value,image_time=value.get('image_time'))
        client.chat_json.return_value=value
    return client


def recognition(status='classified'):
    return dict(city='\u5408\u80a5\u5e02',status=status,rainfall_class='\u5927\u96e8' if status=='classified' else None)


class LanguageServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resolver=CityResolver()

    def test_city_extraction_is_checked_against_real_boundaries(self):
        client=fake_llm({'intent':'rainfall_class','cities':['\u5408\u80a5']})
        result=self.resolver.resolve('\u5408\u80a5\u7684\u964d\u96e8\u662f\u4ec0\u4e48\u7c7b\u522b？',client)
        self.assertEqual(result['adcode'],'340100')
        self.assertEqual(result['source'],'llm')

    def test_fabricated_city_falls_back_to_question_evidence(self):
        client=fake_llm({'intent':'rainfall_class','cities':['\u5357\u4eac']})
        result=self.resolver.resolve('\u5408\u80a5\u7684\u964d\u96e8\u662f\u4ec0\u4e48\u7c7b\u522b？',client)
        self.assertEqual(result['adcode'],'340100')
        self.assertEqual(result['source'],'local_rules')
        self.assertTrue(result['warnings'])

    def test_missing_or_multiple_cities_require_clarification(self):
        client=fake_llm(error=LLMError('offline'))
        for question in ['\u964d\u96e8\u662f\u4ec0\u4e48\u7c7b\u522b？','\u5408\u80a5\u548c\u5357\u4eac\u662f\u4ec0\u4e48\u964d\u96e8\u7c7b\u522b？']:
            result=self.resolver.resolve(question,client)
            self.assertEqual(result['status'],'needs_clarification')

    def test_province_name_does_not_select_same_named_city(self):
        names=[r['name'] for r in self.resolver.matches('\u5409\u6797\u7701\u957f\u6625\u5e02\u7684\u964d\u96e8\u7c7b\u522b')]
        self.assertEqual(names,['\u957f\u6625\u5e02'])

    def test_future_question_does_not_call_model(self):
        client=fake_llm()
        result=self.resolver.resolve('\u5408\u80a5\u660e\u5929\u4f1a\u4e0b\u96e8\u5417？',client)
        self.assertEqual(result['status'],'unsupported')
        client.chat_json.assert_not_called()

    def test_hallucinated_category_or_weather_is_rejected(self):
        for text in ['\u5408\u80a5\u5e02\u4e3a\u5c0f\u96e8。','\u5408\u80a5\u5e02\u4e3a\u5927\u96e8，\u660e\u5929\u4ecd\u4f1a\u6301\u7eed。','\u5408\u80a5\u5e02\u4e3a\u5927\u96e8，\u96e8\u91cf\u662f50\u6beb\u7c73。',
                     '\u5408\u80a5\u5e02\u6ca1\u6709\u964d\u96e8，\u6a21\u578b\u663e\u793a\u5927\u96e8。']:
            client=fake_llm(dict(city='\u5408\u80a5\u5e02',status='classified',rainfall_class='\u5927\u96e8',answer=text))
            result=summarize_result(client,'\u5408\u80a5\u662f\u4ec0\u4e48\u96e8？',recognition())
            self.assertEqual(result['answer_source'],'template_fallback')
            self.assertIn('heavy rain in parts of',result['answer'])

    def test_valid_llm_answer_is_used(self):
        client=fake_llm(dict(city='\u5408\u80a5\u5e02',status='classified',rainfall_class='\u5927\u96e8',
                            answer='\u4e0a\u4f20\u56fe\u7247\u4e2d，\u5408\u80a5\u5e02\u6ee1\u8db3\u8bc6\u522b\u6761\u4ef6\u7684\u964d\u96e8\u533a\u57df\u5c5e\u4e8e\u5927\u96e8。'))
        result=summarize_result(client,'\u5408\u80a5\u662f\u4ec0\u4e48\u96e8？',recognition())
        self.assertEqual(result['answer_source'],'local_llm')
        self.assertEqual(result['summary'],'\u4e0a\u4f20\u56fe\u7247\u4e2d，\u5408\u80a5\u5e02\u6ee1\u8db3\u8bc6\u522b\u6761\u4ef6\u7684\u964d\u96e8\u533a\u57df\u5c5e\u4e8e\u5927\u96e8。')
        self.assertEqual(result['answer'].count(result['summary']),1)
        self.assertIn('avoid flooded roads',result['advice'])

    def test_old_no_echo_result_uses_new_separate_dry_category(self):
        client=fake_llm(dict(city='\u5408\u80a5\u5e02',status='no_valid_echo',rainfall_class=None,
                            answer='\u5408\u80a5\u5e02\u65e0\u96e8。'))
        result=summarize_result(client,'\u5408\u80a5\u662f\u4ec0\u4e48\u96e8？',recognition('no_valid_echo'))
        self.assertEqual(result['answer_source'],'template_fallback')
        self.assertIn('No valid rainfall echoes',result['answer'])
        self.assertIn('below the threshold',result['answer'])

    def test_no_echo_category_can_be_explained_by_llm(self):
        client=fake_llm(dict(city='\u5408\u80a5\u5e02',status='no_rain_detected',rainfall_class='\u6682\u65f6\u6ca1\u6709\u964d\u96e8',
                            answer='\u4e0a\u4f20\u56fe\u7247\u4e2d，\u5408\u80a5\u5e02\u6682\u65f6\u6ca1\u6709\u964d\u96e8，No valid echoes above the threshold。'))
        result=summarize_result(client,'\u5408\u80a5\u4e0b\u96e8\u4e86\u5417？',dict(city='\u5408\u80a5\u5e02',
                                status='no_rain_detected',rainfall_class='\u6682\u65f6\u6ca1\u6709\u964d\u96e8'))
        self.assertEqual(result['answer_source'],'local_llm')

    def test_arbitrary_rainfall_wording_and_non_rainfall_intents(self):
        for question, intent, cities in [
            ('\u5e2e\u6211\u7785\u7785\u5408\u80a5\u90a3\u8fb9\u96e8\u5927\u4e0d\u5927','rainfall_class',['\u5408\u80a5']),
            ('\u5357\u4eac\u90a3\u513f\u6709\u6ca1\u6709\u5728\u4e0b\u96e8？','rainfall_class',['\u5357\u4eac']),
            ('\u5408\u80a5\u6e29\u5ea6\u591a\u5c11？','unsupported',['\u5408\u80a5']),
            ('\u4e0b\u96e8\u5929\u53bb\u5357\u4eac\u73a9\u4ec0\u4e48？','unsupported',['\u5357\u4eac']),
            ('\u4f60\u6709\u4ec0\u4e48\u529f\u80fd？','capabilities',[])]:
            client=fake_llm(dict(intent=intent,cities=cities))
            result=self.resolver.analyze(question,client)
            self.assertEqual(result['intent'],intent)
            self.assertEqual(result['status'],'resolved' if intent=='rainfall_class' else 'unsupported')

    def test_offline_other_tasks_do_not_trigger_rainfall_detection(self):
        client=fake_llm(error=LLMError('offline'))
        for question in ['\u5408\u80a5\u6e29\u5ea6\u591a\u5c11？','\u4e0b\u96e8\u5929\u53bb\u5357\u4eac\u73a9\u4ec0\u4e48？','\u5408\u80a5\u4eba\u53e3\u6570\u91cf\u5c5e\u4e8e\u4ec0\u4e48\u7b49\u7ea7？']:
            result=self.resolver.analyze(question,client)
            self.assertEqual(result['status'],'unsupported')

    def test_rainfall_without_city_requests_city(self):
        client=fake_llm(dict(intent='rainfall_class',cities=[]))
        result=self.resolver.analyze('\u8fd9\u5f20\u56fe\u7684\u96e8\u5927\u4e0d\u5927？',client)
        self.assertEqual(result['status'],'needs_clarification')
        self.assertEqual(result['source'],'llm')

    def test_historical_advice_does_not_claim_current_weather(self):
        data=recognition()
        data['temporal_selection']={'matched_time':'2026-10-20T14:12:00'}
        result=summarize_result(fake_llm(error=LLMError('offline')),'\u5408\u80a5\u96e8\u5927\u5417',data)
        self.assertIn('radar observation',result['scope_note'])
        self.assertIn('Limit outdoor activities',result['advice'])
        self.assertNotIn('\u73b0\u5728',result['answer'])

    def test_unsupported_weather_claims_are_rejected(self):
        for extra in ['\u6709\u96f7\u7535','\u8def\u9762\u5df2\u7ecf\u79ef\u6c34','\u6c14\u6e29\u5f88\u4f4e']:
            text='\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，'+extra+'。'
            result=summarize_result(fake_llm(dict(city='\u5408\u80a5\u5e02',status='classified',rainfall_class='\u5927\u96e8',answer=text)), '\u5408\u80a5\u96e8\u5927\u5417',recognition())
            self.assertEqual(result['answer_source'],'template_fallback')

    def test_service_down_returns_labeled_template(self):
        result=summarize_result(fake_llm(error=LLMError('offline')),'\u5408\u80a5\u662f\u4ec0\u4e48\u96e8？',recognition())
        self.assertEqual(result['answer_source'],'template_fallback')

    def test_invalid_recognition_does_not_call_llm(self):
        client=fake_llm()
        with self.assertRaises(ValueError):
            summarize_result(client,'\u5408\u80a5\u662f\u4ec0\u4e48\u96e8？',dict(city='\u5408\u80a5\u5e02',status='classified',rainfall_class=None))
        client.chat_json.assert_not_called()

    def test_local_transport_uses_schema_and_disables_streaming_and_proxy(self):
        client=LocalLLM()
        self.assertFalse(client.session.trust_env)
        response=Mock(status_code=200)
        response.json.return_value={'done':True,'done_reason':'stop','message':{'content':'{"ok":true}'}}
        client.session.request=Mock(return_value=response)
        schema={'type':'object'}
        self.assertEqual(client.chat_json('JSON',{},schema),{'ok':True})
        kwargs=client.session.request.call_args.kwargs
        self.assertFalse(kwargs['allow_redirects'])
        self.assertFalse(kwargs['json']['stream'])
        self.assertEqual(kwargs['json']['format'],schema)

    def test_timeout_and_missing_model_have_actionable_errors(self):
        client=LocalLLM()
        client.session.request=Mock(side_effect=requests.Timeout())
        with self.assertRaisesRegex(LLMError,'timed out'):
            client.check()
        response=Mock(status_code=200)
        response.json.return_value={'models':[]}
        client.session.request=Mock(return_value=response)
        with self.assertRaisesRegex(LLMError,'ollama pull'):
            client.check()


if __name__=='__main__':
    unittest.main()
