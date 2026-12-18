import unittest
from unittest.mock import Mock,patch

from system.deepseek_client import DeepSeekLLM
from system.llm_service import ROOT,LLMError,create_llm


class DeepSeekClientTests(unittest.TestCase):
    def test_factory_and_json_mode(self):
        client=create_llm()
        self.assertIsInstance(client,DeepSeekLLM)
        response=Mock(status_code=200)
        response.json.return_value={'choices':[{'finish_reason':'stop','message':{'content':'{"ok":true}'}}]}
        client.session.request=Mock(return_value=response)
        with patch.object(client,'_key',return_value='test-only-not-a-real-key'):
            result=client.chat_json('Return JSON',{}, {'type':'object'})
        self.assertEqual(result,{'ok':True})
        kwargs=client.session.request.call_args.kwargs
        self.assertEqual(kwargs['json']['response_format'],{'type':'json_object'})
        self.assertFalse(kwargs['allow_redirects'])
        self.assertNotIn('test-only-not-a-real-key',str(kwargs['json']))

    def test_errors_are_actionable_without_response_body_or_key(self):
        client=DeepSeekLLM(ROOT/'llm_config.json')
        response=Mock(status_code=402)
        client.session.request=Mock(return_value=response)
        with patch.object(client,'_key',return_value='test-secret'):
            with self.assertRaisesRegex(LLMError,'Insufficient account balance') as caught:
                client.check()
        self.assertNotIn('test-secret',str(caught.exception))

    def test_truncated_or_non_json_response_is_rejected(self):
        client=DeepSeekLLM(ROOT/'llm_config.json')
        for reason,content in [('length','{"ok":'),('stop','not-json')]:
            with patch.object(client,'_request',return_value={'choices':[
                    {'finish_reason':reason,'message':{'content':content}}]}):
                with self.assertRaises(LLMError):
                    client.chat_json('JSON',{}, {})


if __name__=='__main__':
    unittest.main()
