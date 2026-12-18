import json
import unittest
from unittest.mock import Mock
from system.llm_service import summarize_result,LLMError

def record(status='classified'):
    return dict(city='\u5408\u80a5\u5e02',status=status,rainfall_class='\u5927\u96e8' if status=='classified' else
                '\u6682\u65f6\u6ca1\u6709\u964d\u96e8' if status=='no_rain_detected' else None,
                temporal_selection={'matched_time':'2026-10-20T14:12:00','requested_time':'2026-10-20T14:14:00',
                    'frame_times':['2026-10-20T14:00:00','2026-10-20T14:06:00','2026-10-20T14:12:00']},
                statistics={'city_pixels':1000,'echo_pixels':420,'echo_ratio':.42,'mean_dbz':35.2,'max_dbz':50},
                classified_city_fraction=.375,classified_tiles=3,tiles=[{}, {}, {}, {}],
                observation_record={'image_size':[960,859],'city_bbox':[600,400,660,460],
                    'tile_row_range':[20,22],'tile_col_range':[30,32]},input_mode='temporal_three_frames',
                source='PRIVATE_SOURCE_PATH',checkpoint='PRIVATE_WEIGHT_PATH')

def client(answer='\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u96e8\u52bf\u8f83\u5f3a，\u7ed3\u8bba\u4ec5\u9002\u7528\u4e8e\u56fe\u4e2d\u5177\u5907\u6709\u6548\u8bc6\u522b\u4f9d\u636e\u7684\u533a\u57df。',**changes):
    llm=Mock()
    llm.config={'fallback_on_error':True,'provider':'deepseek'}
    llm.chat_json.return_value=dict(city='\u5408\u80a5\u5e02',status='classified',rainfall_class='\u5927\u96e8',
        image_time='2026-10-20T14:12:00',answer=answer,**changes)
    return llm

class RegionalReportTests(unittest.TestCase):
    def test_english_interpretation_uses_the_recognized_class_and_scope(self):
        data=record()
        city=data['city']
        text=f'The radar shows heavy rain in parts of {city}.'
        output=summarize_result(client(text),'Rainfall in 340100',data)
        self.assertEqual(output['answer_source'],'deepseek_api')
        self.assertEqual(output['report']['rainfall_class_label'],'heavy rain')
        self.assertEqual(output['summary'],text)
        for invalid in (f'The radar shows light rain in parts of {city}.',
                        f'Heavy rain in parts of {city} will intensify tomorrow.'):
            output=summarize_result(client(invalid),'Rainfall in 340100',data)
            self.assertEqual(output['answer_source'],'template_fallback')

    def test_report_has_three_parts_time_evidence_and_grounded_packet(self):
        llm=client()
        output=summarize_result(llm,'\u5408\u80a5\u96e8\u5927\u4e0d\u5927？',record())
        report=output['report']
        self.assertEqual(output['answer_source'],'deepseek_api')
        self.assertEqual([s['id'] for s in report['sections']],['interpretation','advice','scope'])
        self.assertEqual(report['observation_time'],'2026-10-20T14:12:00')
        self.assertEqual(report['requested_time'],'2026-10-20T14:14:00')
        self.assertIn('42.0%',report['evidence'])
        self.assertIn('37.5%',report['sections'][2]['text'])
        packet=llm.chat_json.call_args.args[1]['recognition']
        self.assertEqual(packet['observation']['spatial']['city_bbox'],[600,400,660,460])
        for private in ['PRIVATE_SOURCE_PATH','PRIVATE_WEIGHT_PATH']:
            self.assertNotIn(private,json.dumps(report))
            self.assertNotIn(private,json.dumps(packet))

    def test_time_field_mismatch_and_missing_fields_fall_back(self):
        for value in [dict(client().chat_json.return_value,image_time='2026-10-21T14:12:00'),
                      {k:v for k,v in client().chat_json.return_value.items() if k!='image_time'},
                      dict(client().chat_json.return_value,advice='\u968f\u610f\u6dfb\u52a0\u7684\u5efa\u8bae')]:
            llm=client();llm.chat_json.return_value=value
            report=summarize_result(llm,'\u5408\u80a5\u964d\u96e8',record())['report']
            self.assertTrue(report['generation']['fallback'])
            self.assertEqual(report['observation_time'],'2026-10-20T14:12:00')

    def test_unsupported_details_and_conflicting_places_are_rejected(self):
        for text in ['\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u5305\u6cb3\u533a\u96e8\u52bf\u6700\u5f3a。','\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u5357\u4eac\u5e02\u4e5f\u6709\u5927\u96e8。',
                     '\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u96e8\u91cf\u4e3a\u4e8c\u5341\u6beb\u7c73。','\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u96e8\u52bf\u6b63\u5728\u589e\u5f3a。',
                     '\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u5317\u90e8\u66f4\u5f3a。','\u5408\u80a5\u5e02\u5168\u5e02\u90fd\u6709\u5927\u96e8。']:
            with self.subTest(text=text):
                output=summarize_result(client(text),'\u5408\u80a5\u964d\u96e8',record())
                self.assertEqual(output['answer_source'],'template_fallback')

    def test_generic_city_administrative_scope_is_not_a_fabricated_district(self):
        output=summarize_result(client('\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u4e0d\u4ee3\u8868\u5408\u80a5\u5e02\u884c\u653f\u533a\u5185\u5404\u5904\u96e8\u52bf\u5b8c\u5168\u76f8\u540c。'),
                                '\u5408\u80a5\u964d\u96e8',record())
        self.assertEqual(output['answer_source'],'deepseek_api')

    def test_explicit_disclaimer_is_not_mistaken_for_a_real_time_claim(self):
        output=summarize_result(client('\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u8be5\u8bb0\u5f55\u5e76\u975e\u5b9e\u65f6\u5929\u6c14。'),'\u5408\u80a5\u964d\u96e8',record())
        self.assertEqual(output['answer_source'],'deepseek_api')
        output=summarize_result(client('\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709\u5927\u96e8，\u8be5\u8bb0\u5f55\u5e76\u975e\u5b9e\u65f6\u5929\u6c14，\u4f46\u660e\u5929\u96e8\u52bf\u5c06\u4f1a\u589e\u5f3a。'),
                                '\u5408\u80a5\u964d\u96e8',record())
        self.assertEqual(output['answer_source'],'template_fallback')

    def test_unknown_time_stays_unknown_and_numbers_not_fabricated(self):
        data=record();data.pop('temporal_selection');data.pop('statistics');data.pop('classified_city_fraction')
        llm=client();llm.chat_json.side_effect=LLMError('offline')
        output=summarize_result(llm,'\u5408\u80a5\u964d\u96e8',data)
        self.assertIsNone(output['report']['observation_time'])
        self.assertIn('No observation time',output['report']['observation_time_label'])
        self.assertIn('City coverage was not quantified',output['scope_note'])
        self.assertNotIn('echo_ratio',[m['key'] for m in output['report']['metrics']])

    def test_advice_and_scope_are_not_generated_by_language_model(self):
        llm=client();value=llm.chat_json.return_value
        for category in ['\u5c0f\u96e8','\u5927\u96e8']:
            data=record();data['rainfall_class']=category
            llm.chat_json.return_value=dict(value,rainfall_class=category,answer=f'\u5408\u80a5\u5e02\u90e8\u5206\u5730\u533a\u6709{category}，\u7ed3\u8bba\u4ec5\u9002\u7528\u4e8e\u56fe\u4e2d\u8bc6\u522b\u533a\u57df。')
            output=summarize_result(llm,'\u5408\u80a5\u964d\u96e8',data)
            self.assertEqual(output['answer_source'],'deepseek_api')
            self.assertIn('carry an umbrella' if category=='\u5c0f\u96e8' else 'Limit outdoor activities',output['advice'])
            self.assertIn('radar observation',output['scope_note'])

    def test_insufficient_information_keeps_null_class(self):
        llm=client();llm.chat_json.side_effect=LLMError('offline')
        output=summarize_result(llm,'\u5408\u80a5\u964d\u96e8',record('insufficient_echo'))
        self.assertIsNone(output['report']['rainfall_class'])
        self.assertEqual(output['report']['recognition_status'],'insufficient_echo')
        self.assertIn('too few eligible echoes',output['summary'])
        self.assertIn('cannot support a rainfall classification',output['summary'])

    def test_report_keeps_factual_fallback_even_when_api_is_configured_strict(self):
        llm=client();llm.config['fallback_on_error']=False
        llm.chat_json.side_effect=LLMError('API unavailable')
        output=summarize_result(llm,'\u5408\u80a5\u964d\u96e8',record())
        self.assertTrue(output['report']['generation']['fallback'])
        self.assertEqual(output['report']['rainfall_class'],'\u5927\u96e8')

    def test_no_echo_rule_is_not_a_learned_sixth_class(self):
        llm=client();llm.chat_json.side_effect=LLMError('offline')
        output=summarize_result(llm,'\u5408\u80a5\u964d\u96e8',record('no_rain_detected'))
        self.assertEqual(output['report']['rainfall_class'],'\u6682\u65f6\u6ca1\u6709\u964d\u96e8')
        self.assertIn('separate from the five rainfall classes',output['scope_note'])

if __name__=='__main__':
    unittest.main()
