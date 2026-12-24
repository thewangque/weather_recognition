"""Orchestrate local language understanding, radar recognition and explanation."""
from pathlib import Path
import json
import uuid

if __package__:
    from .output_paths import project_path
else:
    from output_paths import project_path

try:
    from .llm_service import ROOT, create_llm, QuestionAnalyzer, summarize_result
except ImportError:
    from llm_service import ROOT, create_llm, QuestionAnalyzer, summarize_result


class RainfallAssistant:
    def __init__(self,llm_config=ROOT/'llm_config.json',device=None,enable_llm=True):
        self.llm = create_llm(llm_config)
        self.llm.enabled = enable_llm
        self.analyzer = QuestionAnalyzer()
        self.resolver = self.analyzer
        self.device = device
        self.recognizer = None
        self.prepared = None

    def load_image(self,path):
        if self.recognizer is None:
            try:
                from .rainfall_recognition import RainfallRecognitionService
            except ImportError:
                from rainfall_recognition import RainfallRecognitionService
            self.recognizer = RainfallRecognitionService(device=self.device)
        self.prepared = self.recognizer.prepare_image(path)

    def ask(self,question,output=ROOT/'test'/'assistant'):
        resolution = self.analyzer.analyze(question,self.llm)
        if resolution['status']!='resolved':
            return dict(status=resolution['status'],answer=resolution['message'],
                        question_analysis=resolution,city_resolution=resolution,recognition=None,
                        answer_source='scope_response' if resolution['status']=='unsupported' else 'clarification')
        if self.prepared is None:
            return dict(status='needs_image',answer='Upload a radar image before asking about rainfall in this city.',
                        question_analysis=resolution,city_resolution=resolution,recognition=None,
                        answer_source='clarification')
        result = self.recognizer.recognize(self.prepared,resolution['adcode'])
        response = dict(status='answered',question=question,question_analysis=resolution,city_resolution=resolution,
                        recognition=result,**summarize_result(self.llm,question,result))
        directory = Path(output)
        directory.mkdir(parents=True,exist_ok=True)
        path = directory/f'{uuid.uuid4().hex}.json'
        response['response_file'] = project_path(path)
        path.write_text(json.dumps(response,ensure_ascii=False,indent=2),encoding='utf-8')
        return response
