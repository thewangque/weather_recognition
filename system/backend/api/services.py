"""One model per backend process; per-upload image state stays separate."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
from django.conf import settings

_runtime=None
_runtime_lock=Lock()

class RecognitionRuntime:
    def __init__(self):
        from system.llm_service import create_llm,QuestionAnalyzer
        from system.rainfall_recognition import RainfallRecognitionService
        self.llm=create_llm()
        self.llm.enabled=settings.RAINFALL_ENABLE_LLM
        self.analyzer=QuestionAnalyzer()
        self.recognizer=RainfallRecognitionService(device=settings.RAINFALL_DEVICE)

    @lru_cache(maxsize=4)
    def prepare(self,path):
        return self.recognizer.prepare_image(path)

    def answer(self,job):
        from system.llm_service import summarize_result
        from system.radar_archive import parse_time, RadarArchive
        temporal = None
        try:
            temporal = parse_time(job.question)
            if temporal is None and getattr(job,'archive_time',''):
                temporal = parse_time(job.archive_time.replace('T',' '))
        except ValueError as exc:
            return dict(status='clarification', answer=str(exc), recognition=None,
                        answer_source='clarification', question_analysis={}), ''
        analysis=self.analyzer.analyze(job.question,self.llm)
        base={'question_analysis':analysis}
        if analysis['status']!='resolved':
            return dict(base,status=analysis['status'],answer=analysis['message'],recognition=None,
                answer_source='scope_response' if analysis['status']=='unsupported' else 'clarification'),''
        if not job.radar_id and temporal is None:
            return dict(base,status='needs_image',answer='Upload a radar image before querying city rainfall.',
                recognition=None,answer_source='clarification'),''
        history = None
        selection = None
        if temporal is not None:
            try:
                paths, selection = RadarArchive().select(temporal)
            except ValueError as exc:
                return dict(base, status='clarification', answer=str(exc), recognition=None,
                            answer_source='clarification'), ''
            frames = [self.prepare(str(path)) for path in paths]
            prepared, history = frames[-1], frames[:2]
        else:
            prepared=self.prepare(str(Path(job.radar.image.path).resolve()))
        result=self.recognizer.recognize(prepared,analysis['adcode'],
            Path(settings.MEDIA_ROOT)/'results'/str(job.id), history=history)
        if selection:
            result['temporal_selection']=selection
        explanation=summarize_result(self.llm,job.question,result)
        recognition={k:result[k] for k in (
            'status','city','adcode','rainfall_class','confidence','statistics','classified_tiles',
            'classified_city_fraction','classification_source')}
        report=explanation.get('report')
        if report:
            recognition['rainfall_class_label']=report.get('rainfall_class_label')
        recognition['assets']={name:f'/api/jobs/{job.id}/assets/{name}.png' for name in (
            'city_only','city_mask','reflectivity_gray')}
        recognition['tile_count']=len(result['tiles'])
        recognition['input_mode']=result['input_mode']
        if selection:
            recognition['temporal_selection']=selection
            recognition['assets'].update({f'frame_{i}':f'/api/jobs/{job.id}/assets/frame_{i}.png' for i in range(3)})
        warnings=list(dict.fromkeys(analysis.get('warnings',[])+explanation.get('warnings',[])))
        public=dict(base,status='answered',recognition=recognition,
            answer=explanation['answer'],answer_source=explanation['answer_source'],warnings=warnings,
            summary=explanation.get('summary'),advice=explanation.get('advice'),scope_note=explanation.get('scope_note'))
        public['report']=report
        return public,result['output']

def get_runtime():
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime=RecognitionRuntime()
    return _runtime
