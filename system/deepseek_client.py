"""DeepSeek official JSON-mode API; credentials never enter prompts or reports."""
import json
import os
from pathlib import Path

import requests


class DeepSeekLLM:
    def __init__(self,config_path):
        try:
            from .llm_service import LLMError
        except ImportError:
            from llm_service import LLMError
        self.error_type=LLMError
        self.path=Path(config_path).resolve()
        self.config=json.loads(self.path.read_text(encoding='utf-8'))
        self.base_url=self.config['base_url'].rstrip('/')
        if self.base_url not in ('https://api.deepseek.com','https://api.deepseek.com/v1'):
            raise ValueError('The DeepSeek key can only be sent to https://api.deepseek.com.')
        self.session=requests.Session()
        self.enabled=True

    def _key(self):
        key=os.environ.get('DEEPSEEK_API_KEY','').strip()
        if not key:
            path=self.path.parent/self.config.get('api_key_file','.secrets/deepseek_api_key')
            if path.is_file():
                key=path.read_text(encoding='utf-8').strip()
        if not key:
            raise self.error_type('Set DEEPSEEK_API_KEY or configure a local private key file.')
        return key

    def _request(self,method,path,**kwargs):
        key=self._key()
        try:
            r=self.session.request(method,self.base_url+path,
                headers={'Authorization':'Bearer '+key},allow_redirects=False,
                timeout=(self.config['connect_timeout'],self.config['read_timeout']),**kwargs)
        except requests.Timeout as exc:
            raise self.error_type('The DeepSeek API request timed out.') from exc
        except requests.RequestException as exc:
            raise self.error_type('Cannot connect to the DeepSeek API. Check the network or proxy settings.') from exc
        if r.status_code>=300:
            reasons={401:'Invalid or expired API key',402:'Insufficient account balance',
                     403:'Insufficient permissions',404:'Model or endpoint not found',429:'Rate limit or quota exceeded'}
            raise self.error_type(f"DeepSeek API HTTP {r.status_code}：{reasons.get(r.status_code,'Request failed. Check the service status and configuration')}。")
        try:
            data=r.json()
        except ValueError as exc:
            raise self.error_type('The DeepSeek API returned invalid JSON.') from exc
        if not isinstance(data,dict):
            raise self.error_type('The DeepSeek API returned an unexpected format.')
        return data

    def check(self):
        data=self._request('GET','/models')
        models=[m.get('id') for m in data.get('data',[])]
        if self.config['model'] not in models:
            raise self.error_type(f"Configured model is unavailable: {self.config['model']}; available models: {models}")
        return dict(provider='deepseek',base_url=self.base_url,model=self.config['model'],available_models=models)

    def chat_json(self,system,payload,schema):
        if not self.enabled:
            raise self.error_type('Language model calls are disabled. Local rules and templates are enabled.')
        body=dict(model=self.config['model'],stream=False,
                  response_format={'type':'json_object'},
                  thinking={'type':'disabled'},max_tokens=self.config.get('max_tokens',512),
                  temperature=0,messages=[dict(role='system',content=system+
                    '\nReturn only JSON that conforms to this schema: '+json.dumps(schema,ensure_ascii=False)),
                    dict(role='user',content=json.dumps(payload,ensure_ascii=False))])
        data=self._request('POST','/chat/completions',json=body)
        choices=data.get('choices',[])
        if not choices or choices[0].get('finish_reason')!='stop':
            raise self.error_type('The DeepSeek response is incomplete or truncated.')
        try:
            value=json.loads(choices[0].get('message',{}).get('content',''))
        except (ValueError,TypeError) as exc:
            raise self.error_type('DeepSeek did not return a valid JSON response.') from exc
        if not isinstance(value,dict):
            raise self.error_type('The DeepSeek response is not a JSON object.')
        return value
