"""Persistent hard HTTP/token ceiling for isolated research, not production QA."""
import json
import os
import time
from pathlib import Path
import requests


class ResearchBudgetClient:
    def __init__(self, ledger, settings, max_requests=8, max_tokens=60000):
        self.path=Path(ledger);self.settings=settings
        self.cap_requests=max_requests;self.cap_tokens=max_tokens
        self.session=requests.Session();self.session.trust_env=False
        self.last_response_metadata={};self._usage={}

    def _save(self,state):
        temp=self.path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2),encoding='utf-8');os.replace(temp,self.path)

    def chat(self,messages,*,temperature=.1,max_tokens=1400,**kwargs):
        messages=list(messages)
        state=json.loads(self.path.read_text()) if self.path.exists() else {'attempts':0,'charged_tokens':0,'events':[]}
        # Byte count is conservative for text input. Reserve output and framing.
        reserve=sum(len(m['content'].encode('utf-8')) for m in messages)+max_tokens+256
        if state['attempts']>=self.cap_requests or state['charged_tokens']+reserve>self.cap_tokens:
            raise RuntimeError('RESEARCH_BUDGET_EXHAUSTED_NO_HTTP_SENT')
        state['attempts']+=1;state['charged_tokens']+=reserve
        event={'attempt':state['attempts'],'reserved_tokens':reserve,'status':'RESERVED'};state['events'].append(event);self._save(state)
        started=time.perf_counter()
        # Exactly one physical request. No redirects, retry adapters, proxy or
        # fallback request can escape the persisted reservation.
        try:
            response=self.session.post(self.settings.base_url.rstrip('/')+'/chat/completions',
                headers={'Authorization':'Bearer '+self.settings.api_key},
                json={'model':self.settings.model,'messages':messages,'temperature':temperature,'max_tokens':max_tokens,'stream':False},
                timeout=(5,60),allow_redirects=False)
            if response.status_code!=200:raise RuntimeError('HTTP_'+str(response.status_code))
            data=response.json();answer=data['choices'][0]['message']['content'];usage=data.get('usage') or {}
            actual=int(usage.get('total_tokens') or reserve)
            state['charged_tokens']+=actual-reserve;event.update(status='COMPLETED',actual_tokens=actual)
            self._usage=dict(usage,api_call_count=1,retry_count=0)
            self.last_response_metadata={k:data.get(k) for k in ['id','model','system_fingerprint']}
            self.last_response_metadata['requested_model']=self.settings.model
            self.last_response_metadata['finish_reason']=data['choices'][0].get('finish_reason')
            return answer
        except Exception as exc:
            event.update(status='FAILED_RESERVATION_RETAINED',error=type(exc).__name__);raise
        finally:
            event['seconds']=time.perf_counter()-started;self._save(state)

    def usage_snapshot(self):return dict(self._usage)
