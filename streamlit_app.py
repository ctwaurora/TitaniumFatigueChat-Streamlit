"""Cloud launcher for the accepted original TitaniumFatigueChat application."""
import os
from pathlib import Path
import json
import time

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['TFC_COMMUNITY_CLOUD']='1'

import streamlit as st
from cloud_mount import mount
import cloud_runtime

started=time.monotonic()
print('TFC_ORIGINAL_START port='+str(st.get_option('server.port'))+' base='+str(st.get_option('server.baseUrlPath')),flush=True)
token=st.secrets['TFC_PRIVATE_RAG_BEARER_TOKEN']
os.environ['TFC_MENTOR_PASSWORD']=st.secrets['APP_PASSWORD']
root,pdfs=mount(json.loads((Path(__file__).parent/'snapshot-release.json').read_text(encoding='utf8')),token)
cloud_runtime.install(root,pdfs)
from candidate_unified.web_session import Sessions,SessionBoundary,auth_routes
from candidate_unified import web_session
from cloud_session import CloudSessionTransport
from starlette.middleware import Middleware

if 'auth' in st.secrets:
    raise RuntimeError('The original password session and Streamlit OIDC must not share a transport cookie')
app=st.App(Path(__file__).parent/'full_ui.py',routes=auth_routes(root,Sessions()),
           middleware=[Middleware(CloudSessionTransport,session_module=web_session),Middleware(SessionBoundary)])
print('TFC_ORIGINAL_SNAPSHOT_READY seconds='+str(round(time.monotonic()-started,2)),flush=True)
