"""Execute the accepted original UI with deployment path wiring only."""
from cloud_runtime import run_ui
import sys,time
started=time.monotonic()
try:
    run_ui()
finally:
    if sys.platform=='linux':
        import resource
        from pathlib import Path
        import streamlit as st
        memory={}
        for name in ('memory.current','memory.max','memory.events'):
            p=Path('/sys/fs/cgroup')/name
            if p.is_file():memory[name]=p.read_text().strip().replace('\n',';')
        print('TFC_ORIGINAL_UI',str(st.query_params.get('workspace','graph')),
            'seconds',round(time.monotonic()-started,2),'peak_rss_mib',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),memory,flush=True)
