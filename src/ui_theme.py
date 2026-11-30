"""Presentation-only theme shared by the existing Streamlit pages."""
from pathlib import Path
from html import escape
from functools import lru_cache


@lru_cache(maxsize=2)
def theme_css(surface):
    directory = Path(__file__).parent
    filename = 'ui_auth.css' if surface=='auth' else 'ui_theme.css'
    return '\n'.join((directory/k).read_text(encoding='utf-8') for k in ('ui_tokens.css',filename))


def apply_theme(st):
    st.markdown('<style>' + theme_css('app') + '</style>', unsafe_allow_html=True)


def render_answer_loading(slot, message):
    """Place one live status and a fixed-size decorative answer skeleton."""
    slot.markdown(
        '<section class="tfc-loading-answer" aria-busy="true" data-tfc-answer-loading>'
        '<div class="tfc-loading-message" role="status"><span class="tfc-loading-ring" aria-hidden="true"></span>'
        f'{escape(str(message))}</div>'
        '<div class="tfc-skeleton" aria-hidden="true"><i></i><i></i><i></i><i></i>'
        '<i class="tfc-skeleton-block"></i><i></i><i></i></div></section>',
        unsafe_allow_html=True,
    )


def style_status_table(records):
    """Keep cell values and column order intact; colour only real status fields."""
    import pandas as pd

    frame = pd.DataFrame(records)
    def colour(value):
        text = str(value).upper()
        if 'UNRESOLVED' in text or 'CONFLICT' in text:
            return 'background-color:#fff0e5;color:#873d15'
        if 'READ_COMPLETED' in text or 'EXTENDED' in text:
            return 'background-color:#f0edfc;color:#57438e'
        if 'NOT_' in text or 'UNVERIFIED' in text or 'UNASSERTED' in text or 'UNREVIEWED' in text:
            return 'background-color:#fff6e5;color:#79521c'
        if text in {'L2_CERTIFIED', 'L3_CERTIFIED', 'L2_VERIFIED', 'L3_VERIFIED'}:
            return 'background-color:#e7f5ef;color:#1b6550'
        if text == 'FORMAL' or value is True:
            return 'background-color:#edf3ff;color:#284d91'
        return ''
    columns = [c for c in ['RAG', 'Formal', '独立认证'] if c in frame.columns]
    return frame.style.map(colour, subset=columns) if columns else frame.style
