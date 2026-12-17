"""Build an offline optimization dashboard from the compact v4 study records."""
from pathlib import Path
import json


TEMPLATE = Path(__file__).with_name('optimization.html')
MARKER = '<script type="application/json" id="study-data">{"studies":[]}</script>'


def render(data: dict) -> str:
    """Render trusted template code and inert JSON. Never include raw paths or logs."""
    if not isinstance(data.get('studies'), list):
        raise ValueError('Expected {"studies": [...]}')
    template = TEMPLATE.read_text(encoding='utf-8')
    if template.count(MARKER) != 1:
        raise ValueError('Missing or duplicate optimization data placeholder')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False,
                         sort_keys=True)
    payload = payload.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    return template.replace(MARKER, MARKER.replace('{"studies":[]}', payload))
