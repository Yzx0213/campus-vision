"""Static, offline paired trajectory viewer. All display data is numeric or generated IDs."""
import json,hashlib
from pathlib import Path
def render(path,meta,proposals,traces):
    from flow101 import occupancy
    template=Path(__file__).with_name('review101.html').read_text(encoding='utf-8')
    assert template.count('__JOURNEY_CODE__')==1
    template=template.replace('__JOURNEY_CODE__',Path(__file__).with_name('journey101.html').read_text(encoding='utf-8'))
    assert template.count('__INPUT_CHECK__')==1
    template=template.replace('__INPUT_CHECK__',Path(__file__).with_name('inputcheck101.html').read_text(encoding='utf-8'))
    zones,_=occupancy(traces,meta.get('frames',round(meta['sample_rate']*meta['seconds'])),meta['sample_rate'])
    obj=dict(meta=meta,proposals=proposals,tracks=traces,zones=zones)
    identity=json.dumps([meta.get('mode'),meta.get('sample_rate'),meta.get('streams'),traces,proposals],sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    obj['packet']=hashlib.sha256(identity.encode('utf-8')).hexdigest()[:24]
    safe=json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    assert template.count('__REVIEW_DATA__')==1
    Path(path).write_text(template.replace('__REVIEW_DATA__',safe),encoding='utf-8')
