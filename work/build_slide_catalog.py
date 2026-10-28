"""Derive allowed topology from the independent detector, not guessed rules."""
import hashlib
import json
from pathlib import Path
import re
import sys
from chart_schema_v2 import SHAPES

if __name__ == '__main__':
    root=Path(__file__).parent
    cfg=json.loads((root/'muri-checker.json').read_text(encoding='utf-8'))
    engine=Path(cfg['engine'])
    sys.path.insert(0,str(engine))
    import slides
    slides.init()
    routes=[]
    for route in sorted(set(slides.SlideInfo._entries)|set(slides.WifiInfo._entries)):
        match=re.fullmatch(r'([1-8])(pp|qq|[<>szwVvpq\-])([1-8])([1-8]?)',route)
        if match:
            start,shape,first,second=match.groups()
            routes.append([int(start),SHAPES.index(shape),int(second or first),int(first) if second else 0])
    result={'source':'https://github.com/Minepig/MaiMuriDX',
            'slides_sha256':hashlib.sha256((engine/'slides.py').read_bytes()).hexdigest(),
            'columns':['start','shape_id','end','via'],'routes':routes}
    (root/'slide_routes.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('catalog routes:',len(routes))
