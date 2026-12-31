"""1번·4번 HTML 만들기 (공통 스타일과 데이터를 한 파일에 넣는다)"""
import json
from pathlib import Path
W = Path(__file__).parent; css = (W / 'base.css').read_text()
(W.parent / '1_법칙_그래프.html').write_text((W / '1_law.src.html').read_text().replace('/*BASE*/', css))
d = json.dumps(json.load(open(W / 'ablate_e39.json'))['wd3'], separators=(',', ':'))
(W.parent / '4_오답경로_끄기.html').write_text((W / '4_ablate.src.html').read_text().replace('/*BASE*/', css).replace('/*DATA*/', d))
