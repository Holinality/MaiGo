"""Complete community phrases from the checkpoint's immutable training cache."""
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
import numpy as np
from chart_schema_v3 import encode, parse_chart
from mct_v4_core import phrase_events, metrics, fingerprint, object_tail, occupied_end


def phrases_from_references(references, length=8):
    rows=[];seen=set();counts=Counter()
    for reference in references:
        # Exact public labels already exist in the official bank. The added
        # pool keeps approximate community labels explicitly marked as weak.
        if reference.get('label_status')!='weak':continue
        text=reference.get('text')
        if not text or encode(text)!=reference['tokens']:
            counts['cache_text_mismatch']+=1;continue
        try:
            cells=parse_chart('&first=0\n&inote_5='+text,5)
            total=F(cells[-1]['end_beat']);beats=[F(c['beat']) for c in cells]
            active_until=[];end=F(-1000)
            for cell in cells:
                active_until.append(end)
                end=max([end]+[F(cell['start'])+object_tail(o,cell['bpm'])*60/F(str(cell['bpm'])) for o in cell['objects']])
            # Skip the first block: a sliced cache window may begin while a
            # previously started action is still alive outside its token text.
            for begin in range(length,int(total)-length+1,length):
                finish=F(begin+length);a=max(0,bisect_right(beats,F(begin))-1)
                segment=[cell for cell in cells[a:] if F(cell['beat'])<finish]
                first=cells[a];bpm=first['bpm']
                if any(abs(cell['bpm']-bpm)>1e-6 for cell in segment):
                    counts['tempo_boundary']+=1;continue
                left=F(first['start'])+(F(begin)-F(first['beat']))*60/F(str(bpm))
                incoming=active_until[a]
                if F(first['beat'])<begin:
                    incoming=max([incoming]+[F(first['start'])+object_tail(o,bpm)*60/F(str(bpm)) for o in first['objects']])
                if incoming>left+F(1,1000):
                    counts['incoming_action']+=1;continue
                events=phrase_events(segment,begin,finish)
                if not events or occupied_end(events)>length:
                    counts['empty_or_crossing_tail']+=1;continue
                motif=fingerprint([(e['beat'],e['objects']) for e in events])
                identity=(reference['audio_sha256'],motif)
                if identity in seen:continue
                seen.add(identity)
                stats=metrics(events,length);y=np.array(stats['vector'],np.float32)
                if not np.isfinite(y).all():raise ValueError('nonfinite phrase')
                rows.append(dict(id=-len(rows)-1,song=reference['audio_sha256'],level=reference['level'],
                                 bpm=bpm,beats=length,entry_clear=True,motif=motif,events=events,y=y,stats=stats,
                                 source_chart=reference['chart'],label_status='weak',source_type=reference['chart_type']))
        except (ValueError,KeyError,ZeroDivisionError):counts['parse_error']+=1
    return rows,dict(counts)
