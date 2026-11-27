"""Reuse native, unjudged note blocks across candidates on identical clocks."""
from collections import OrderedDict
import inspect
import math
import re
from textwrap import dedent


# End every cacheable block immediately after a complete Simai cell.
_BLOCK = re.compile(r'(?:[^,]*,){24}')
_UNSUPPORTED = re.compile(r'[|\v\f\x1c-\x1e\x85\u2028\u2029]|HS\*|[({][^)}\r\n]*,')


def native_block_parser(parser):
    method=parser.parse_simai_chart
    try:
        source=dedent(inspect.getsource(method))
    except (OSError,TypeError):
        return None
    start=source.find('    have_note = False')
    expected_header="    lines = chart_str.splitlines()\n\n    bpm = 0.\n    beats = 4\n    now = first * JUDGE_TPS    # in ticks\n"
    if start<0 or not source[:start].endswith(expected_header):
        return None
    source="def parse_block(cls, lines, bpm, beats, now, line_base, col_base):\n"+source[start:]
    cursor="(lineno, column, current_note)"
    finish="    cls.post_parse_workup(result)\n    result.sort(key=lambda x: x.moment)\n    return result"
    if source.count(cursor)!=1 or source.count(finish)!=1:
        return None
    source=source.replace(cursor,"(lineno+line_base, column+(col_base if lineno==1 else 0), current_note)")
    source=source.replace(finish,"    result.sort(key=lambda x: x.moment)\n    return result,bpm,beats,now,bool(current_each)")
    namespace=dict(method.__globals__)
    exec(compile("from __future__ import annotations\n"+source,inspect.getfile(method),'exec'),namespace)
    return namespace['parse_block']


class NoteBlockCache:
    def __init__(self, parser, core, note_key):
        self.parser=parser
        self.core=core
        self.key=note_key
        self.parse=native_block_parser(parser)
        self.blocks=OrderedDict()
        self.hits=0
        self.misses=0

    def read(self, body, offset):
        """Return notes, identity keys and the immutable prefix length.

        The full native parser handles comments, unusual line breaks, invalid
        controls and diagnostics. Only valid comma-delimited blocks are cached.
        """
        if self.parse is None or _UNSUPPORTED.search(body):
            return None
        if '\r' in body:
            body=body.replace('\r\n','\n')
            if '\r' in body:
                return None
        bpm,beats,now=0.,4,offset*self.core.JUDGE_TPS
        notes,keys=[],[]
        pos=line_base=col_base=shared_until=0
        writer=self.core.REPORT_WRITER.buf
        mark=writer.tell()
        while pos<len(body):
            match=_BLOCK.match(body,pos)
            end=match.end() if match else len(body)
            block=body[pos:end]
            cacheable=bool(match) and len(block)<=16384
            identity=(block,line_base,col_base,bpm.hex(),beats,now.hex())
            found=self.blocks.get(identity) if cacheable else None
            if found is None:
                part,bpm,beats,now,incomplete=self.parse(self.parser,block.splitlines(),bpm,beats,now,line_base,col_base)
                if (writer.tell()!=mark or incomplete or not math.isfinite(now) or
                        (part and notes and part[0].moment<notes[-1].moment)):
                    writer.seek(mark);writer.truncate()
                    return None
                part_keys=tuple(map(self.key,part))
                if cacheable:
                    self.misses+=1
                    self.blocks[identity]=(part,part_keys,bpm,beats,now)
                    if len(self.blocks)>512:
                        self.blocks.popitem(last=False)
            else:
                part,part_keys,bpm,beats,now=found
                if part and notes and part[0].moment<notes[-1].moment:
                    return None
                self.hits+=1
                self.blocks.move_to_end(identity)
            notes.extend(part);keys.extend(part_keys)
            if cacheable:
                shared_until=len(notes)
            breaks=block.count('\n')
            line_base+=breaks
            col_base=len(block)-block.rfind('\n')-1 if breaks else col_base+len(block)
            pos=end
        return notes,tuple(keys),shared_until
