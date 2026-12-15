"""Offline inspector for MusicTimeline reports. No audio or model dependencies."""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote


def render_label_html(report, audio_path, output_path) -> Path:
    """Write a self-contained view with a relative URL to a local audio file."""
    output = Path(output_path)
    audio = Path(audio_path)
    if str(audio.absolute()).startswith(('\\\\', '//')):
        raise ValueError('标签页面只支持本地音频')
    if audio.resolve() == output.resolve() or (output.is_file() and audio.is_file() and output.samefile(audio)):
        raise ValueError('标签页面与音频不能使用同一路径')
    # Percent-encode quotes, fragments and query separators in filenames.
    try:
        url = quote(Path(os.path.relpath(audio, output.parent)).as_posix(), safe='/')
    except ValueError:  # A different Windows drive has no relative URL.
        url = audio.absolute().as_uri()
    player = _PAGE.replace('__AUDIO__', url)
    # A script's raw text terminates on </script> even inside a JSON string.
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(player.replace('{REPORT_JSON}', data.replace('<', r'\u003c')), encoding='utf-8')
    return output


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src file:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>MaiGo · 音乐标签</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#fff9fb;color:#392a36;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1200px;margin:auto;padding:20px}
header,.line,.filters{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{font-size:24px;letter-spacing:.02em;margin:0 auto 0 0}
small,details,.hint{color:#756373;font-size:13px}
summary{cursor:pointer}
details{overflow-wrap:anywhere}
.panel{background:white;border:1px solid #efdee5;border-radius:16px;margin-top:14px;overflow:hidden}
.player{padding:14px 16px}
audio{display:block;width:100%;height:40px;margin:8px 0 12px}
button,input,select{min-width:0;border:1px solid #e3ced8;border-radius:9px;padding:6px 10px;color:inherit;background:white;font:inherit}
button,select{cursor:pointer}
button:hover,button[aria-pressed=true]{background:#ffe6ef;color:#942456;border-color:#efadc5}
:focus-visible{outline:3px solid #a23969;outline-offset:1px}
.filters{margin-top:10px;align-items:end}
label{display:grid;gap:3px;color:#74576a;font-size:13px}
input,select{color:#392a36;font-size:15px;height:38px}
input[type=text]{width:108px}
label.grow{flex:1;min-width:160px}
.right{margin-left:auto}
#error,#invalid{color:#a02442}
.line{padding:10px 14px}
.scroll{max-height:58vh;overflow:auto}
table{font-variant-numeric:tabular-nums;width:100%;font-size:14px;border-spacing:0;white-space:nowrap;text-align:left}
th,td{padding:7px 10px;border-top:1px solid #f3e7ec}
th{background:#fff1f6;position:sticky;top:0;color:#6e485e;font-weight:600}
tr:hover{background:#fff7fa}
tr.current{background:#ffe6ef}
tr.current td:first-child{box-shadow:inset 3px 0 #bc3a72}
td button{color:#932357;background:#fff5f9;font-weight:600;padding:4px 8px;min-width:90px}
.strong{color:#a12057;font-weight:700}
.tags{white-space:normal;min-width:170px;overflow-wrap:anywhere}
.tags span{display:inline-block;background:#f4eff6;border-radius:5px;padding:1px 6px;margin:2px 4px 2px 0}
.tags .strong{background:#ffe2eb}
.empty{text-align:center;padding:25px}
.audio-only .anchor{display:none}
@media(max-width:640px){main{padding:10px}.player{padding:10px}h1{font-size:20px}.right{margin-left:0}td,th{padding:6px}}
</style>
<main>
  <header><h1>MaiGo · 音乐标签</h1><span id="summary"></span></header>
  <details><summary>音频与分析信息</summary><div id="info"></div></details>
  <section class="panel player">
    <div id="error" role="alert"></div>
    <audio controls preload="metadata" id="player" src="__AUDIO__"></audio>
    <div class="filters">
      <div id="sources" hidden>
        <button id="anchors">谱面采音</button>
        <button id="landmarks">音频峰值</button>
      </div>
      <label>显示<select id="filter"></select></label>
      <label>段落<select id="section"><option value="">全部段落</option></select></label>
      <label>起点<input type="text" id="from" placeholder="1:01 或 61"></label>
      <label>终点<input type="text" id="to" placeholder="1:03 或 63"></label>
      <label class="grow">检索<input type="search" id="search" placeholder="鼓、齐奏、副歌、3+3+2…"></label>
      <button id="clear">重置</button>
    </div>
    <div id="invalid" role="alert"></div>
  </section>
  <section class="panel">
    <div class="line"><b id="count" aria-live="polite"></b><span class="hint" id="legend"></span>
      <small class="right">点击时间跳转播放</small></div>
    <div class="scroll">
      <table>
        <thead><tr><th>时间</th><th>段落</th><th>强度</th><th>音乐标签</th>
          <th class="anchor">目标强调</th><th>分组</th>
          <th>鼓</th><th>贝斯</th><th>延音</th><th>音色变化</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
      <div class="empty" id="empty" hidden>没有符合条件的标签。请调整筛选条件。</div>
    </div>
  </section>
  <p class="hint">音频强音按强度 ≥ 0.70 或齐奏筛选。<span class="anchor">编谱重音按目标强调 ≥ 0.80 筛选，快速连打时目标会下调。</span>缺少分轨或音色分析时，对应数值显示为「—」。</p>
  <noscript>请允许本地页面运行 JavaScript 以查看标签。</noscript>
</main>
<script type="application/json" id="report">{REPORT_JSON}</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const report = JSON.parse($('report').textContent);
const player = $('player'), sections = (report.sections || []).map(s => ({
  label:s.label, start:s.start ?? s.start_seconds, end:s.end ?? s.end_seconds
}));
const labels = new Map(Object.entries({
  intro:'前奏',verse:'主歌',chorus:'副歌',outro:'尾奏',bridge:'桥段',inst:'间奏',solo:'独奏',
  break:'休止',unknown:'未标注',start:'开头',end:'结尾',pulse:'脉冲',quiet:'安静',
  low_drum:'低频鼓',mid_drum:'中频鼓',high_drum:'高频鼓',bass_attack:'贝斯起音',
  instrument_attack:'伴奏起音',vocal_attack:'人声起音',vocal_sustain:'人声延音',
  instrument_sustain:'伴奏延音',ensemble_hit:'齐奏',timbre_change:'音色变化',transient:'瞬态'
}));
const nameOf = key => labels.get(key) || key || '—';
const score = value => Number.isFinite(value) ? value.toFixed(3) : '—';
function clock(seconds) {
  const ms = Math.round(seconds*1000);
  return Math.floor(ms/60000)+':'+String(Math.floor(ms/1000)%60).padStart(2,'0')+
         '.'+String(ms%1000).padStart(3,'0');
}
function readTime(id, fallback) {
  const text = $(id).value.trim().replace('：',':');
  if (!text) return fallback;
  const m = /^(?:(\d+):)?(\d+(?:\.\d+)?)$/.exec(text);
  if (!m || (m[1] && +m[2]>=60)) return NaN;
  return 60*Number(m[1]||0)+Number(m[2]);
}
const origin=report.timing?.fit_input;
$('summary').textContent = [origin?.title, origin?.designer, report.mode, clock(report.seconds),
                           sections.length+' 个段落', origin && origin.attacks+' 个原谱采音点'].filter(Boolean).join(' · ');
$('info').textContent = ['音频 SHA-256 '+(report.audio_sha256 || '未记录'),report.policy,report.stem_policy,
                        report.mert_change && 'MERT 音色变化',origin && '谱位 '+origin.difficulty,
                        origin && '谱面 SHA-256 '+origin.source_sha256,
                        origin && '偏移变化 '+origin.offset_delta+' 秒'].filter(Boolean).join(' · ');
sections.forEach((s,i) => $('section').add(new Option(nameOf(s.label)+' '+clock(s.start)+' – '+clock(s.end), i)));
function audioError() { $('error').textContent = '无法播放。请检查原音频是否仍在相对路径下，以及浏览器是否支持其格式。'; }
player.addEventListener('error', audioError);
if (player.error) audioError();
function jump(seconds) {
  player.currentTime = Math.max(0, seconds);
  player.play().catch(e => { if (e.name!=='AbortError') audioError(); });
}
let items = [], active = null, source;
function highlight() {
  const now = player.currentTime;
  const row = items.findLast(item => item.cue.seconds<=now && !item.row.hidden);
  const next = row && now-row.cue.seconds<0.6 ? row.row : null;
  if (next === active) return;
  if (active) active.classList.remove('current');
  if (next) next.classList.add('current');
  active = next;
}
player.addEventListener('timeupdate', highlight);
function build(cue) {
  const section = sections.findIndex(s => s.start<=cue.seconds && cue.seconds<s.end);
  const role = cue.section || sections[section]?.label || 'unknown';
  const strong = cue.strength>=0.70 || cue.tags.includes('ensemble_hit');
  const row = document.createElement('tr');
  function cell(text='', style='') {
    const td = row.insertCell();
    td.textContent = text;
    td.className = style;
    return td;
  }
  const button = document.createElement('button');
  button.textContent = clock(cue.seconds);
  button.onclick = () => jump(cue.seconds);
  cell().append(button);
  cell(nameOf(role));
  cell(score(cue.strength), strong ? 'strong' : '');
  const tags = cell('', 'tags');
  for (const key of [...cue.tags, ...(cue.rapid ? ['快速连打'] : [])]) {
    const badge = document.createElement('span');
    badge.textContent = nameOf(key);
    badge.title = key;
    if (key==='ensemble_hit') badge.className = 'strong';
    tags.append(badge);
  }
  if (!tags.childElementCount) tags.textContent = '—';
  cell(score(cue.target), cue.target>=0.80 ? 'anchor strong' : 'anchor');
  cell(nameOf(cue.group));
  cell(score(report.stem_policy ? cue.drum : null));
  cell(score(report.stem_policy ? cue.bass : null));
  cell(score(cue.sustain));
  cell(score(report.mert_change ? cue.timbre_change : null));
  const text = [role, cue.group, ...cue.tags, row.textContent].join(' ').toLowerCase();
  return {cue, section, strong, row, text};
}
function filter() {
  const lo = readTime('from',0), hi = readTime('to',Infinity);
  const valid = lo<=hi;
  $('invalid').textContent = valid ? '' : '请输入秒数或分:秒，终点须不早于起点。';
  const mode = $('filter').value, part = $('section').value, query = $('search').value.trim().toLowerCase();
  let count = 0;
  for (const {cue, section, strong, row, text} of items) {
    const match = mode==='all' || (mode==='strong' && strong) || (mode==='group' && cue.group)
      || (mode==='target' && cue.target>=0.80) || (mode==='rapid' && cue.rapid) || mode==='group:'+cue.group;
    row.hidden = !(valid && match && cue.seconds>=lo && cue.seconds<=hi &&
                   (!part || section===Number(part)) && text.includes(query));
    if (!row.hidden) count++;
  }
  $('count').textContent = $(source).textContent+' · '+count+' / '+items.length;
  $('empty').hidden = count!==0 || !valid;
  $('rows').closest('.scroll').scrollTop = 0;
  highlight();
}
function show(key) {
  source = key;
  const anchors = key==='anchors';
  document.body.classList.toggle('audio-only', !anchors);
  $('anchors').setAttribute('aria-pressed', anchors);
  $('landmarks').setAttribute('aria-pressed', !anchors);
  $('legend').textContent = anchors ? '按采音时刻读取音乐特征' : '独立检测到的音频峰值';
  const cues = report[key] || [];
  const mode = $('filter'), previous = mode.value;
  mode.replaceChildren(new Option('全部','all'), new Option('音频强音','strong'));
  if (anchors) {
    mode.add(new Option('编谱重音','target'));
    mode.add(new Option('快速连打','rapid'));
  }
  mode.add(new Option('有分组','group'));
  for (const group of new Set(cues.map(c=>c.group).filter(Boolean)))
    mode.add(new Option('分组 · '+nameOf(group),'group:'+group));
  mode.value = [...mode.options].some(o=>o.value===previous) ? previous : 'all';
  items = cues.map(build);
  $('rows').replaceChildren(...items.map(item=>item.row));
  filter();
}
$('sources').hidden = !report.anchors?.length;
for (const key of ['anchors','landmarks']) $(key).onclick = () => show(key);
for (const id of ['from','to','section','filter','search']) $(id).oninput = filter;
$('clear').onclick = () => {
  for (const id of ['from','to','section','search']) $(id).value = '';
  $('filter').value = 'all';
  filter();
};
show(report.anchors?.length ? 'anchors' : 'landmarks');
</script>
</html>
"""
