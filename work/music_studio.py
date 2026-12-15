"""Native local listening, evidence review and per-song composition guidance."""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QIcon
from PySide6.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QTextBrowser, QComboBox, QCheckBox, QMessageBox, QFrame, QSizePolicy)

from music_coach import explain, suggest, question_range, whole_song
from music_model_notes import model_note
from music_guidance import load_guidance, edit_guidance, save_guidance

NAMES = dict(accent='突出重音',soften='减弱强调',no_touch='少用 Touch',sustain='延长动势',
             mirror='镜像呼应',clear='清除选区指示')
TAGS = dict(low_drum='低频鼓',mid_drum='中频鼓',high_drum='高频鼓',bass_attack='贝斯',
            instrument_attack='伴奏起音',vocal_attack='人声起音',vocal_sustain='人声延音',
            instrument_sustain='伴奏延音',ensemble_hit='齐奏',timbre_change='音色变化',
            transient='瞬态',quiet='安静',pulse='连续重拍')
ROLES = dict(intro='前奏',verse='主歌',chorus='副歌',outro='尾奏',bridge='桥段',
             inst='间奏',solo='独奏',unknown='未标注',start='开头',end='结尾',**{'break':'休止'})

STYLE = """
QDialog {background:#fff9fb;}
QWidget {font: 13px "Microsoft YaHei UI"; color:#4a3540;}
QLabel#heading {font-size:21px;font-weight:700;color:#442c37;}
QLabel#sub {font-size:12px;color:#836d77;}
QLabel#section {font-size:15px;font-weight:700;}
QFrame#panel {background:#ffffff;border:1px solid #eedce3;border-radius:12px;}
QLineEdit,QComboBox,QTextBrowser,QTableWidget {background:#fff;border:1px solid #ead8e0;border-radius:7px;padding:5px;selection-background-color:#fad8e4;selection-color:#492337;}
QComboBox {min-height:22px;}
QComboBox QAbstractItemView {background:white;selection-background-color:#ffe7f0;color:#553647;selection-color:#492337;}
QPushButton {background:#fff;border:1px solid #e5ced8;border-radius:7px;padding:7px 11px;color:#71415a;}
QPushButton:hover {background:#fff0f5;border-color:#ce95aa;}
QPushButton:pressed {background:#ffdae6;}
QPushButton#primary {background:#984664;color:white;border:1px solid #984664;font-weight:600;}
QPushButton#primary:hover {background:#843954;}
QPushButton:disabled,QPushButton#primary:disabled {color:#b3a0aa;border-color:#eadde2;background:#fbf7f9;}
QHeaderView::section {background:#fff5f8;border:0;padding:6px;color:#87516a;}
QTableWidget {padding:0;alternate-background-color:#fffbfd;}
QTextBrowser {background:#fff9fb; border:0; padding:7px;font-size:14px;}
QTableWidget::item {padding:4px;}
QTableWidget::item:selected {background:#ffe6ee;color:#4a2735;}
QSplitter::handle {background:#faeef2;}
QToolTip {color:#4a3540;background:white;}
"""


def stamp(t):
    ms = max(0,round(t*1000))
    return f'{ms//60000}:{ms//1000%60:02}.{ms%1000:03}'


def parse_time(text):
    parts = text.strip().replace('：',':').split(':')
    if len(parts)>2 or (len(parts)==2 and not parts[0].isdigit()):
        raise ValueError('请用分秒或秒数填写时间')
    seconds = float(parts[-1])
    if not math.isfinite(seconds) or seconds<0 or (len(parts)==2 and seconds>=60):
        raise ValueError('时间超出了范围')
    return seconds + (int(parts[0])*60 if len(parts)==2 else 0)


def label(text,name=''):
    widget = QLabel()
    widget.setTextFormat(Qt.PlainText)
    widget.setText(text)
    widget.setObjectName(name)
    return widget


def button(text,action,primary=False):
    b = QPushButton(text)
    b.setAutoDefault(False)
    b.clicked.connect(lambda checked=False: action())
    if primary:
        b.setObjectName('primary')
    return b


def horizontal(*items):
    row = QHBoxLayout()
    row.setSpacing(7)
    for child in items:
        if child is None:
            row.addStretch()
        else:
            row.addWidget(child)
    return row


class Timeline(QWidget):
    """The bars are measured onset strengths, not a synthetic waveform."""
    selected = Signal(float,float)
    def __init__(self,report):
        super().__init__()
        self.duration = report['seconds']
        self.peaks = report['landmarks']
        self.spans = report['sections']
        self.left,self.right,self.position = 0.,0.,0.
        self.drag = None
        self.setFixedHeight(84)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip('拖动选择时间范围，单击选择附近两秒。柱高表示起音强度。')

    def _x(self,s):
        return min(self.width(),max(0.,self.width()*s/self.duration))

    def _seconds(self,event):
        return min(self.duration,max(0.,self.duration*event.position().x()/max(1,self.width())))

    def mousePressEvent(self,event):
        if event.button()==Qt.LeftButton:
            self.drag = self._seconds(event)

    def mouseMoveEvent(self,event):
        if self.drag is not None:
            self.left,self.right = sorted((self.drag,self._seconds(event)))
            self.update()

    def mouseReleaseEvent(self,event):
        if self.drag is None:
            return
        a,b = sorted((self.drag,self._seconds(event)))
        self.drag = None
        if b-a<.12:
            a,b = max(0.,a-.3),min(self.duration,a+1.7)
        self.selected.emit(a,b)

    def paintEvent(self,event):
        painter = QPainter(self)
        painter.fillRect(self.rect(),QColor('#fff4f8'))
        for i,section in enumerate(self.spans):
            a,b = self._x(section['start_seconds']),self._x(section['end_seconds'])
            painter.fillRect(QRectF(a,0,max(0,b-a-1),22),QColor('#f8dce7' if i%2 else '#f5e9f1'))
            if b-a>42:
                painter.setPen(QColor('#75435b'))
                painter.drawText(QRectF(a,0,b-a,22),Qt.AlignCenter,ROLES.get(section['label'],'未标注'))
        for cue in self.peaks:
            h = min(54,cue['strength']*54)
            painter.fillRect(QRectF(self._x(cue['seconds']),80-h,1.6,h),
                             QColor('#a24064' if cue.get('group') else '#e5a4b9'))
        x,y = self._x(self.left),self._x(self.right)
        painter.fillRect(QRectF(x,0,max(1,y-x),84),QColor(197,54,108,38))
        painter.setPen(QPen(QColor('#ab3f68'),1.5))
        for edge in (x,y):
            painter.drawLine(round(edge),0,round(edge),84)
        painter.setPen(QPen(QColor('#392435'),2))
        head = round(self._x(self.position))
        painter.drawLine(head,22,head,84)
        painter.end()


class MusicStudio(QDialog):
    def __init__(self,audio,report,*,storage=None):
        super().__init__()
        self.audio = Path(audio).resolve()
        self.report = report
        self.duration = float(report['seconds'])
        self.digest = report['audio_sha256']
        self.storage = storage
        self.saved = load_guidance(self.digest,root=storage)
        self.edits = self.saved.copy()
        self.history = []
        self.tips = []
        self.player = None
        self.left,self.right = 0.,self.duration
        self._previewing = False
        self._pending_start = None
        self.setWindowTitle('MaiGo  ·  听谱助手')
        self.setWindowIcon(QIcon(str(Path(__file__).with_name('assets')/'maigo-wordmark.ico')))
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setStyleSheet(STYLE)
        self.resize(1170,790)
        self.setMinimumSize(975,660)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20,16,20,14)
        layout.setSpacing(10)
        origin = report.get('timing',{}).get('fit_input',{})
        title = origin.get('title') or (self.audio.parent.name if self.audio.stem.lower()=='track' else self.audio.stem)
        model = report.get('dual_stream')
        engine = f"原生音频 + MERT 双流   ·   U{model['updates']}" if model else '音频分析'
        name = label(title+'   /   '+str(report['mode']).upper()+'   ·   '+engine,'sub')
        name.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        name.setToolTip(str(self.audio))
        heading = horizontal(label('听谱助手','heading'),name,
                             label('本地分析   ·   '+str(len(report['landmarks']))+' 个起音   ·   '+
                                   str(len(report['groups']))+' 组重音','sub'))
        heading.setStretch(1,1)
        layout.addLayout(heading)
        self.timeline = Timeline(report)
        self.timeline.selected.connect(self.choose)
        layout.addWidget(self.timeline)
        self.play = button('试听选区',self.listen,True)
        self.loop = QCheckBox('循环')
        self.loop.setChecked(True)
        self.clock = label('0:00.000','sub')
        self.clock.setMinimumWidth(70)
        self.begin,self.end = QLineEdit(),QLineEdit()
        for box in (self.begin,self.end):
            box.setFixedWidth(90)
            box.returnPressed.connect(self.select_typed)
        self.jump = QComboBox()
        self.jump.addItem('定位到段落或重音组')
        self.jump.setMinimumWidth(214)
        self.jump.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for section in report['sections']:
            start = section['start_seconds']
            self.jump.addItem(stamp(start)+'   '+ROLES.get(section['label'],'未标注'),
                              (start,section['end_seconds']))
        groups = report['groups']
        for group in groups:
            ts = group['seconds']
            self.jump.addItem(stamp(ts[0])+'   '+TAGS.get(group['kind'],group['kind']),
                              (ts[0]-.09,ts[-1]+.14))
        self.jump.activated.connect(lambda i:self.choose(*self.jump.itemData(i)) if i else None)
        layout.addLayout(horizontal(self.play,self.loop,self.clock,None,label('选区'),self.begin,
                                    label('至'),self.end,button('定位',self.select_typed),self.jump))
        body = QHBoxLayout()
        layout.addLayout(body,1)
        def panel(stretch):
            box = QFrame()
            box.setObjectName('panel')
            sub = QVBoxLayout(box)
            sub.setContentsMargins(13,11,13,12)
            body.addWidget(box,stretch)
            return sub
        left,right = panel(10),panel(12)
        self.view = QComboBox()
        if report['anchors']:
            self.view.addItem('原谱采音' if report['mode']=='fit' else '锁定采音','anchors')
        self.view.addItem('音频峰值','landmarks')
        self.view.currentIndexChanged.connect(self.show_events)
        self.count = label('','sub')
        left.addLayout(horizontal(label('声音依据','section'),self.count,None,self.view))
        self.grid = QTableWidget(0,4)
        self.grid.setHorizontalHeaderLabels(['时间','强度','声音与节奏','目标'])
        self.grid.verticalHeader().hide()
        self.grid.verticalHeader().setDefaultSectionSize(34)
        self.grid.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.grid.setSelectionMode(QAbstractItemView.SingleSelection)
        self.grid.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.grid.setAlternatingRowColors(True)
        self.grid.setShowGrid(False)
        self.grid.setWordWrap(True)
        self.grid.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.grid.setColumnWidth(0,92)
        self.grid.setColumnWidth(1,57)
        self.grid.horizontalHeader().setSectionResizeMode(2,QHeaderView.Stretch)
        self.grid.setColumnWidth(3,52)
        self.grid.cellClicked.connect(self.seek_row)
        left.addWidget(self.grid,1)
        left.addWidget(label('点击一行从该处试听。强度为相对值，目标为分析时的编谱权重。','sub'))
        right.addLayout(horizontal(label('选区分析','section'),None,label('按声音证据回答  ·  不联网','sub')))
        self.answer = QTextBrowser()
        self.answer.setOpenLinks(False)
        right.addWidget(self.answer,1)
        right.addLayout(horizontal(*[button(q,lambda text=q:self.ask(text)) for q in
                                      ('重音在哪','手顺怎么排','适合 Touch 吗','如何呼应','全曲结构')],None))
        self.prompt = QLineEdit()
        self.prompt.setMaxLength(300)
        self.prompt.setPlaceholderText('试着问「1:15–1:16 这几拍怎么写？」')
        self.prompt.returnPressed.connect(self.ask)
        right.addLayout(horizontal(self.prompt,button('提问',self.ask,True)))
        self.adopt = button('采纳建议',self.apply_tips)
        self.adopt.setToolTip('加入待保存的编谱指示，保存后才会生效')
        right.addLayout(horizontal(self.adopt,None))
        self.saved_list = QComboBox()
        self.saved_list.setMinimumWidth(265)
        self.saved_list.activated.connect(self.recall_edit)
        self.undo = button('撤销',self.undo_edit)
        self.commit = button('保存编谱指示',self.persist,True)
        layout.addLayout(horizontal(label('编谱指示','section'),
            *[button(title,lambda action=key:self.edit([action])) for key,title in NAMES.items()],
            None,self.undo,self.commit))
        self.notice = label('','sub')
        self.notice.setWordWrap(True)
        self.notice.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        foot = horizontal(self.saved_list,self.notice)
        foot.setStretch(1,1)
        layout.addLayout(foot)
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self.tick)
        self.refresh_edits()
        # Start on the most distinctive recurring accent shape, with context.
        if groups:
            initial = max(groups,key=lambda g:len(g['seconds']))['seconds']
            self.choose(initial[0]-.09,initial[-1]+.14)
        else:
            hits = report['landmarks']
            at = max(hits,key=lambda c:c['strength'])['seconds'] if hits else 0.
            self.choose(at-.75,at+2.)

    def choose(self,a,b,question=''):
        a,b = max(0.,round(a,3)),min(self.duration,round(b,3)) if b<self.duration else self.duration
        if b<=a:
            self.notice.setText('终点必须晚于起点，并且位于歌曲范围内。')
            return False
        self.pause()
        self.left,self.right = a,b
        self.begin.setText(stamp(a))
        self.end.setText(stamp(b))
        self.timeline.left,self.timeline.right,self.timeline.position = a,b,a
        self.clock.setText(stamp(a))
        self.timeline.update()
        self.show_events()
        response = explain(self.report,a,b,question)
        if not whole_song(question):
            model_text = model_note(self.report,a,b,question)
            if model_text:
                response += '\n'+model_text
        body = response if whole_song(question) else response.replace('\n','\n\n')
        self.answer.setPlainText((question+'\n\n' if question and not whole_song(question) else '')+body)
        self.tips = [] if whole_song(question) else suggest(self.report,a,b)
        self.adopt.setEnabled(bool(self.tips))
        self.adopt.setVisible(not whole_song(question))
        self.adopt.setText('采纳建议  ·  '+'、'.join(NAMES[k] for k in self.tips)
                           if self.tips else '暂时保留原编排')
        self.show_status()
        return True

    def typed_range(self):
        a,b = parse_time(self.begin.text()),parse_time(self.end.text())
        if not 0<=a<b<=self.duration+.001:
            raise ValueError('请检查起止时间，歌曲总长为 '+stamp(self.duration))
        return a,min(self.duration,b)

    def select_typed(self):
        try:
            return self.choose(*self.typed_range())
        except (ValueError,OverflowError):
            self.notice.setText('请输入有效的起止时间，例如 1:15 到 1:16。')
            return False

    def ask(self,question=None):
        query = question if question is not None else self.prompt.text().strip()
        try:
            a,b = self.typed_range()
            if whole_song(query):
                a,b = 0.,self.duration
            else:
                a,b = question_range(query,a,b,self.duration)
            self.choose(a,b,query)
            if question is None:
                self.prompt.clear()
        except (ValueError,OverflowError) as exc:
            self.notice.setText('请检查问题或时间范围。'+str(exc))

    def show_events(self):
        self.rows = [p for p in self.report[self.view.currentData()]
                     if self.left<=p['seconds']<self.right]
        self.grid.setRowCount(len(self.rows))
        self.count.setText(f'{len(self.rows)} 个落点')
        for i,p in enumerate(self.rows):
            tags = ([TAGS.get(p['group'],p['group'])] if p.get('group') else [])
            if p.get('rapid'):
                tags.append('快速连打')
            tags.extend(TAGS.get(k,k) for k in p['tags'])
            target = p.get('target')
            parts = (stamp(p['seconds']),f"{p['strength']:.2f}",' · '.join(tags) or '—',
                     '—' if target is None else f'{target:.2f}')
            for j,value in enumerate(parts):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if (j==1 and p['strength']>=.8) or (j==3 and target is not None and target>=.8):
                    item.setForeground(QColor('#ab315a'))
                self.grid.setItem(i,j,item)
        self.grid.clearSelection()
        self.grid.scrollToTop()

    def ensure_player(self):
        if self.player is None:
            try:
                from PySide6.QtMultimedia import QAudioOutput,QMediaPlayer
                self.output = QAudioOutput(self)
                self.output.setVolume(.55)
                self.player = QMediaPlayer(self)
                self.player.setAudioOutput(self.output)
                self.player.errorOccurred.connect(self.player_error)
                self.player.mediaStatusChanged.connect(self.media_status)
                self.player.setSource(QUrl.fromLocalFile(str(self.audio)))
            except (ImportError,RuntimeError,OSError) as exc:
                self.player_error(None,str(exc))
                return False
        return True

    def player_error(self,code,message):
        self.pause()
        self.notice.setText('无法试听，请检查本地音频与 Qt 解码组件。'+message[:100])

    def media_status(self,status):
        if not self._previewing:
            return
        if status==self.player.MediaStatus.LoadedMedia and self._pending_start is not None:
            # Qt may reset position while the source is still opening.
            QTimer.singleShot(0,self,self._play_ready)
        elif status==self.player.MediaStatus.EndOfMedia:
            QTimer.singleShot(0,self,self.finish_pass)

    def listen(self):
        if self._previewing:
            self.pause()
            return
        changed = (self.begin.text(),self.end.text())!=(stamp(self.left),stamp(self.right))
        if not changed or self.select_typed():
            self.start_at(self.left)

    def seek_row(self,i,column):
        if 0<=i<len(self.rows):
            self.start_at(max(self.left,self.rows[i]['seconds']-.06))

    def start_at(self,at):
        if not self.ensure_player():
            return
        self._previewing = True
        self._pending_start = round(at*1000)
        self.play.setText('停止试听')
        if self.player.mediaStatus()!=self.player.MediaStatus.LoadingMedia:
            self._play_ready()

    def _play_ready(self):
        if self._pending_start is None or not self._previewing:
            return
        if self.player.mediaStatus()==self.player.MediaStatus.InvalidMedia:
            self.player_error(None,self.player.errorString())
            return
        at,self._pending_start = self._pending_start,None
        self.player.setPosition(at)
        self.player.play()
        self._timer.start()

    def finish_pass(self):
        if not self._previewing:
            return
        if self.loop.isChecked() and self.right-self.left>=.12:
            self.player.setPosition(round(1000*self.left))
            self.player.play()
        else:
            self.pause()

    def tick(self):
        if not self._previewing:
            return
        pos = self.player.position()/1000.
        if pos>=self.right:
            self.finish_pass()
            return
        self.clock.setText(stamp(pos))
        self.timeline.position = pos
        self.timeline.update()
        for i in reversed(range(len(self.rows))):
            if self.rows[i]['seconds']<=pos:
                if self.grid.currentRow()!=i:
                    self.grid.selectRow(i)
                break

    def pause(self):
        self._timer.stop()
        self._pending_start = None
        self._previewing = False
        if self.player is not None:
            self.player.pause()
        self.play.setText('试听选区')

    def apply_tips(self):
        if (self.begin.text(),self.end.text())!=(stamp(self.left),stamp(self.right)):
            self.select_typed()
            self.notice.setText('选区已变化，请先核对这段的建议。')
            return
        self.edit(self.tips)

    def edit(self,intents):
        if not intents:
            return
        if (self.begin.text(),self.end.text())!=(stamp(self.left),stamp(self.right)):
            if not self.select_typed():
                return
        revised = self.edits
        for key in intents:
            revised = edit_guidance(revised,self.left,self.right,key)
        if revised!=self.edits:
            self.history.append(self.edits)
            self.edits = revised
        self.refresh_edits()

    def recall_edit(self,i):
        if i:
            self.choose(*self.saved_list.itemData(i))

    def undo_edit(self):
        if self.history:
            self.edits = self.history.pop()
            self.refresh_edits()

    def show_status(self):
        active = [NAMES[item['intent']] for item in self.edits
                  if item['start']<self.right and item['end']>self.left]
        prefix = '尚未保存' if self.edits!=self.saved else '已保存' if self.saved else '尚未添加指示'
        if active:
            prefix += '  ·  选区内有'+'、'.join(dict.fromkeys(active))
        self.notice.setText(prefix+'。保存后仅用于同一音频的后续编谱，不修改现有谱面。')

    def refresh_edits(self):
        self.undo.setEnabled(bool(self.history))
        self.commit.setEnabled(self.edits!=self.saved)
        self.saved_list.clear()
        self.saved_list.addItem(f'查看编谱指示  ·  {len(self.edits)} 条')
        for item in self.edits:
            a,b = item['start'],item['end']
            self.saved_list.addItem(stamp(a)+' – '+stamp(b)+'   '+NAMES[item['intent']],(a,b))
        self.show_status()

    def persist(self):
        try:
            if load_guidance(self.digest,root=self.storage)!=self.saved:
                self.notice.setText('本曲的指示已在别处更改，请重新打开后核对。')
                return False
            self.saved = save_guidance(self.digest,self.edits,root=self.storage)
        except (ValueError,OSError) as exc:
            self.notice.setText('保存失败。'+str(exc))
            return False
        self.refresh_edits()
        self.notice.setText('已保存。同一音频的下次编谱会读取这些指示，原谱采音和手顺检查保持不变。')
        return True

    def reject(self):
        self.pause()
        if self.saved!=self.edits:
            choices = QMessageBox.StandardButton
            action = QMessageBox.question(self,'听谱助手','要保存这首歌的编谱指示吗？',
                                          choices.Save|choices.Discard|choices.Cancel,choices.Cancel)
            if action==choices.Cancel or (action==choices.Save and not self.persist()):
                return
        if self.player is not None:
            self.player.stop()
        super().reject()
