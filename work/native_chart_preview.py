"""Native Qt chart playback, using QMediaPlayer as the time source."""
from bisect import bisect_right
from math import cos, pi, sin
from time import monotonic

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

_COLORS = {'tap': '#73e2dc', 'hold': '#9ceae0', 'touch': '#ff91bd', 'touch_hold': '#ffc4dc', 'slide': '#aa9cff'}


def _point(pad, radius=238):
    pad = str(pad)
    if pad == 'C':
        return QPointF(0, 0)
    angle = (int(pad[-1])-1)*pi/4-3*pi/8
    radial = radius*{'A': .79, 'B': .52, 'D': .89, 'E': .67}.get(pad[0], 1.)
    return QPointF(radial*cos(angle), radial*sin(angle))


def _track_point(step, progress):
    first, shape, last, via = step
    a, b = _point(first), _point(last)
    if shape in ('<', '>'):
        clockwise = (shape == '>') == (first in (1, 2, 7, 8))
        steps = (last-first)%8 or 8 if clockwise else -((first-last)%8 or 8)
        angle = (first-1+progress*steps)*pi/4-3*pi/8
        return QPointF(238*cos(angle), 238*sin(angle))
    if shape == '-':
        return a*(1-progress)+b*progress
    middle = _point(via) if via else QPointF() if shape in ('v','w') else _point((first+2)%8+1, 105)
    if shape in ('v','V'):
        return a*(1-2*progress)+middle*(2*progress) if progress <= .5 else middle*(2-2*progress)+b*(2*progress-1)
    return a*(1-progress)**2+middle*(2*(1-progress)*progress)+b*progress**2


class ChartSurface(QWidget):
    def __init__(self, document, image):
        super().__init__()
        self.setMinimumSize(320, 320)
        self.events = document['events']
        self.times = [event['time'] for event in self.events]
        self.tails = []
        for event in self.events:
            tail = max((max((r['wait']+r['duration'] for r in n.get('routes', ())), default=n.get('duration', 0))
                        for n in event['notes']), default=0.)
            self.tails.append(event['time']+tail)
        self.image = QPixmap()
        if image:
            self.image.loadFromData(image)
        self.time_seconds = 0.

    def set_time(self, seconds):
        self.time_seconds = seconds
        self.update()

    def paintEvent(self, event):
        pen = QPainter(self)
        pen.setRenderHint(QPainter.RenderHint.Antialiasing)
        background = QLinearGradient(0, 0, self.width(), self.height())
        background.setColorAt(0, QColor('#f8fbff'))
        background.setColorAt(.52, QColor('#fff4fa'))
        background.setColorAt(1, QColor('#e9fffd'))
        pen.fillRect(self.rect(), background)
        if not self.image.isNull():
            pen.drawPixmap(self.rect(), self.image)
            pen.fillRect(self.rect(), QColor(255, 249, 253, 190))
        pen.translate(self.width()/2, self.height()/2)
        scale = min(self.width(), self.height())/640
        pen.scale(scale, scale)

        def circle(point, radius, color, filled=False):
            pen.setPen(QPen(QColor(color), 3))
            pen.setBrush(QColor(color) if filled else Qt.BrushStyle.NoBrush)
            pen.drawEllipse(point, radius, radius)

        circle(QPointF(), 238., '#e8a8c5')
        circle(QPointF(), 223., '#9ce6df')
        for pad in range(1, 9):
            point = _point(pad)
            circle(point, 22., '#ffe8f1', True)
            circle(point, 22., '#f4a9c8')
            pen.setPen(QColor('#72556a'))
            pen.drawText(QRectF(point.x()-15, point.y()-16, 30, 32), Qt.AlignmentFlag.AlignCenter, str(pad))
        now = self.time_seconds
        for i in range(bisect_right(self.times, now+1.35)):
            if self.tails[i]+.16 < now:
                continue
            onset = self.times[i]-now
            for note in self.events[i]['notes']:
                for route in note.get('routes', ()) if onset <= .8 else ():
                    if -onset > route['wait'] + route['duration'] + .08:
                        continue
                    path = QPainterPath()
                    steps = route['steps']
                    for j, step in enumerate(steps):
                        for k in range(17):
                            point = _track_point(step, k/16)
                            if j == k == 0:
                                path.moveTo(point)
                            else:
                                path.lineTo(point)
                    pen.setPen(QPen(QColor('#9b8dec'), 4))
                    pen.setBrush(Qt.BrushStyle.NoBrush)
                    pen.drawPath(path)
                    if -onset >= route['wait']:
                        position = min(1., (-onset-route['wait'])/route['duration'])
                        weights = route['weights'] or [1/len(steps)] * len(steps)
                        step_index = 0
                        while step_index < len(steps)-1 and position >= weights[step_index]:
                            position -= weights[step_index]
                            step_index += 1
                        circle(_track_point(steps[step_index], min(1., position/weights[step_index])), 9., '#b6a4ff', True)
                if onset < -.12-note.get('duration', 0):
                    continue
                distance = 238 * (1 - max(0, onset)/1.35*.76)
                circle(_point(note['pad'], distance), 20. if onset < .08 else 14., _COLORS[note['kind']], onset <= 0)


class ChartPreviewDialog(QDialog):
    def __init__(self, document, audio_url, background=None):
        super().__init__()
        from release_runtime import configure_fonts
        configure_fonts()
        self.setFont(QFont('Microsoft YaHei UI', 10))
        self.setWindowTitle('Mai Go!!!!! · MiaView 实时预览')
        self.resize(730, 760)
        self.setStyleSheet('''
            QDialog{background:qlineargradient(x1:0,y1:0,x2:1,y2:1,#fff8fc,#eefcfa);color:#5b4558}
            QLabel{color:#6b5564}
            QPushButton,QComboBox{padding:7px 15px;border-radius:10px;border:1px solid #efb4cc;background:#fff}
            QPushButton:hover{background:#ffe5f0;border-color:#f28eb6}
            QSlider::groove:horizontal{height:7px;border-radius:3px;background:#ecd9e4}
            QSlider::sub-page:horizontal{border-radius:3px;background:#f58bb9}
            QSlider::handle:horizontal{width:17px;margin:-5px 0;border-radius:8px;background:#77ddd6;border:2px solid #fff}
        ''')
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        title = QLabel(document['title'])
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setStyleSheet('font-size:22px;font-weight:700;color:#8c4668')
        layout.addWidget(title)
        self.surface = ChartSurface(document, background)
        layout.addWidget(self.surface, 1)
        self.position = QSlider(Qt.Orientation.Horizontal)
        self.position.setRange(0, 0)
        self.position.setAccessibleName('音频进度')
        layout.addWidget(self.position)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.play = QPushButton('播放')
        controls.addWidget(self.play)
        self.clock = QLabel('0:00 / 0:00')
        controls.addWidget(self.clock)
        controls.addStretch()
        speed = QComboBox()
        for value in (.5, .75, 1., 1.25):
            speed.addItem(f'{value:g}×', value)
        speed.setCurrentIndex(2)
        controls.addWidget(speed)
        layout.addWidget(QLabel('MiaView · Anon Stage · 轨迹与音频同步'))
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(.68)
        self.player.setAudioOutput(self.audio)
        self._clock_anchor = (0, monotonic())
        self.player.positionChanged.connect(self._update_position)
        self.player.durationChanged.connect(lambda duration: self.position.setMaximum(duration))
        self.player.playbackStateChanged.connect(self._playback_state)
        self.player.errorOccurred.connect(lambda _, error: self.clock.setText(error or '音频无法播放'))
        self.position.sliderReleased.connect(lambda: self.player.setPosition(self.position.value()))
        self.position.actionTriggered.connect(self._seek_on_click)
        self.play.clicked.connect(self._toggle)
        speed.currentIndexChanged.connect(lambda _: self.player.setPlaybackRate(speed.currentData()))
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self._paint_position)
        self.player.setSource(QUrl(audio_url))

    def _toggle(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _playback_state(self, state):
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self._clock_anchor = (self.player.position(), monotonic())
        self.play.setText('暂停' if playing else '播放')
        self.timer.start() if playing else self.timer.stop()

    def _update_position(self, position):
        self._clock_anchor = (position, monotonic())
        if not self.position.isSliderDown():
            self.position.setValue(position)
        def mmss(ms):
            seconds = ms//1000
            return f'{seconds//60}:{seconds%60:02}'
        self.clock.setText(f'{mmss(position)} / {mmss(self.player.duration())}')
        self.surface.set_time(position/1000)

    def _seek_on_click(self, _):
        if not self.position.isSliderDown():
            self.player.setPosition(self.position.sliderPosition())

    def _paint_position(self):
        position, observed = self._clock_anchor
        delta = min(.15, monotonic()-observed)*self.player.playbackRate()
        self.surface.set_time(position/1000+delta)

    def closeEvent(self, event):
        self.player.stop()
        super().closeEvent(event)
