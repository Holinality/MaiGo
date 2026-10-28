import QtQuick
import QtQuick.Layouts

Rectangle {
    id: gauge
    property real value: 0
    property real animatedValue: 0
    property color accent: "#72abe6"
    property string title: "GPU"
    property string detail: "—"
    implicitHeight: 225
    radius: 22
    color: "#a1f9faff"
    border.width: 1
    border.color: "#c9dfe3f0"
    onValueChanged: animatedValue = Math.max(0, Math.min(100, value || 0))
    Behavior on animatedValue { NumberAnimation { duration: 820; easing.type: Easing.OutCubic } }
    HoverHandler { id: hover }
    scale: hover.hovered ? 1.018 : 1
    Behavior on scale { SpringAnimation { spring: 4.8; damping: 0.34 } }
    ColumnLayout {
        anchors.centerIn: parent
        width: parent.width - 20
        spacing: 8
        Item {
            Layout.alignment: Qt.AlignHCenter
            implicitWidth: 112; implicitHeight: 112
            Layout.preferredWidth: 112; Layout.preferredHeight: 112
            scale: 1
            SequentialAnimation on scale {
                running: true; loops: Animation.Infinite
                NumberAnimation { to: 1.025; duration: 1700; easing.type: Easing.InOutSine }
                NumberAnimation { to: 0.985; duration: 1700; easing.type: Easing.InOutSine }
            }
            Canvas {
                id: canvas
                anchors.fill: parent
                onPaint: {
                    const ctx = getContext("2d")
                    ctx.reset()
                    const cx=width/2, cy=height/2, r=43
                    ctx.lineWidth=12; ctx.lineCap="round"
                    ctx.strokeStyle="#dfe4f1"; ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2); ctx.stroke()
                    ctx.strokeStyle=gauge.accent; ctx.beginPath(); ctx.arc(cx,cy,r,-Math.PI/2,-Math.PI/2+Math.PI*2*gauge.animatedValue/100); ctx.stroke()
                }
                Connections { target: gauge; function onAnimatedValueChanged() { canvas.requestPaint() } }
            }
            Text { anchors.centerIn: parent; text: Math.round(gauge.animatedValue) + "%"; color: "#31364b"; font.family: "Segoe UI"; font.pixelSize: 22; font.weight: Font.Bold }
        }
        Text { Layout.fillWidth: true; horizontalAlignment: Text.AlignHCenter; text: gauge.title; color: "#30364c"; font.family: "Microsoft YaHei UI"; font.pixelSize: 13; font.weight: Font.DemiBold }
        Text { Layout.fillWidth: true; horizontalAlignment: Text.AlignHCenter; text: gauge.detail; color: "#818aa0"; font.family: "Microsoft YaHei UI"; font.pixelSize: 10; elide: Text.ElideRight }
    }
}
