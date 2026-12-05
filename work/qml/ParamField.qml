import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "MaiGoTheme.js" as Theme

Rectangle {
    id: control
    signal userEdited()
    property alias text: editor.text
    property alias placeholderText: editor.placeholderText
    property string label: "参数"
    property string helpText: ""
    property string largeEffect: ""
    property string smallEffect: ""
    property bool integerOnly: false
    property bool pinned: false
    property real minimum: 0
    property real maximum: 10000000
    implicitHeight: 58
    radius: 15
    color: editor.activeFocus ? "#b7ffffff" : Theme.surface
    border.width: 1
    border.color: editor.activeFocus ? Theme.focus : Theme.line
    Behavior on color { ColorAnimation { duration: 180 } }
    Behavior on border.color { ColorAnimation { duration: 180 } }

    ColumnLayout {
        anchors.fill: parent
        anchors.leftMargin: 14; anchors.rightMargin: 28
        anchors.topMargin: 7; anchors.bottomMargin: 5
        spacing: 0
        Text {
            Layout.fillWidth: true
            text: control.label
            color: Theme.secondary
            font.family: "Microsoft YaHei UI"
            font.pixelSize: 9
            elide: Text.ElideRight
        }
        TextField {
            id: editor
            Layout.fillWidth: true; Layout.fillHeight: true
            leftPadding: 0; rightPadding: 0; topPadding: 0; bottomPadding: 0
            color: Theme.ink
            selectionColor: Theme.selection
            selectedTextColor: "white"
            font.family: "Segoe UI"
            font.pixelSize: 13
            verticalAlignment: TextInput.AlignVCenter
            validator: control.integerOnly ? intValidator : doubleValidator
            onTextEdited: control.userEdited()
            background: Item {}
        }
    }

    IntValidator { id: intValidator; bottom: Math.ceil(control.minimum); top: Math.floor(control.maximum) }
    DoubleValidator { id: doubleValidator; bottom: control.minimum; top: control.maximum; notation: DoubleValidator.StandardNotation }

    Canvas {
        id: corner
        anchors.top: parent.top; anchors.right: parent.right
        width: 28; height: 28
        onPaint: {
            const c=getContext("2d"); c.reset()
            c.fillStyle=control.pinned || helpMouse.containsMouse ? "#006e9c" : "#78a8bd"
            c.beginPath(); c.moveTo(width,0); c.lineTo(width,height); c.lineTo(0,0); c.closePath(); c.fill()
            c.fillStyle="#ffffff"; c.font="bold 10px Segoe UI"; c.textAlign="center"; c.fillText("?",19,11)
        }
        Connections { target: control; function onPinnedChanged(){ corner.requestPaint() } }
        Connections { target: helpMouse; function onContainsMouseChanged(){ corner.requestPaint() } }
        MouseArea {
            id: helpMouse
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.WhatsThisCursor
            onClicked: control.pinned = !control.pinned
        }
    }

    ToolTip {
        visible: helpMouse.containsMouse || control.pinned
        timeout: control.pinned ? -1 : 12000
        delay: helpMouse.containsMouse ? 260 : 0
        x: Math.min(control.width - width, control.width - 22)
        y: 30
        width: Math.min(300, Math.max(230, implicitWidth))
        contentItem: ColumnLayout {
            spacing: 5
            Text { Layout.fillWidth:true; text:control.label; color:"#3d4660"; font.family:"Microsoft YaHei UI"; font.pixelSize:12; font.weight:Font.DemiBold }
            Text { Layout.fillWidth:true; text:control.helpText; color:Theme.secondary; wrapMode:Text.Wrap; font.family:"Microsoft YaHei UI"; font.pixelSize:10 }
            Text { Layout.fillWidth:true; text:"调大："+control.largeEffect; color:"#7b6aa3"; wrapMode:Text.Wrap; font.family:"Microsoft YaHei UI"; font.pixelSize:10 }
            Text { Layout.fillWidth:true; text:"调小："+control.smallEffect; color:"#4f8a78"; wrapMode:Text.Wrap; font.family:"Microsoft YaHei UI"; font.pixelSize:10 }
            Text { Layout.fillWidth:true; visible:control.pinned; text:"再次点击右上角可关闭"; color:Theme.secondary; font.family:"Microsoft YaHei UI"; font.pixelSize:9 }
        }
        background: Rectangle { radius:14; color:"#f4ffffff"; border.width:1; border.color:"#d9ddf0" }
    }
}
