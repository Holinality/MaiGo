import QtQuick
import QtQuick.Controls
import "MaiGoTheme.js" as Theme

Switch {
    id: control
    property string disabledReason: "当前状态下不可修改"
    implicitWidth: Math.max(100, contentItem.implicitWidth + indicator.implicitWidth + 14)
    implicitHeight: 36
    hoverEnabled: true
    opacity: enabled ? 1 : 0.58

    indicator: Rectangle {
        x: 0
        y: (control.height - height) / 2
        implicitWidth: 46
        implicitHeight: 25
        radius: height / 2
        color: !control.enabled ? "#62dfe8f2"
              : control.checked ? (control.hovered ? Theme.pressed : Theme.accent)
                                : (control.hovered ? "#b49aa8" : "#c8b6bf")
        border.width: 1
        border.color: control.checked ? "#458ea8" : "#b8a7b1"
        scale: control.down ? 0.96 : control.hovered ? 1.025 : 1
        Behavior on color { ColorAnimation { duration: 200; easing.type: Easing.OutCubic } }
        Behavior on scale { SpringAnimation { spring: 5.2; damping: 0.36 } }

        Rectangle {
            width: 19; height: 19; radius: 10
            y: 3
            x: control.checked ? parent.width - width - 3 : 3
            color: control.enabled ? "#faffffff" : "#d9ffffff"
            border.width: 1
            border.color: control.checked ? "#ffe5e8" : "#eee5ea"
            Behavior on x { SpringAnimation { spring: 5.8; damping: 0.38 } }
        }
    }

    contentItem: Text {
        text: control.text
        leftPadding: control.indicator.width + 12
        color: control.enabled ? Theme.secondary : "#9ba9b8"
        font.family: "Microsoft YaHei UI"
        font.pixelSize: 12
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }

    ToolTip.visible: !control.enabled && control.hovered
    ToolTip.delay: 300
    ToolTip.text: control.disabledReason
}
