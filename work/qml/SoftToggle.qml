import QtQuick
import QtQuick.Controls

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
              : control.checked ? (control.hovered ? "#5a9bd8" : "#6faae4")
                                : (control.hovered ? "#9bc8e8" : "#b8d5e9")
        border.width: 1
        border.color: control.checked ? "#8fc1ea" : "#c9ddeb"
        scale: control.down ? 0.96 : control.hovered ? 1.025 : 1
        Behavior on color { ColorAnimation { duration: 200; easing.type: Easing.OutCubic } }
        Behavior on scale { SpringAnimation { spring: 5.2; damping: 0.36 } }

        Rectangle {
            width: 19; height: 19; radius: 10
            y: 3
            x: control.checked ? parent.width - width - 3 : 3
            color: control.enabled ? "#faffffff" : "#d9ffffff"
            border.width: 1
            border.color: control.checked ? "#dff1ff" : "#d4e1eb"
            Behavior on x { SpringAnimation { spring: 5.8; damping: 0.38 } }
        }
    }

    contentItem: Text {
        text: control.text
        leftPadding: control.indicator.width + 12
        color: control.enabled ? "#56677d" : "#9ba9b8"
        font.family: "Microsoft YaHei UI"
        font.pixelSize: 12
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }

    ToolTip.visible: !control.enabled && control.hovered
    ToolTip.delay: 300
    ToolTip.text: control.disabledReason
}
