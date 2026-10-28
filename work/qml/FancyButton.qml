import QtQuick
import QtQuick.Controls

Button {
    id: control
    property bool primary: false
    property bool danger: false
    property string disabledReason: "当前状态下不可用"
    implicitHeight: 39
    implicitWidth: Math.max(92, contentItem.implicitWidth + 30)
    hoverEnabled: true
    scale: enabled && down ? 0.965 : enabled && hovered ? 1.025 : 1
    opacity: enabled ? 1 : .42
    Behavior on scale { SpringAnimation { spring: 5.2; damping: 0.31 } }
    contentItem: Text {
        text: control.text
        color: !control.enabled ? "#9299ab" : control.primary ? "white" : control.danger ? "#d85f86" : "#535d76"
        font.family: "Microsoft YaHei UI"
        font.pixelSize: 13
        font.weight: Font.DemiBold
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
    background: Rectangle {
        radius: 12
        border.width: 1
        border.color: !control.enabled ? "#e2e5ee" : control.primary ? "#9cc7eb" : control.danger ? "#f4c6d5" : "#dce1ef"
        color: !control.enabled ? "#eef0f6" : control.primary ? (control.hovered ? "#5d9bda" : "#6faae4")
                               : control.danger ? (control.hovered ? "#ffeaf1" : "#fff4f7")
                                                : (control.hovered ? "#e9ecf8" : "#f5f6fc")
    }
    HoverHandler { id: disabledHover; enabled: !control.enabled; cursorShape: Qt.ForbiddenCursor }
    ToolTip.visible: !control.enabled && disabledHover.hovered
    ToolTip.delay: 300
    ToolTip.text: control.disabledReason
}
