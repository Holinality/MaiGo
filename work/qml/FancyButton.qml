import QtQuick
import QtQuick.Controls
import "MaiGoTheme.js" as Theme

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
        color: !control.enabled ? "#9299ab" : control.primary ? "white" : control.danger ? "#d85f86" : Theme.secondary
        font.family: "Microsoft YaHei UI"
        font.pixelSize: 13
        font.weight: Font.DemiBold
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
    background: Rectangle {
        radius: 12
        border.width: 1
        border.color: !control.enabled ? "#e2e5ee" : control.primary ? "#5598b7" : control.danger ? "#f4c6d5" : Theme.line
        color: !control.enabled ? "#eef0f6" : control.primary ? (control.hovered ? Theme.pressed : Theme.accent)
                               : control.danger ? (control.hovered ? "#ffeaf1" : "#fff4f7")
                                                : (control.hovered ? "#def2fa" : "#fff8f8")
    }
    HoverHandler { id: disabledHover; enabled: !control.enabled; cursorShape: Qt.ForbiddenCursor }
    ToolTip.visible: !control.enabled && disabledHover.hovered
    ToolTip.delay: 300
    ToolTip.text: control.disabledReason
}
