import QtQuick
import QtQuick.Controls

ScrollBar {
    id: control
    implicitWidth: 11
    implicitHeight: 11
    padding: 3
    policy: ScrollBar.AsNeeded
    minimumSize: 0.08

    contentItem: Rectangle {
        implicitWidth: 5
        implicitHeight: 70
        radius: width / 2
        color: control.pressed ? "#5595d3" : control.hovered ? "#78afe1" : "#9bc3e6"
        opacity: control.active || control.hovered ? 0.9 : 0.48
        scale: control.pressed ? 1.12 : 1
        Behavior on color { ColorAnimation { duration: 180; easing.type: Easing.OutCubic } }
        Behavior on opacity { NumberAnimation { duration: 220; easing.type: Easing.OutCubic } }
        Behavior on scale { SpringAnimation { spring: 5; damping: 0.42 } }
    }

    background: Rectangle {
        implicitWidth: 9
        radius: width / 2
        color: control.hovered || control.pressed ? "#35ffffff" : "transparent"
        Behavior on color { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }
    }
}
