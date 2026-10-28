import QtQuick

Rectangle {
    id: card
    property bool interactive: false
    property color tint: "#66ffffff"
    property real cardRadius: 24
    radius: cardRadius
    color: tint
    border.width: 1
    border.color: "#d9ffffff"
    antialiasing: true
    y: interactive && hover.hovered ? -3 : 0
    scale: interactive && hover.hovered ? 1.006 : 1
    Behavior on y { SpringAnimation { spring: 4.1; damping: 0.32 } }
    Behavior on scale { SpringAnimation { spring: 4.4; damping: 0.34 } }
    Rectangle {
        anchors.fill: parent
        anchors.margins: 1
        radius: Math.max(0, card.cardRadius - 1)
        gradient: Gradient {
            orientation: Gradient.Vertical
            GradientStop { position: 0.0; color: "#20ffffff" }
            GradientStop { position: 0.42; color: "#10ffffff" }
            GradientStop { position: 1.0; color: "#06f1f4ff" }
        }
    }
    Rectangle {
        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
        anchors.leftMargin: card.cardRadius; anchors.rightMargin: card.cardRadius
        height: 1; color: "#d9ffffff"
    }
    HoverHandler { id: hover; enabled: card.interactive }
}
