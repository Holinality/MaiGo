import QtQuick

Rectangle {
    id: pill
    property alias text: label.text
    property color textColor: "#687188"
    property color fillColor: "#c9ffffff"
    implicitWidth: label.implicitWidth + 22
    implicitHeight: 30
    radius: height / 2
    color: fillColor
    border.width: 1
    border.color: "#dcffffff"
    Text {
        id: label
        anchors.centerIn: parent
        color: pill.textColor
        font.family: "Microsoft YaHei UI"
        font.pixelSize: 11
        elide: Text.ElideRight
    }
}
