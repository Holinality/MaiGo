import QtQuick
import QtQuick.Controls

TextField {
    id: field
    implicitHeight: 43
    leftPadding: 14; rightPadding: 14
    topPadding: 0; bottomPadding: 0
    verticalAlignment: TextInput.AlignVCenter
    color: "#3f485f"
    placeholderTextColor: "#46566b"
    selectionColor: "#a8cbea"
    selectedTextColor: "white"
    font.family: "Microsoft YaHei UI"
    font.pixelSize: 12
    background: Rectangle {
        radius: 13
        color: field.activeFocus ? "#b7ffffff" : "#7ffbfcff"
        border.width: 1
        border.color: field.activeFocus ? "#8bb6df" : "#dce1ef"
        Behavior on color { ColorAnimation { duration: 180 } }
        Behavior on border.color { ColorAnimation { duration: 180 } }
    }
}
