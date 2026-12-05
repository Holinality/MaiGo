import QtQuick
import QtQuick.Controls
import "MaiGoTheme.js" as Theme

TextField {
    id: field
    implicitHeight: 43
    leftPadding: 14; rightPadding: 14
    topPadding: 0; bottomPadding: 0
    verticalAlignment: TextInput.AlignVCenter
    color: Theme.ink
    placeholderTextColor: Theme.secondary
    selectionColor: Theme.selection
    selectedTextColor: "white"
    font.family: "Microsoft YaHei UI"
    font.pixelSize: 12
    background: Rectangle {
        radius: 13
        color: field.activeFocus ? "#b7ffffff" : Theme.surface
        border.width: 1
        border.color: field.activeFocus ? Theme.focus : Theme.line
        Behavior on color { ColorAnimation { duration: 180 } }
        Behavior on border.color { ColorAnimation { duration: 180 } }
    }
}
