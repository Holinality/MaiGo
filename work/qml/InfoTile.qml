import QtQuick
import QtQuick.Layouts
import "MaiGoTheme.js" as Theme

Rectangle {
    id: tile
    property string label: ""
    property string value: "—"
    implicitHeight: 76
    radius: 17
    color: "#cdfffbfa"
    border.width: 1
    border.color: "#bbdfcfd5"
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 7
        Text { text: tile.label; color: Theme.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
        Text { text: tile.value; color: Theme.ink; font.family: "Microsoft YaHei UI"; font.pixelSize: 14; font.weight: Font.DemiBold; Layout.fillWidth: true; elide: Text.ElideRight }
    }
}
