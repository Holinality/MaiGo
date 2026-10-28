import QtQuick
import QtQuick.Layouts

Rectangle {
    id: tile
    property string label: ""
    property string value: "—"
    implicitHeight: 76
    radius: 17
    color: "#b8f8f9ff"
    border.width: 1
    border.color: "#c9e2e5f1"
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 7
        Text { text: tile.label; color: "#858da4"; font.family: "Microsoft YaHei UI"; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
        Text { text: tile.value; color: "#343a50"; font.family: "Microsoft YaHei UI"; font.pixelSize: 14; font.weight: Font.DemiBold; Layout.fillWidth: true; elide: Text.ElideRight }
    }
}
