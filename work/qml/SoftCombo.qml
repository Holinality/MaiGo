import QtQuick
import QtQuick.Controls

ComboBox {
    id: combo
    implicitHeight: 43
    leftPadding: 14; rightPadding: 34
    font.family: "Microsoft YaHei UI"
    font.pixelSize: 12
    contentItem: Text {
        leftPadding: 0
        text: combo.displayText
        color: combo.enabled ? "#3f485f" : "#969db0"
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
        font: combo.font
    }
    indicator: Canvas {
        x: combo.width-width-13; y: (combo.height-height)/2
        width: 12; height: 8
        onPaint: { const c=getContext("2d"); c.reset(); c.strokeStyle="#7e879e"; c.lineWidth=1.6; c.beginPath(); c.moveTo(1,1); c.lineTo(6,6); c.lineTo(11,1); c.stroke() }
    }
    background: Rectangle {
        radius: 13
        color: combo.enabled ? (combo.down ? "#a6e9ecf8" : "#7ffbfcff") : "#63f5f6fb"
        border.width: 1
        border.color: combo.activeFocus ? "#8bb6df" : "#dce1ef"
    }
    popup: Popup {
        y: combo.height + 5; width: combo.width; implicitHeight: contentItem.implicitHeight + 12
        padding: 6
        contentItem: ListView { clip:true; implicitHeight:contentHeight; model:combo.popup.visible?combo.delegateModel:null; currentIndex:combo.highlightedIndex; ScrollIndicator.vertical:ScrollIndicator{} }
        background: Rectangle { radius:14; color:"#f7f8ff"; border.width:1; border.color:"#dce1ef" }
    }
    delegate: ItemDelegate {
        width: combo.width-12; height: 36
        contentItem: Text { text:modelData; color:"#4b546c"; font:combo.font; verticalAlignment:Text.AlignVCenter; leftPadding:8 }
        background: Rectangle { radius:9; color:highlighted?"#e8eafd":"transparent" }
        highlighted: combo.highlightedIndex===index
    }
}
