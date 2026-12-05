import QtQuick
import QtQuick.Controls
import "MaiGoTheme.js" as Theme

ComboBox {
    id: combo
    implicitHeight: 43
    leftPadding: 14; rightPadding: 34
    font.family: "Microsoft YaHei UI"
    font.pixelSize: 12

    function syncOptions(options, selectFirst) {
        if (JSON.stringify(model) === JSON.stringify(options))
            return
        const selected = currentIndex >= 0 ? currentValue : undefined
        model = options
        const index = selected === undefined ? -1 : indexOfValue(selected)
        currentIndex = index >= 0 ? index : selectFirst && count > 0 ? 0 : -1
    }

    contentItem: Text {
        leftPadding: 0
        text: combo.displayText
        color: combo.enabled ? Theme.ink : Theme.disabledText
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
        color: combo.enabled ? (combo.down ? "#beeeced6" : Theme.surface) : "#a6f3edef"
        border.width: 1
        border.color: combo.activeFocus ? Theme.focus : Theme.line
    }
    popup: Popup {
        y: combo.height + 5
        width: combo.width
        padding: 6
        implicitHeight: Math.min(276, contentItem.implicitHeight + 2 * padding)
        contentItem: ListView {
            clip: true
            implicitHeight: contentHeight
            model: combo.popup.visible ? combo.delegateModel : null
            currentIndex: combo.highlightedIndex
            ScrollIndicator.vertical: ScrollIndicator {}
        }
        background: Rectangle { radius:14; color:"#fffbfb"; border.width:1; border.color:Theme.line }
    }
    delegate: ItemDelegate {
        id: option
        required property var model
        required property int index
        width: ListView.view.width
        height: 36
        text: option.model[combo.textRole]
        highlighted: combo.highlightedIndex === index
        contentItem: Text {
            text: option.text
            color: Theme.ink
            font: combo.font
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            leftPadding: 8
            rightPadding: 8
        }
        background: Rectangle { radius:9; color:option.highlighted?"#d9f1fb":"transparent" }
        ToolTip.visible: option.hovered && contentItem.truncated
        ToolTip.delay: 600
        ToolTip.text: option.text
    }
}
