import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window
import "MaiGoTheme.js" as Theme

ApplicationWindow {
    id: root
    width: 1440; height: 900
    minimumWidth: 1080; minimumHeight: 700
    visible: true
    title: st.release_name || "MaiGo!!!!! v0.6.1"
    color: "#fff8f6"
    property int page: 0
    property bool formLoaded: false
    property bool formDirty: false
    property string toastText: ""
    property bool toastError: false
    property var st: backend.status || ({})
    property var gameVersionOptions: ["目标游戏版本 · 实验 · 不指定"]
    property var sys: backend.system || ({})
    property var gpu: sys.gpu || ({})
    property var host: sys.system || ({})
    property var modelInfo: (v5.overview||{}).model || ({})
    property var dataInfo: (v5.overview||{}).data || ({})
    property var v3: st.v3 || ({})
    property var v5: st.v5 || st.v4 || ({})
    readonly property string generationCheckpoint: genWeights.currentValue || ""
    property bool generationEngineExplicit: false
    property bool generationCheckpointExplicit: false
    property string currentTrainingLog: v5.log || (v5.progress && Object.keys(v5.progress).length ? JSON.stringify(v5.progress,null,2) : v3.log || "尚无日志。")
    property bool showLegacyTraining: false
    property var progress: v3.progress || ({})
    property var config: v3.config || ({})
    property var generation: st.generation || ({})
    readonly property var savedPair: st.preview_pair || ({})
    property bool compareRequested: Qt.application.arguments.indexOf("--compare") >= 0
    function loadComparison() {
        if (!savedPair.album || generation.active) return
        const selected = genWeights.indexOfValue(savedPair.checkpoint)
        const engine = checkpointBox.indexOfValue("v5-transformer")
        if (selected >= 0 && engine >= 0 && !savedPair.verified_input) {
            generationEngineExplicit = true
            generationCheckpointExplicit = true
            checkpointBox.currentIndex = engine
            genWeights.currentIndex = selected
        }
        const input = savedPair.verified_input || savedPair
        if (input.preferred_checkpoint && !generationEngineExplicit && !generationCheckpointExplicit) {
            const choice = genWeights.indexOfValue(input.preferred_checkpoint)
            if (choice >= 0 && engine >= 0) {
                checkpointBox.currentIndex = engine
                genWeights.currentIndex = choice
                generationEngineExplicit = true
                generationCheckpointExplicit = true
            }
        }
        audioField.text = input.audio
        chartField.text = input.source
        outputField.text = ""
        sectionsField.text = ""
        chartTypeBox.currentIndex = 0
        modeBox.currentIndex = 1
        difficultyBox.currentIndex = savedPair.difficulty - 2
        levelField.text = String(savedPair.level)
        bpmField.text = String(savedPair.bpm)
        offsetField.text = savedPair.verified_input ? "" : String(savedPair.offset)
        seedField.text = String(savedPair.seed)
        gameVersionBox.currentIndex = 0
        planningBox.currentIndex = 0
        compareRequested = false
        root.page = 2
    }
    // An optional original input is separate from the historical preview.
    // Switch defaults only while the corresponding fields are still untouched.
    function syncComparisonOffset(mode) {
        const input = savedPair && savedPair.verified_input
        if (!input || !audioField || !chartField || !offsetField ||
                audioField.text !== input.audio || chartField.text !== input.source) return
        if (mode === 0 && !offsetField.text.trim()) offsetField.text = String(savedPair.offset)
        else if (mode === 1 && offsetField.text.trim() === String(savedPair.offset)) offsetField.text = ""
    }
    property var tools: st.tools || ({})
    property bool stopArmed: false
    property bool legacyBusy: !!generation.active || ((st.training || {}).state === "running") || ((st.training || {}).state === "paused")
    property bool startAvailable: backend.connected && !backend.actionPending && !v3.active && !v5.active && !legacyBusy
    property bool cacheReady: !!(v3.cache && v3.cache.complete && v3.cache.semantic_structure === "allin1-1.1.0-harmonix-fold0-mct-torch-na")
    property bool checkpointReady: !!v3.checkpoint

    function n(v, digits) { return v === undefined || v === null || isNaN(Number(v)) ? "—" : Number(v).toFixed(digits || 0) }
    function pct(v) { return Math.max(0, Math.min(100, Number(v || 0))) }
    function scrollLogToBottom(view) {
        Qt.callLater(function() {
            const flick=view ? view.contentItem : null
            if (flick) flick.contentY=Math.max(0, flick.contentHeight-flick.height)
        })
    }
    function trainingFraction() {
        if ((progress.stage || "") === "cache") {
            const cacheTotal=Math.max(1, Number(progress.batches || 1))
            return Math.max(0, Math.min(1, Number(progress.batch || 0) / cacheTotal))
        }
        const epochs=Math.max(1, Number(progress.epochs || config.epochs || 1))
        const epoch=Math.max(1, Number(progress.epoch || 1))
        const batches=Math.max(1, Number(progress.batches || 1))
        const batch=Math.max(0, Math.min(batches, Number(progress.batch || 0)))
        return Math.max(0, Math.min(1, ((epoch - 1) + batch / batches) / epochs))
    }
    function stageEta() {
        if ((progress.stage || "") !== "cache") return progress.eta_seconds
        const done=Number(progress.batch || 0), total=Number(progress.batches || 0), spent=Number(progress.elapsed_seconds || 0)
        return done > 0 && total > done ? spent * (total - done) / done : null
    }
    function armStop() {
        if (stopArmed) { stopArmed=false; backend.v3Action("stop"); return }
        stopArmed=true; stopConfirmTimer.restart(); showToast("为防误触，请在 4 秒内再次点击“确认停止”", false)
    }
    function v3Values() {
        return {source:sourceField.text,batch_size:Number(batchField.text),gradient_accumulation:Number(accumField.text),
            epochs:Number(epochField.text),learning_rate:Number(lrField.text),window_seconds:Number(windowField.text),
            max_tokens:Number(tokensField.text),num_workers:Number(workersField.text),hours:Number(hoursField.text),
            weight_decay:Number(decayField.text),clip_grad_norm:Number(clipField.text),compile:compileBox.checked}
    }
    function loadV3Form() {
        if (!config || Object.keys(config).length===0) return
        formLoaded=false
        sourceField.text=config.source!==undefined?String(config.source):""
        batchField.text=config.batch_size!==undefined?String(config.batch_size):""
        accumField.text=config.gradient_accumulation!==undefined?String(config.gradient_accumulation):""
        epochField.text=config.epochs!==undefined?String(config.epochs):""
        lrField.text=config.learning_rate!==undefined?String(config.learning_rate):""
        windowField.text=config.window_seconds!==undefined?String(config.window_seconds):""
        tokensField.text=config.max_tokens!==undefined?String(config.max_tokens):""
        workersField.text=config.num_workers!==undefined?String(config.num_workers):""
        hoursField.text=config.hours!==undefined?String(config.hours):""
        decayField.text=config.weight_decay!==undefined?String(config.weight_decay):""
        clipField.text=config.clip_grad_norm!==undefined?String(config.clip_grad_norm):""
        compileBox.checked=!!config.compile
        formDirty=false; formLoaded=true
    }
    function elapsed(seconds) {
        if (seconds === undefined || seconds === null || !isFinite(seconds)) return "—"
        seconds = Math.max(0, Math.round(seconds)); const h=Math.floor(seconds/3600), m=Math.floor(seconds%3600/60), s=seconds%60
        return h ? h+"时 "+m+"分" : m+"分 "+s+"秒"
    }
    function pick(kind, field) { const path=backend.pickPath(kind); if(path) field.text=path }
    function loadGameVersions() {
        const choices=["目标游戏版本 · 实验 · 不指定"].concat(st.game_versions||[])
        if (JSON.stringify(choices)!==JSON.stringify(gameVersionOptions)) gameVersionOptions=choices
    }
    readonly property string generationEngine: checkpointBox.currentValue || ""
    readonly property bool generationNeedsMertDir: generationEngine==="v5-transformer" && genWeights.currentIndex>=0
                                                   && !!genWeights.model[genWeights.currentIndex].mert_local_model_sha256
    readonly property bool generationMertReady: !generationNeedsMertDir || genMertModel.text.trim().length>0
    function syncGenerationOptions() {
        const engines = (v5.generation_engines || []).filter(entry =>
            entry && (entry.kind === "v5" || entry.kind === "v5-transformer"))
        checkpointBox.syncOptions(engines, true)
        genWeights.syncOptions(v5.generation_checkpoints || [], false)
        if (!generation.active) {
            if (!generationEngineExplicit) {
                const engineIndex=checkpointBox.indexOfValue(v5.default_generation_engine || "v5")
                if (engineIndex>=0) checkpointBox.currentIndex=engineIndex
            }
            if (!generationCheckpointExplicit && v5.default_generation_checkpoint) {
                const modelIndex=genWeights.indexOfValue(v5.default_generation_checkpoint)
                if (modelIndex>=0) genWeights.currentIndex=modelIndex
            }
        }
    }
    function generationValues() {
        const engine=generationEngine
        const values={engine:engine,mode:modeBox.currentIndex===0?"audio":"fit",audio:audioField.text,source:chartField.text,output:outputField.text,sections:sectionsField.text,difficulty:difficultyBox.currentIndex+2,level:Number(levelField.text),bpm:bpmField.text,offset:offsetField.text,chart_type:chartTypeBox.currentIndex===0?"dx":"standard",checkpoint:engine==="v5-transformer"?root.generationCheckpoint:null}
        if (generationNeedsMertDir) values.mert_model=genMertModel.text.trim()
        if (engine==="v5" || engine==="v5-transformer") {
            values.planning_mode=["accent-first","joint","when-what-where","song-workload","locked-when"][Math.max(0,planningBox.currentIndex)]
            values.seed=seedField.text.trim() || null
            if (gameVersionBox.currentIndex>0) values.game_version=gameVersionBox.currentIndex-1
        }
        return values
    }
    function musicStudioValues() {
        const values = musicLabelValues()
        if (generationEngine === "v5-transformer") {
            values.use_dual = true
            values.chart_type = chartTypeBox.currentIndex === 0 ? "dx" : "standard"
            values.checkpoint = root.generationCheckpoint
            if (generationNeedsMertDir) values.mert_model = genMertModel.text.trim()
        }
        return values
    }
    function musicLabelValues() {
        const fit = modeBox.currentIndex === 1
        const values = {mode: fit ? "fit" : "audio", audio: audioField.text, output: outputField.text,
                        sections: sectionsField.text, difficulty: difficultyBox.currentIndex + 2,
                        level: levelField.text}
        if (fit) values.source = chartField.text
        else {
            values.bpm = bpmField.text
            values.offset = offsetField.text
        }
        return values
    }
    function showToast(text, error) {
        toastText=text; toastError=error; toastBox.visible=true; toastAnim.restart(); toastTimer.restart()
    }

    Rectangle {
        id: backdrop
        anchors.fill: parent
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: "#e2f4fc" }
            GradientStop { position: 0.46; color: "#fffaf6" }
            GradientStop { position: 1.0; color: "#fae9ef" }
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            id: sidebar
            Layout.preferredWidth: 248
            Layout.fillHeight: true
            color: "#75fffbf9"
            border.width: 1; border.color: "#d4c9c0c9"
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 15
                spacing: 6
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.topMargin: 10
                    Layout.bottomMargin: 18
                    Layout.leftMargin: 11
                    spacing: 5
                    Image {
                        Layout.preferredWidth: 177; Layout.preferredHeight: 62
                        source: "../assets/maigo-wordmark.png"
                        fillMode: Image.PreserveAspectFit; horizontalAlignment: Image.AlignLeft
                        mipmap: true
                        Accessible.role: Accessible.Graphic
                        Accessible.name: st.app_name || "MaiGo!!!!!"
                    }
                    Text { text: "V5  /  v"+(root.v5.version||"0.6.1"); color: Theme.secondary; font.family: "Segoe UI"; font.pixelSize: 11; font.letterSpacing: 1 }
                }
                Repeater {
                    model: ["概览与资源", "训练工作台", "谱面生成 / 修改", "运行日志"]
                    delegate: Rectangle {
                        required property int index; required property string modelData
                        Layout.fillWidth: true; implicitHeight: 44; radius: 13
                        color: root.page===index ? Theme.activeSurface : navHover.hovered ? "#b0ffffff" : "transparent"
                        border.width: root.page===index ? 1 : 0; border.color: "#95cbde"
                        scale: navMouse.pressed ? .975 : 1
                        Behavior on color { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }
                        Behavior on scale { SpringAnimation { spring: 5; damping: .34 } }
                        Row { anchors.verticalCenter: parent.verticalCenter; anchors.left: parent.left; anchors.leftMargin: 14; spacing: 12
                            Rectangle { width: 8; height: 8; radius: 4; color: root.page===index ? Theme.accent : "#aa94a2" }
                            Text { text: modelData; color: root.page===index ? Theme.ink : Theme.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                        }
                        HoverHandler { id: navHover }
                        MouseArea { id: navMouse; anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.page=index }
                    }
                }
                Item { Layout.fillHeight: true }
                GlassCard {
                    Layout.fillWidth: true; implicitHeight: 92; cardRadius: 18; tint: "#66ffffff"
                    ColumnLayout { anchors.fill: parent; anchors.margins: 13; spacing: 6
                        Row { spacing: 8
                            Rectangle { width: 9; height: 9; radius: 5; color: backend.connected ? "#55c99b" : "#e8698d" }
                            Text { text: backend.connected ? "本地服务已连接" : "正在连接本地服务"; color: "#555f77"; font.family: "Microsoft YaHei UI"; font.pixelSize: 11 }
                        }
                        Text { text: (host.hostname || "本机") + " · " + (host.os || "Windows"); color: "#858da3"; font.family: "Segoe UI"; font.pixelSize: 10; elide: Text.ElideRight; Layout.fillWidth: true }
                        Text { text: "看门狗：已关闭"; color: "#9a8390"; font.family: "Microsoft YaHei UI"; font.pixelSize: 10 }
                    }
                }
            }
        }

        Item {
            Layout.fillWidth: true; Layout.fillHeight: true
            ColumnLayout {
                anchors.fill: parent; spacing: 0
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 82
                    color: "#4dffffff"; border.width: 1; border.color: "#72ffffff"
                    RowLayout {
                        objectName: "dashboardHeader"
                        anchors.top: parent.top; anchors.bottom: parent.bottom
                        x: root.page===0 ? overviewScroll.x + overviewGrid.x : 30
                        width: root.page===0 ? overviewGrid.width : parent.width - 60
                        ColumnLayout { spacing: 2
                            Text { text: ["概览与资源","训练工作台","谱面生成 / 修改","运行日志"][root.page]; color: Theme.ink; font.family: "Microsoft YaHei UI"; font.pixelSize: 22; font.weight: Font.Bold }
                            Text { text: st.release_name || root.title; color: Theme.secondary; font.family: "Segoe UI"; font.pixelSize: 12 }
                        }
                        Item { Layout.fillWidth: true }
                        Pill { text: backend.connected ? "●  已同步" : "●  连接中"; textColor: backend.connected ? "#4e9c81" : "#c2768c" }
                    }
                }

                StackLayout {
                    id: pages
                    currentIndex: root.page
                    Layout.fillWidth: true; Layout.fillHeight: true
                    transform: Translate { id: pageShift; x: 0 }
                    onCurrentIndexChanged: pageSwitch.restart()
                    ParallelAnimation {
                        id: pageSwitch
                        NumberAnimation { target: pages; property: "opacity"; from: .2; to: 1; duration: 380; easing.type: Easing.OutCubic }
                        NumberAnimation { target: pageShift; property: "x"; from: 20; to: 0; duration: 480; easing.type: Easing.OutBack }
                    }

                    // Model overview
                    Item {
                        ScrollView {
                            id: overviewScroll
                            objectName: "overviewScroll"
                            anchors.fill: parent; anchors.margins: 26; clip: true
                            contentWidth: availableWidth
                            contentHeight: overviewGrid.implicitHeight + 6
                            ScrollBar.vertical: SoftScrollBar {
                                objectName: "overviewScrollbar"
                                visible: overviewScroll.contentHeight > overviewScroll.availableHeight
                                x: overviewScroll.width - width
                                y: 0
                                height: overviewScroll.availableHeight
                            }
                            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                            Item {
                                width: overviewScroll.availableWidth
                                height: overviewScroll.contentHeight
                                GridLayout {
                                    id: overviewGrid
                                    objectName: "overviewGrid"
                                    width: Math.min(parent.width, 1480)
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    columns: width < 1040 ? 1 : 2
                                    columnSpacing: 16
                                    rowSpacing: 18
                                    GlassCard {
                                        objectName: "overviewHero"
                                        Layout.fillWidth: true; Layout.columnSpan: overviewGrid.columns
                                        implicitHeight: 152; tint: "#f1faff"; clip: true
                                        ColumnLayout {
                                            anchors.left: parent.left; anchors.leftMargin: 28; anchors.verticalCenter: parent.verticalCenter
                                            width: parent.width - 56; spacing: 9
                                            Text { text: root.title; color: Theme.ink; font.family: "Segoe UI"; font.pixelSize: 28; font.weight: Font.Bold }
                                            Text { Layout.fillWidth: true; wrapMode: Text.Wrap; text: "V5 上下文 Transformer · 标准谱与 DX 谱"; color: Theme.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                                            Pill { visible: !!modelInfo.parameters; text: "基线 "+root.n(modelInfo.parameters/1000000,2)+"M 参数"; textColor: Theme.accent; fillColor: "#efffffff" }
                                        }
                                    }
                                    RowLayout {
                                        objectName: "resourceHeading"
                                        Layout.fillWidth:true; Layout.columnSpan: overviewGrid.columns; spacing:16
                                        Text { text:"系统资源"; color:Theme.ink; font.family:"Microsoft YaHei UI"; font.pixelSize:19; font.weight:Font.Bold }
                                        Item { Layout.fillWidth:true }
                                        Text { text:(host.hostname||"本机")+" · "+(host.os||"Windows"); color:"#7d859c"; font.family:"Segoe UI"; font.pixelSize:11 }
                                    }
                                    GlassCard {
                                        objectName: "resourceUsageCard"
                                        Layout.fillWidth:true; Layout.fillHeight:true; Layout.preferredWidth:1.62
                                        implicitHeight: usageContent.implicitHeight + 40
                                        ColumnLayout { id: usageContent; anchors.fill:parent; anchors.margins:20; spacing:14
                                            RowLayout { Layout.fillWidth:true; Text{text:"实时占用";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:15;font.weight:Font.DemiBold} Item{Layout.fillWidth:true} Pill{text:host.cpu_name||"CPU"} Pill{text:gpu.name||"NVIDIA GPU"} }
                                            RowLayout { Layout.fillWidth:true; spacing:13
                                                GaugeRing { Layout.fillWidth:true; value:gpu.utilization||0; accent:"#72abe6"; title:"GPU 核心"; detail:"瞬时计算负载" }
                                                GaugeRing { Layout.fillWidth:true; value:gpu.memory_total_mb ? gpu.memory_used_mb/gpu.memory_total_mb*100:0; accent:"#79dbe8"; title:"GPU 显存"; detail:root.n((gpu.memory_used_mb||0)/1024,1)+" / "+root.n((gpu.memory_total_mb||0)/1024,1)+" GB" }
                                                GaugeRing { Layout.fillWidth:true; value:host.cpu_percent||0; accent:"#78ddb7"; title:"CPU"; detail:"1 秒采样负载" }
                                                GaugeRing { Layout.fillWidth:true; value:host.memory_percent||0; accent:"#f0a8d0"; title:"系统内存"; detail:root.n(host.memory_used_gb,1)+" / "+root.n(host.memory_total_gb,1)+" GB" }
                                            }
                                            Item { Layout.fillHeight: true }
                                        }
                                    }
                                    GlassCard {
                                        objectName: "hardwareDetailsCard"
                                        Layout.fillWidth:true; Layout.fillHeight:true; Layout.preferredWidth:.78
                                        implicitHeight: hardwareContent.implicitHeight + 40
                                        ColumnLayout { id: hardwareContent; anchors.fill:parent; anchors.margins:20; spacing:13
                                            RowLayout {Layout.fillWidth:true;Text{text:"硬件详情";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:15;font.weight:Font.DemiBold} Item{Layout.fillWidth:true} Pill{text:"Driver "+(gpu.driver||"—")} }
                                            GridLayout { columns:2; Layout.fillWidth:true; rowSpacing:11; columnSpacing:11
                                                InfoTile{Layout.fillWidth:true;label:"GPU 温度";value:root.n(gpu.temperature_c,0)+" °C"}
                                                InfoTile{Layout.fillWidth:true;label:"GPU 功耗";value:root.n(gpu.power_w,1)+" W"}
                                                InfoTile{Layout.fillWidth:true;label:"核心频率";value:root.n(gpu.clock_mhz,0)+" MHz"}
                                                InfoTile{Layout.fillWidth:true;label:"CPU 核心";value:(host.cpu_cores||"—")+"C / "+(host.cpu_threads||"—")+"T"}
                                                InfoTile{Layout.fillWidth:true;label:"磁盘占用";value:root.n(host.disk_percent,0)+"% · "+root.n((host.disk_total_gb||0)-(host.disk_used_gb||0),0)+" GB 空闲"}
                                                InfoTile{Layout.fillWidth:true;label:"Python";value:host.python||"—"}
                                            }
                                            Item { Layout.fillHeight: true }
                                        }
                                    }
                                    GlassCard {
                                        objectName: "modelArchitectureCard"
                                        Layout.fillWidth: true; Layout.fillHeight: true; Layout.preferredWidth: 1.62
                                        implicitHeight: architectureContent.implicitHeight + 40
                                        ColumnLayout { id: architectureContent; anchors.fill: parent; anchors.margins: 20; spacing: 13
                                            RowLayout { Layout.fillWidth: true; Text { text: modelInfo.name||(backend.connected?"V5 配置规划器":"正在读取模型"); color: Theme.ink; font.family: "Microsoft YaHei UI"; font.pixelSize: 15; font.weight: Font.DemiBold } Item{Layout.fillWidth:true} Pill{visible:!!modelInfo.parameters;text:root.n(modelInfo.parameters,0)+" 参数"} }
                                            GridLayout { columns: 4; rowSpacing: 11; columnSpacing: 11; Layout.fillWidth: true
                                                InfoTile { Layout.fillWidth: true; label:"音频输入特征"; value:root.n(modelInfo.input_features,0) }
                                                InfoTile { Layout.fillWidth: true; label:"隐藏层宽度"; value:root.n(modelInfo.hidden_width,0) }
                                                InfoTile { Layout.fillWidth: true; label:"规划输出特征"; value:root.n(modelInfo.plan_outputs,0) }
                                                InfoTile { Layout.fillWidth: true; label:"风险输入特征"; value:root.n(modelInfo.risk_inputs,0) }
                                                InfoTile { Layout.fillWidth: true; label:"风险隐藏宽度"; value:modelInfo.risk_hidden||"96 / 64" }
                                                InfoTile { Layout.fillWidth: true; label:"Precision"; value:modelInfo.precision||"—" }
                                                InfoTile { Layout.fillWidth: true; label:"训练样本"; value:root.n((dataInfo.splits||{}).train,0) }
                                                InfoTile { Layout.fillWidth: true; label:"验证样本"; value:root.n((dataInfo.splits||{}).validation,0) }
                                            }
                                            Item { Layout.fillHeight: true }
                                        }
                                    }
                                    GlassCard {
                                        objectName: "modelStatusCard"
                                        Layout.fillWidth: true; Layout.fillHeight: true; Layout.preferredWidth: .78
                                        implicitHeight: modelStatusContent.implicitHeight + 40
                                        ColumnLayout { id: modelStatusContent; anchors.fill: parent; anchors.margins: 20; spacing: 12
                                            RowLayout { Layout.fillWidth:true; Text{text:"模型与状态";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:15;font.weight:Font.DemiBold} Item{Layout.fillWidth:true} Pill{text:"V5"} }
                                            InfoTile { Layout.fillWidth:true; label:"模型名称"; value:modelInfo.name||"—" }
                                            InfoTile { Layout.fillWidth:true; label:"基线检查点"; value:modelInfo.checkpoint||(backend.connected?"尚无训练检查点":"正在读取") }
                                            InfoTile { Layout.fillWidth:true; label:"生成链路"; value:modelInfo.generation_note||"等待 V5 信息" }
                                            Item { Layout.fillHeight: true }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // V3 training
                    Item {
                        ScrollView { id: trainingScroll; anchors.fill:parent;anchors.margins:26;clip:true;contentWidth:availableWidth
                            ScrollBar.vertical: SoftScrollBar {}
                            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                            ColumnLayout { width:trainingScroll.availableWidth;spacing:14
                                V4TrainingPanel {Layout.fillWidth:true;controller:backend;status:root.v5;otherBusy:!!root.v3.active||!!root.legacyBusy||!backend.connected||!!backend.actionPending;defaultSource:root.config.source||"";defaultCache:root.config.cache||""}
                                FancyButton {visible:false;text:root.showLegacyTraining?"收起旧 V3 对照训练":"展开旧 V3 对照训练";onClicked:root.showLegacyTraining=!root.showLegacyTraining}
                                RowLayout {Layout.fillWidth:true;visible:root.showLegacyTraining;Text{text:"旧 V3 对照训练";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:19;font.weight:Font.Bold} Item{Layout.fillWidth:true} Pill{text:v3.active?"运行中":(progress.state||"未运行");textColor:v3.active?"#459676":"#887d91"} }
                                RowLayout {Layout.fillWidth:true;spacing:14;visible:root.showLegacyTraining
                                    GlassCard {Layout.fillWidth:true;Layout.preferredWidth:1.55;implicitHeight:768
                                        ColumnLayout {anchors.fill:parent;anchors.margins:20;spacing:10
                                            Text{text:"TRAINING CONFIGURATION";color:"#6d9fd5";font.family:"Segoe UI";font.pixelSize:9;font.letterSpacing:1.7}
                                            RowLayout{Layout.fillWidth:true
                                                Text{text:"数据与学习参数";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:15;font.weight:Font.DemiBold}
                                                Item{Layout.fillWidth:true}
                                                Pill{text:"等效 Batch "+((Number(batchField.text)||0)*(Number(accumField.text)||0))}
                                                Pill{text:root.formDirty?"参数未保存":"参数已同步";textColor:root.formDirty?"#c08062":"#4e9c81"}
                                            }
                                            Rectangle {Layout.fillWidth:true;implicitHeight:54;radius:14;color:"#b8f0f2ff";border.width:1;border.color:"#dce1f5";Text{anchors.fill:parent;anchors.margins:12;text:"连续结构计划监督 · 完整动态无理由独立整谱验收 · 新缓存与旧版权重严格隔离";wrapMode:Text.Wrap;color:Theme.secondary;font.family:"Microsoft YaHei UI";font.pixelSize:11;verticalAlignment:Text.AlignVCenter}}
                                            RowLayout {
                                                Layout.fillWidth: true
                                                spacing: 9
                                                SoftField {
                                                    id: sourceField
                                                    Layout.fillWidth: true
                                                    placeholderText: "官谱目录"
                                                    enabled: !v3.active
                                                    onTextEdited: root.formDirty=true
                                                }
                                                FancyButton {
                                                    text: "选择文件夹"
                                                    implicitHeight: 43
                                                    implicitWidth: 116
                                                    enabled: !v3.active
                                                    disabledReason: "任务运行期间不能更换训练数据目录"
                                                    onClicked: {
                                                        const picked=backend.pickPath("source_dir")
                                                        if (picked) {
                                                            sourceField.text=picked
                                                            root.formDirty=true
                                                        }
                                                    }
                                                }
                                            }
                                            GridLayout {columns:4;Layout.fillWidth:true;rowSpacing:9;columnSpacing:9
                                                ParamField{id:batchField;Layout.fillWidth:true;enabled:!v3.active;label:"Batch size";integerOnly:true;onUserEdited:root.formDirty=true;helpText:"每次前向/反向实际放入显存的样本数。有效 Batch = 本值 × 梯度累积。";largeEffect:"吞吐通常更高、梯度更稳，但显存占用明显增加，过大会直接 OOM。";smallEffect:"更省显存、更新更频繁，但梯度噪声和单轮耗时可能增加。"}
                                                ParamField{id:accumField;Layout.fillWidth:true;enabled:!v3.active;label:"梯度累积";integerOnly:true;onUserEdited:root.formDirty=true;helpText:"累计若干小批次后再更新一次权重，用时间换显存。";largeEffect:"有效 Batch 增大、更新更稳，但每次权重更新等待更久。";smallEffect:"参数更新更频繁；过小可能使训练波动增大。"}
                                                ParamField{id:epochField;Layout.fillWidth:true;enabled:!v3.active;label:"总轮数（Epoch）";integerOnly:true;onUserEdited:root.formDirty=true;helpText:"完整遍历训练集的次数。";largeEffect:"有机会学习得更充分，但耗时增加并可能过拟合。";smallEffect:"训练更快，但可能欠拟合、结构规律尚未学稳。"}
                                                ParamField{id:lrField;Layout.fillWidth:true;enabled:!v3.active;label:"学习率";onUserEdited:root.formDirty=true;helpText:"控制每次优化更新的步幅，是最敏感的训练参数之一。";largeEffect:"收敛更快但容易震荡、损失爆炸或破坏已有能力。";smallEffect:"更稳定，但收敛慢，过小会几乎学不动。"}
                                                ParamField{id:windowField;Layout.fillWidth:true;enabled:!v3.active;label:"切片长度（秒）";onUserEdited:root.formDirty=true;helpText:"每个训练样本覆盖的音频与谱面时间范围。";largeEffect:"能看到更长段落结构，但样本更重、显存和计算增加。";smallEffect:"训练更轻快，但长距离配置、段落衔接更难学到。"}
                                                ParamField{id:tokensField;Layout.fillWidth:true;enabled:!v3.active;label:"最多 Tokens";integerOnly:true;onUserEdited:root.formDirty=true;helpText:"单个样本允许保留的最大谱面序列长度。";largeEffect:"减少复杂谱面截断，但显存与注意力计算开销快速增加。";smallEffect:"更省资源，但密集段可能被截断，完整结构受损。"}
                                                ParamField{id:workersField;Layout.fillWidth:true;enabled:!v3.active;label:"加载线程";integerOnly:true;onUserEdited:root.formDirty=true;helpText:"并行读取与预处理训练数据的工作进程数。";largeEffect:"可能减少 GPU 等待，但占用更多内存与 CPU，过多反而卡顿。";smallEffect:"系统更安静，但磁盘或预处理可能喂不饱 GPU。"}
                                                ParamField{id:hoursField;Layout.fillWidth:true;enabled:!v3.active;label:"时限（小时）";onUserEdited:root.formDirty=true;helpText:"本次任务允许训练的最长墙钟时间，到限后保存并停止。";largeEffect:"允许完成更多轮次，但机器持续占用更久。";smallEffect:"更早安全停止，但可能未达到目标轮数。"}
                                                ParamField{id:decayField;Layout.fillWidth:true;enabled:!v3.active;label:"Weight decay";onUserEdited:root.formDirty=true;helpText:"对过大的权重施加惩罚，用于抑制过拟合。";largeEffect:"正则更强，可能更泛化；过大会压制模型学习。";smallEffect:"更容易贴合训练集；过小可能记忆官谱而泛化变差。"}
                                                ParamField{id:clipField;Layout.fillWidth:true;enabled:!v3.active;label:"梯度裁剪";onUserEdited:root.formDirty=true;helpText:"限制梯度范数，防止偶发的更新爆炸。";largeEffect:"限制更宽松、保留强更新，但稳定性下降。";smallEffect:"更稳，但过小会把有效梯度也削弱。"}
                                            }
                                            SoftToggle {
                                                id: compileBox
                                                text: "torch.compile · Triton 加速"
                                                enabled: !v3.active
                                                disabledReason: "任务运行期间不能修改编译模式"
                                                onClicked: root.formDirty=true
                                            }
                                            Flow {Layout.fillWidth:true;spacing:8
                                                FancyButton{text:"保存 V3 参数";enabled:backend.connected&&!v3.active;disabledReason:v3.active?"任务运行期间参数已锁定":"本地服务未连接";onClicked:backend.saveV3(root.v3Values())}
                                                FancyButton{text:"重新切片";enabled:root.startAvailable;disabledReason:v3.active?"已有 V3 任务正在运行":root.legacyBusy?"训练或生成任务正在占用资源":"本地服务未连接";onClicked:backend.saveAndV3Action(root.v3Values(),"cache")}
                                                FancyButton{text:"切片并训练";primary:true;enabled:root.startAvailable;disabledReason:v3.active?"已有 V3 任务正在运行":root.legacyBusy?"训练或生成任务正在占用资源":"本地服务未连接";onClicked:backend.saveAndV3Action(root.v3Values(),"both")}
                                                FancyButton{text:"使用新缓存训练";enabled:root.startAvailable&&root.cacheReady;disabledReason:!root.cacheReady?"尚无完整的新缓存，请先重新切片":v3.active?"已有 V3 任务正在运行":"当前资源被占用";onClicked:backend.saveAndV3Action(root.v3Values(),"train")}
                                                FancyButton{text:"GPU 实测";enabled:root.startAvailable&&root.cacheReady;disabledReason:!root.cacheReady?"GPU 实测需要完整训练缓存":v3.active?"已有 V3 任务正在运行":"当前资源被占用";onClicked:backend.saveAndV3Action(root.v3Values(),"benchmark")}
                                                FancyButton{text:"检查点续训";enabled:root.startAvailable&&root.checkpointReady;disabledReason:!root.checkpointReady?"没有找到有效的 V3 检查点":v3.active?"已有 V3 任务正在运行":"当前资源被占用";onClicked:backend.saveAndV3Action(root.v3Values(),"checkpoint_resume")}
                                            }
                                            Flow {Layout.fillWidth:true;spacing:8
                                                FancyButton{text:"暂停";enabled:!!v3.active&&progress.state!=="paused";disabledReason:v3.active?"任务已经暂停":"没有运行中的任务";onClicked:backend.v3Action("pause")}
                                                FancyButton{text:"继续";enabled:!!v3.active&&progress.state==="paused";disabledReason:v3.active?"任务当前并未暂停":"没有可继续的任务";onClicked:backend.v3Action("resume")}
                                                FancyButton{text:root.stopArmed?"确认停止":"保存并停止";danger:true;enabled:!!v3.active;disabledReason:"没有运行中的任务";onClicked:root.armStop()}
                                            }
                                            Text{Layout.fillWidth:true;text:"暂停/停止在歌曲或优化器步边界生效。训练自动使用 BF16 AMP、TF32、Fused AdamW 与 SDPA 可用后端。";wrapMode:Text.Wrap;color:"#7d859c";font.family:"Microsoft YaHei UI";font.pixelSize:10}
                                        }
                                    }
                                    ColumnLayout {Layout.fillWidth:true;Layout.preferredWidth:.8;spacing:14
                                        GlassCard {Layout.fillWidth:true;implicitHeight:344
                                            ColumnLayout {anchors.fill:parent;anchors.margins:18;spacing:11
                                                RowLayout{Layout.fillWidth:true;Text{text:"运行概览";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:15;font.weight:Font.DemiBold} Item{Layout.fillWidth:true} Pill{text:"2 秒刷新"}}
                                                GridLayout{columns:2;Layout.fillWidth:true;rowSpacing:8;columnSpacing:8
                                                    InfoTile{Layout.fillWidth:true;label:"阶段";value:progress.stage||progress.state||"待启动"}
                                                    InfoTile{Layout.fillWidth:true;label:progress.stage==="cache"?"切片歌曲":"Epoch";value:!progress.stage?"等待启动":progress.stage==="cache"?root.n(progress.batch,0)+" / "+root.n(progress.batches,0):(progress.epoch||0)+" / "+(progress.epochs||config.epochs||0)}
                                                    InfoTile{Layout.fillWidth:true;label:progress.stage==="cache"?"已生成窗口":"训练速度";value:progress.stage==="cache"?root.n(progress.samples,0)+" 个":root.n(progress.tokens_per_second,0)+" tok/s"}
                                                    InfoTile{Layout.fillWidth:true;label:"预计剩余";value:root.elapsed(root.stageEta())}
                                                    InfoTile{Layout.fillWidth:true;label:"当前损失";value:root.n(progress.loss,5)}
                                                    InfoTile{Layout.fillWidth:true;label:"峰值显存";value:root.n(progress.gpu_memory_gb,2)+" GB"}
                                                }
                                            }
                                        }
                                        GlassCard {Layout.fillWidth:true;implicitHeight:146;tint:"#99ffffff"
                                            ColumnLayout {anchors.fill:parent;anchors.margins:18;spacing:9
                                                RowLayout{Layout.fillWidth:true
                                                    ColumnLayout{spacing:2
                                                        Text{text:"任务进度";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:14;font.weight:Font.DemiBold}
                                                        Text{text:!v3.active&&!progress.stage?"等待启动":progress.stage==="cache"?"正在创建官谱训练缓存":"总训练进度 · Epoch "+root.n(progress.epoch,0)+" / "+root.n(progress.epochs||config.epochs,0);color:"#7d859c";font.family:"Microsoft YaHei UI";font.pixelSize:9}
                                                    }
                                                    Item{Layout.fillWidth:true}
                                                    Pill{text:progress.stage==="cache"?"CPU 切片 · GPU 待命":progress.stage==="train"?"CUDA 训练":"等待任务";textColor:progress.stage==="train"?"#4e9c81":"#7773cf"}
                                                    Text{text:(!v3.active&&!progress.stage)?"—":Math.round(root.trainingFraction()*100)+"%";color:"#4e8ecb";font.family:"Segoe UI";font.pixelSize:21;font.weight:Font.Bold}
                                                }
                                                ProgressBar{
                                                    id: totalTrainingProgress
                                                    Layout.fillWidth:true;Layout.preferredHeight:26
                                                    from:0;to:1;value:root.trainingFraction()
                                                    Behavior on value{NumberAnimation{duration:780;easing.type:Easing.OutCubic}}
                                                    background:Rectangle{implicitHeight:26;radius:13;color:"#dfe3f0";border.width:1;border.color:"#d4d9e8"}
                                                    contentItem:Item{implicitHeight:26;clip:true
                                                        Rectangle{height:parent.height;width:Math.max(0,parent.width*totalTrainingProgress.visualPosition);radius:13;gradient:Gradient{orientation:Gradient.Horizontal;GradientStop{position:0;color:"#68a7df"}GradientStop{position:.55;color:"#69b7e6"}GradientStop{position:1;color:"#68d0bd"}}
                                                            Behavior on width{NumberAnimation{duration:780;easing.type:Easing.OutCubic}}
                                                        }
                                                    }
                                                }
                                                RowLayout{Layout.fillWidth:true;Text{text:progress.stage==="cache"?"歌曲 "+root.n(progress.batch,0)+" / "+root.n(progress.batches,0)+" · "+root.n(progress.samples,0)+" 个窗口":progress.stage==="train"?"当前轮次 Batch "+root.n(progress.batch,0)+" / "+root.n(progress.batches,0):"切片后将自动进入 GPU 训练";color:"#8991a5";font.family:"Microsoft YaHei UI";font.pixelSize:9} Item{Layout.fillWidth:true} Text{visible:progress.stage==="train";text:Math.round(progress.batches?progress.batch/progress.batches*100:0)+"%（当前轮）";color:"#8991a5";font.family:"Segoe UI";font.pixelSize:9}}
                                            }
                                        }
                                        GlassCard {Layout.fillWidth:true;implicitHeight:250
                                            ColumnLayout {anchors.fill:parent;anchors.margins:18;spacing:10
                                                RowLayout {
                                                    Layout.fillWidth:true
                                                    Text{text:"任务日志";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:14;font.weight:Font.DemiBold}
                                                    Item{Layout.fillWidth:true}
                                                    Pill{text:"v3 worker"}
                                                    SoftToggle {
                                                        id: taskLogFollow
                                                        text: "跟随"
                                                        checked: true
                                                        Layout.preferredWidth: 112
                                                        onToggled: {
                                                            if (!checked) taskLogText.frozenText=v3.log||"尚无任务日志。"
                                                            else root.scrollLogToBottom(taskLogScroll)
                                                        }
                                                    }
                                                }
                                                ScrollView {
                                                    id: taskLogScroll
                                                    Layout.fillWidth:true; Layout.fillHeight:true
                                                    ScrollBar.vertical: SoftScrollBar {}
                                                    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                                                    TextArea {
                                                        id: taskLogText
                                                        property string frozenText: ""
                                                        text: taskLogFollow.checked ? (v3.log||"尚无任务日志。") : frozenText
                                                        onTextChanged: if (taskLogFollow.checked) root.scrollLogToBottom(taskLogScroll)
                                                        readOnly:true;wrapMode:TextEdit.WrapAnywhere;color:"#566078";font.family:"Cascadia Mono";font.pixelSize:10
                                                        background:Rectangle{radius:14;color:"#b8fafbff";border.width:1;border.color:"#dfe3ef"}
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Generate
                    Item {
                        ScrollView {id:generationScroll;anchors.fill:parent;anchors.margins:26;clip:true;contentWidth:availableWidth
                            ScrollBar.vertical: SoftScrollBar {}
                            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                            ColumnLayout{width:generationScroll.availableWidth;spacing:14
                                GlassCard {
                                    Layout.fillWidth: true
                                    implicitHeight: 88
                                    visible: !!root.savedPair.album
                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.margins: 15
                                        spacing: 10
                                        ColumnLayout {
                                            Layout.fillWidth: true
                                            spacing: 5
                                            Text {Layout.fillWidth:true; text:root.savedPair.title||""; textFormat:Text.PlainText; elide:Text.ElideRight; font.family:"Microsoft YaHei UI";font.pixelSize:17;font.bold:true;color:Theme.ink}
                                            Text {Layout.fillWidth:true; text:root.savedPair.verified_input?"听谱读取原包，右侧 MiaView 播放历史谱面。":(root.savedPair.description||""); textFormat:Text.PlainText; elide:Text.ElideRight; font.family:"Microsoft YaHei UI";font.pixelSize:12;color:Theme.secondary}
                                        }
                                        FancyButton {text:root.savedPair.verified_input?"载入原包参数":"载入参数"; enabled:!generation.active&&!backend.actionPending;onClicked:root.loadComparison()}
                                        FancyButton {text:"MiaView · Fit"; objectName:"savedFit"; primary:true;enabled:backend.connected&&!backend.actionPending;onClicked:backend.openSavedPreview("Fit")}
                                        FancyButton {text:"MiaView · Audio"; objectName:"savedAudio"; primary:true;enabled:backend.connected&&!backend.actionPending;onClicked:backend.openSavedPreview("Audio")}
                                    }
                                }
                                RowLayout{Layout.fillWidth:true;Text{text:"谱面生成 / 修改";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:19;font.weight:Font.Bold} Item{Layout.fillWidth:true} Pill{text:generation.active?(generation.progress_stalled?"日志未更新":"运行中"):({completed:"验收通过",cancelled:"已取消",failed:"生成失败",interrupted:"异常中断",rejected:"验收未通过"})[generation.state]||"未运行"}}
                                Text{Layout.fillWidth:true;visible:!!generation.progress_stalled;text:"生成进程仍在，但超过 3 分钟没有日志更新。可查看任务日志或停止本次生成；不会误报为已完成。";wrapMode:Text.Wrap;color:"#a44468";font.pixelSize:12}
                                Text{Layout.fillWidth:true;visible:!!generation.error;text:generation.error||"";wrapMode:Text.Wrap;color:"#a44468";font.pixelSize:13}
                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 9
                                    FancyButton {
                                        objectName: "musicStudioOpen"
                                        text: root.generationEngine === "v5-transformer" ? "听谱助手 · 双流" : "听谱助手"
                                        primary: true
                                        enabled: !backend.musicLabelsActive && (labelButton.enabled ||
                                            (!audioField.text.trim().length && !!root.savedPair.verified_input
                                             && backend.connected && !backend.actionPending && !root.legacyBusy
                                             && !v3.active && (!v5.active || (v5.progress || {}).state === "paused")))
                                        disabledReason: labelButton.disabledReason
                                        onClicked: {
                                            if (!audioField.text.trim().length) root.loadComparison()
                                            backend.openMusicStudio(root.musicStudioValues())
                                        }
                                    }
                                    FancyButton {
                                        id: labelButton
                                        objectName: "musicLabelsStart"
                                        text: backend.musicLabelsActive ? "取消打标" : "音乐打标"
                                        danger: backend.musicLabelsActive
                                        enabled: backend.musicLabelsActive || (backend.connected && !backend.actionPending
                                            && !root.legacyBusy && !v3.active && (!v5.active || (v5.progress || {}).state === "paused")
                                            && audioField.text.trim().length > 0
                                            && (modeBox.currentIndex === 0 || chartField.text.trim().length > 0))
                                        disabledReason: !audioField.text.trim() ? "请选择音频" :
                                            modeBox.currentIndex === 1 && !chartField.text.trim() ? "Fit 打标需要原谱" : "请等待当前任务结束"
                                        onClicked: {
                                            if (backend.musicLabelsActive) backend.stopMusicLabels()
                                            else backend.startMusicLabels(root.musicLabelValues())
                                        }
                                    }
                                    FancyButton {
                                        objectName: "musicLabelsOpen"
                                        visible: backend.musicLabelsReady
                                        text: "查看标签报告"
                                        onClicked: backend.openMusicLabels()
                                    }
                                    FancyButton { objectName:"openChartPreview"; text:"MiaView 实时预览"; primary:true
                                        enabled: backend.connected && !backend.actionPending && !!generation.output_ready && (generation.result || ({})).playability === "passed"
                                        disabledReason:"谱面验收并导出后可预览"; onClicked:backend.openChartPreview() }
                                    FancyButton {
                                        text: (tools.miacode || ({})).available ? "在 MiaCode 打开" : "选择 MiaCode"
                                        enabled: backend.connected && !backend.actionPending &&
                                            (!(tools.miacode || ({})).available ||
                                             (!!generation.output_ready && (generation.result || ({})).playability === "passed"))
                                        disabledReason: !(tools.miacode || ({})).available ? "选择一次 MiaCode.exe；路径会保存" :
                                            "谱面验收并导出后可打开"
                                        onClicked: (tools.miacode || ({})).available ? backend.openMiaCode() : backend.configureMiaCode()
                                    }
                                    Text {
                                        width: Math.min(350, generationScroll.availableWidth * .30)
                                        wrapMode:Text.Wrap;color:"#5a667d";font.family:"Microsoft YaHei UI";font.pixelSize:10
                                        text:"MiaView：本地 Web · " + ((tools.miaview||({})).available?"就绪":"不可用")
                                            + "\nMiaCode：" + ((tools.miacode||({})).path||"尚未配置")
                                    }
                                }
                                Text {
                                    Layout.fillWidth: true
                                    visible: !!backend.musicLabelsMessage
                                    text: backend.musicLabelsMessage
                                    textFormat: Text.PlainText
                                    wrapMode: Text.WrapAnywhere
                                    font.family: "Microsoft YaHei UI"; font.pixelSize: 12; color: Theme.secondary
                                }
                                Text {
                                    Layout.fillWidth: true
                                    readonly property var result: generation.result || ({})
                                    visible: !!generation.output_ready && typeof result.chart_score === "number"
                                    text: visible ? "综合谱面评分 " + root.n(result.chart_score, 1) + " / 100"
                                        + (typeof result.chart_score_human === "number"
                                           ? " · 拟人 " + root.n(result.chart_score_human, 1)
                                             + " · 手顺 " + root.n(((result.chart_score_dimensions||{}).hand_ergonomics||{}).score, 1)
                                             + " · 乐句 " + root.n(((result.chart_score_dimensions||{}).phrase_flow||{}).score, 1) : "")
                                        + (typeof result.reference_geometry_overlap === "number"
                                           ? " · 与原谱配置重合 " + root.n(result.reference_geometry_overlap, 1) + "%" : "")
                                        + (result.section_expression_active ? " · 段落声学增强" : "") : ""
                                    font.family: "Microsoft YaHei UI"
                                    font.pixelSize: 13
                                    color: Theme.ink
                                }
                                Rectangle{Layout.fillWidth:true;implicitHeight:62;radius:16;color:"#b8f0f2ff";border.width:1;border.color:"#dce1f5";Text{anchors.fill:parent;anchors.margins:13;text:"本发布版只自带配置规划器基线。需先导入配置数据库；Audio 自动采音，Fit 保留原谱采音。导出经过独立规则检查，通过不等于人工手感已达标。";wrapMode:Text.Wrap;color:Theme.secondary;font.family:"Microsoft YaHei UI";font.pixelSize:11;verticalAlignment:Text.AlignVCenter}}
                                RowLayout{Layout.fillWidth:true;spacing:14
                                    GlassCard{Layout.fillWidth:true;Layout.preferredWidth:1.55;implicitHeight:root.generationEngine==="v5-transformer"?(root.generationNeedsMertDir?734:682):612
                                        ColumnLayout{anchors.fill:parent;anchors.margins:20;spacing:10
                                            RowLayout{Layout.fillWidth:true;Text{text:"输入与生成参数";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:15;font.weight:Font.DemiBold} Item{Layout.fillWidth:true} Pill{text:"Audio / Fit"}}
                                            RowLayout{Layout.fillWidth:true;spacing:10;SoftField{id:audioField;objectName:"generationAudio";Layout.fillWidth:true;enabled:!generation.active;placeholderText:"音频文件 · MP3 / WAV / FLAC"} FancyButton{Layout.preferredWidth:88;text:"浏览";enabled:!generation.active;disabledReason:"生成期间不能更换音频";onClicked:root.pick("audio",audioField)}}
                                            RowLayout{Layout.fillWidth:true;spacing:10;SoftField{id:chartField;objectName:"generationSource";Layout.fillWidth:true;enabled:!generation.active&&modeBox.currentIndex===1;placeholderText:modeBox.currentIndex===1?"原谱面 · maidata.txt（Fit 必填）":"Audio 模式无需原谱面"} FancyButton{Layout.preferredWidth:88;text:"浏览";enabled:!generation.active&&modeBox.currentIndex===1;disabledReason:modeBox.currentIndex===0?"Audio 模式会根据音频自动采音":"生成期间不能更换谱面";onClicked:root.pick("chart",chartField)}}
                                            RowLayout{Layout.fillWidth:true;spacing:10;SoftField{id:outputField;Layout.fillWidth:true;enabled:!generation.active;placeholderText:"输出目录（留空使用默认目录）"} FancyButton{Layout.preferredWidth:88;text:"浏览";enabled:!generation.active;disabledReason:"生成期间不能更换输出目录";onClicked:root.pick("output",outputField)}}
                                            RowLayout{Layout.fillWidth:true;spacing:10;SoftField{id:sectionsField;Layout.fillWidth:true;enabled:!generation.active;placeholderText:"段落标注 JSON / CSV / LAB（可选；留空自动识别）"} FancyButton{Layout.preferredWidth:88;text:"浏览";enabled:!generation.active;disabledReason:"生成期间不能更换段落标注";onClicked:root.pick("sections",sectionsField)}}
                                            RowLayout{Layout.fillWidth:true;spacing:9
                                                SoftCombo{id:modeBox;objectName:"generationMode";Layout.fillWidth:true;model:["Audio · 根据音频自动写谱","Fit · 保留原谱采音"];enabled:!generation.active;currentIndex:1;onCurrentIndexChanged:root.syncComparisonOffset(currentIndex)}
                                                SoftCombo {
                                                    id: checkpointBox; objectName: "generationEngine"; Layout.fillWidth:true
                                                    model: []; textRole:"label"; valueRole:"kind"; enabled:!generation.active
                                                    onActivated: root.generationEngineExplicit=true
                                                    displayText: count ? currentText : "没有可用模型"
                                                }
                                                SoftCombo{id:difficultyBox;Layout.fillWidth:true;enabled:!generation.active;model:["BASIC · 绿谱","ADVANCED · 黄谱","EXPERT · 红谱","MASTER · 紫谱","Re:MASTER · 白谱"];currentIndex:3}
                                            }
                                            RowLayout{Layout.fillWidth:true;spacing:9
                                                ParamField{id:levelField;Layout.fillWidth:true;enabled:!generation.active;text:"12.0";label:"谱面定数";helpText:"目标谱面的等级定数，例如 12.0、13.7；用于控制模型生成密度和配置强度。";largeEffect:"通常会生成更密、更复杂的配置。";smallEffect:"通常会生成更疏、更基础的配置。"}
                                                ParamField{id:bpmField;Layout.fillWidth:true;enabled:!generation.active;placeholderText:modeBox.currentIndex===0?"留空自动分析音频":"留空使用原谱 BPM";label:"BPM · 每分钟节拍";helpText:"Audio 模式留空会分析音频节拍，手填则覆盖检测结果。Fit 必须保留原谱完整时间轴，因此手填值只作提示，不会改写变速段；不一致时自动忽略。";largeEffect:"Audio 的节拍网格更快、更密；填错会造成谱面逐渐脱离音乐。";smallEffect:"Audio 的节拍网格更慢、更疏；半速误判可手动填写双倍 BPM。"}
                                                ParamField{id:offsetField;Layout.fillWidth:true;enabled:!generation.active;minimum:-3600;maximum:3600;placeholderText:modeBox.currentIndex===0?"留空自动检测首拍":"留空自动读取原谱";label:"乐曲偏移 · first（秒）";helpText:"第一拍相对音频开头的秒数。Audio 模式留空检测首拍；Fit 模式留空读取 &first。听谱助手和音乐打标始终沿用原谱偏移，手填偏移只用于生成。";largeEffect:"整张谱面相对音频向后移动。";smallEffect:"整张谱面向前移动；负值表示节拍网格早于音频零点。"}
                                            }
                                            RowLayout{Layout.fillWidth:true;spacing:9
                                                ColumnLayout{Layout.fillWidth:true;spacing:3
                                                    Text{text:"V5 规划方式";color:Theme.secondary;font.pixelSize:10}
                                                    SoftCombo{id:planningBox;objectName:"generationPlanningMode";Layout.fillWidth:true;enabled:!generation.active;model:modeBox.currentIndex===0?["重音优先 · 默认","联合规划","三段规划 · When / What / Where","三段规划 · 全曲负荷实验","Audio · 先选并锁定采音" ]:["重音优先 · 默认","联合规划","三段规划 · When / What / Where"];currentIndex:0}
                                                }
                                                ColumnLayout{Layout.fillWidth:true;spacing:3
                                                    Text{text:"随机种子 · 可选";color:Theme.secondary;font.pixelSize:10}
                                                    SoftField{id:seedField;objectName:"generationSeed";Layout.fillWidth:true;enabled:!generation.active;inputMethodHints:Qt.ImhDigitsOnly;placeholderText:"留空自动随机，范围 0–4294967295"}
                                                }
                                            }
                                            RowLayout {Layout.fillWidth:true;spacing:9
                                                SoftCombo {id:chartTypeBox;Layout.preferredWidth:145;model:["DX · 含 Touch","标准 · 无 Touch"];enabled:!generation.active}
                                                SoftCombo {id:gameVersionBox;objectName:"generationGameVersion";Layout.fillWidth:true
                                                    model:root.gameVersionOptions
                                                    enabled:!generation.active;currentIndex:0
                                                }
                                            }
                                            Text {visible:root.generationEngine==="v5-transformer";text:genWeights.currentIndex<0?"训练检查点 · 明确选择，不替换旧模型":((genWeights.model[genWeights.currentIndex].capabilities||[]).indexOf((chartTypeBox.currentIndex===0?"dx":"standard")+":"+(modeBox.currentIndex===0?"audio":"fit")+":d"+(difficultyBox.currentIndex+2))>=0?(genWeights.model[genWeights.currentIndex].generation_permit?"当前组合已有预认证；导出仍需整谱验收":"当前组合可试运行；导出须通过整谱验收"):"当前组合不受支持，禁止启动");color:genWeights.currentIndex>=0&&(genWeights.model[genWeights.currentIndex].capabilities||[]).indexOf((chartTypeBox.currentIndex===0?"dx":"standard")+":"+(modeBox.currentIndex===0?"audio":"fit")+":d"+(difficultyBox.currentIndex+2))<0?"#a44468":Theme.secondary;font.pixelSize:12}
                                            RowLayout {Layout.fillWidth:true;visible:root.generationEngine==="v5-transformer"
                                                SoftCombo {id:genWeights;objectName:"generationCheckpointPicker";Layout.fillWidth:true;Layout.minimumWidth:0;model:[];textRole:"label";valueRole:"path";enabled:!generation.active
                                                    onActivated: root.generationCheckpointExplicit=true
                                                    displayText:currentIndex>=0?currentText:"请选择刚训练的检查点"
                                                }
                                            }
                                            RowLayout {Layout.fillWidth:true;visible:root.generationNeedsMertDir
                                                SoftField {id:genMertModel;objectName:"generationMertModel";Layout.fillWidth:true;enabled:!generation.active;placeholderText:"该检查点训练时使用的本地 MERT 模型目录"}
                                                FancyButton {text:"浏览";enabled:!generation.active;onClicked:root.pick("source_dir",genMertModel)}
                                            }
                                            Flow{Layout.fillWidth:true;spacing:9
                                                FancyButton{objectName:"generationStart";text:v5.active&&root.generationEngine==="v5"?"暂停训练并用基线生成":"开始生成";primary:true;enabled:backend.connected&&!backend.actionPending&&!generation.active&&!v3.active&&(!v5.active||root.generationEngine==="v5"||(v5.progress||{}).state==="paused")&&!root.legacyBusy&&root.generationMertReady&&audioField.text.trim().length>0&&(modeBox.currentIndex===0||chartField.text.trim().length>0)&&(root.generationEngine==="v5-transformer"?genWeights.currentIndex>=0&&(genWeights.model[genWeights.currentIndex].capabilities||[]).indexOf((chartTypeBox.currentIndex===0?"dx":"standard")+":"+(modeBox.currentIndex===0?"audio":"fit")+":d"+(difficultyBox.currentIndex+2))>=0:root.generationEngine==="v5"?!!v5.checkpoint:false);disabledReason:!root.generationMertReady?"请选择此检查点训练时使用的本地 MERT 模型目录":!audioField.text.trim().length?"请选择音频":modeBox.currentIndex===1&&!chartField.text.trim().length?"Fit 模式请选择原谱":v3.active?"请先暂停 V3 任务":v5.active&&(v5.progress||{}).state!=="paused"&&root.generationEngine!=="v5"?"训练期间请选择配置规划器基线，或先暂停/停止训练":root.generationEngine==="v5-transformer"?"请选择支持当前组合的训练检查点":"没有可用模型";onClicked:backend.startGenerate(root.generationValues())}
                                                FancyButton{text:"停止生成";danger:true;enabled:!!generation.active;disabledReason:"没有运行中的生成任务";onClicked:backend.stopGenerate()}
                                            }
                                        }
                                    }
                                    GlassCard{Layout.fillWidth:true;Layout.preferredWidth:.8;implicitHeight:570
                                        ColumnLayout{anchors.fill:parent;anchors.margins:18;spacing:10
                                            RowLayout {
                                                Layout.fillWidth:true
                                                Text{text:"生成日志";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:15;font.weight:Font.DemiBold}
                                                Item{Layout.fillWidth:true}
                                                Pill{text:generation.output||"尚无输出"}
                                                SoftToggle {
                                                    id: generationLogFollow
                                                    text: "跟随"
                                                    checked: true
                                                    Layout.preferredWidth: 112
                                                    onToggled: {
                                                        if (!checked) generationLogText.frozenText=generation.log||"尚无生成日志。"
                                                        else root.scrollLogToBottom(generationLogScroll)
                                                    }
                                                }
                                            }
                                            ScrollView {
                                                id: generationLogScroll
                                                Layout.fillWidth:true; Layout.fillHeight:true
                                                ScrollBar.vertical: SoftScrollBar {}
                                                ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                                                TextArea {
                                                    id: generationLogText
                                                    property string frozenText: ""
                                                    text: generationLogFollow.checked ? (generation.log||"尚无生成日志。") : frozenText
                                                    onTextChanged: if (generationLogFollow.checked) root.scrollLogToBottom(generationLogScroll)
                                                    readOnly:true;wrapMode:TextEdit.WrapAnywhere;color:"#566078";font.family:"Cascadia Mono";font.pixelSize:10
                                                    background:Rectangle{radius:14;color:"#b8fafbff";border.width:1;border.color:"#dfe3ef"}
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Logs
                    Item {
                        ColumnLayout{anchors.fill:parent;anchors.margins:26;spacing:14
                            RowLayout{Layout.fillWidth:true;Text{text:"运行日志";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:19;font.weight:Font.Bold} Item{Layout.fillWidth:true} Pill{text:"2 秒刷新"}}
                            GlassCard{Layout.fillWidth:true;Layout.fillHeight:true
                                ColumnLayout{anchors.fill:parent;anchors.margins:18;spacing:10
                                    RowLayout {
                                        Layout.fillWidth:true
                                        Text{text:"V5 任务日志";color:Theme.ink;font.family:"Microsoft YaHei UI";font.pixelSize:14;font.weight:Font.DemiBold}
                                        Item{Layout.fillWidth:true}
                                        SoftToggle {
                                            id: fullLogFollow
                                            text: "跟随"
                                            checked: true
                                            Layout.preferredWidth: 112
                                            onToggled: {
                                                if (!checked) fullLogText.frozenText=root.currentTrainingLog
                                                else root.scrollLogToBottom(fullLogScroll)
                                            }
                                        }
                                        FancyButton{text:"刷新";onClicked:backend.refreshStatus()}
                                    }
                                    ScrollView {
                                        id: fullLogScroll
                                        Layout.fillWidth:true; Layout.fillHeight:true
                                        ScrollBar.vertical: SoftScrollBar {}
                                        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                                        TextArea {
                                            id: fullLogText
                                            property string frozenText: ""
                                            text: fullLogFollow.checked ? root.currentTrainingLog : frozenText
                                            onTextChanged: if (fullLogFollow.checked) root.scrollLogToBottom(fullLogScroll)
                                            readOnly:true;wrapMode:TextEdit.WrapAnywhere;color:"#505a72";font.family:"Cascadia Mono";font.pixelSize:11
                                            background:Rectangle{radius:17;color:"#c9fafbff";border.width:1;border.color:"#dfe3ef"}
                                        }
                                    }
                                }
                            }
                        }
                    }

                }
            }
        }
    }

    Rectangle {
        id: toastBox
        visible: false; z: 50
        anchors.right: parent.right; anchors.bottom: parent.bottom; anchors.margins: 24
        width: Math.min(420, toastLabel.implicitWidth + 34); height: 48; radius: 15
        color: toastError ? "#f8e7ee" : "#edfbf6"; border.width: 1; border.color: toastError ? "#efb4ca" : "#bce8d8"
        opacity: 0; y: parent.height - height - 10
        Text{id:toastLabel;anchors.centerIn:parent;text:root.toastText;color:root.toastError?"#b94f76":"#41836c";font.family:"Microsoft YaHei UI";font.pixelSize:12}
        SequentialAnimation{id:toastAnim;NumberAnimation{target:toastBox;property:"opacity";to:1;duration:220;easing.type:Easing.OutCubic} NumberAnimation{target:toastBox;property:"y";to:root.height-toastBox.height-24;duration:360;easing.type:Easing.OutBack}}
        Timer{id:toastTimer;interval:3400;onTriggered:{toastBox.opacity=0;toastBox.visible=false}}
    }

    Connections {
        target: backend
        function onToast(message, error) { root.showToast(message,error) }
        function onConfigSaved() { root.formDirty=false }
        function onStatusChanged() {
            root.loadGameVersions()
            root.syncGenerationOptions()
            if (root.compareRequested && root.savedPair.album) root.loadComparison()
            if (!root.formLoaded || (!root.formDirty && !root.v3.active)) root.loadV3Form()
        }
    }
    Timer { id: stopConfirmTimer; interval:4000; onTriggered:root.stopArmed=false }
    Component.onCompleted: { root.loadGameVersions(); root.syncGenerationOptions(); backend.start() }
}
