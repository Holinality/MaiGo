import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "MaiGoTheme.js" as Theme

GlassCard {
    id: panel
    property var controller
    property var status: ({})
    property bool otherBusy: false
    property string defaultSource: ""
    property string defaultCache: ""
    property var p: status.progress || ({})
    property var details: status.view || ({})
    property bool followLog: true
    property string frozenLog: ""
    property bool active: !!status.active
    property bool settling: false
    readonly property bool pending: settling || !controller || !controller.connected || !!controller.actionPending
    property bool configLoaded: false
    property string savedSource: ""
    property string savedCache: ""
    readonly property string selectedCheckpoint: resumePicker.currentValue || ""
    property bool showPlannerTools: false
    readonly property bool transformerProgress: p.architecture==="context_transformer" || String(p.architecture||"").startsWith("mct-context-event-transformer") || String(p.operation||"").startsWith("transformer")
    readonly property string trainingVersion: status.version || "0.6.1"
    readonly property bool cacheInputsEdited: configLoaded && (source.text!==savedSource || cache.text!==savedCache)
    readonly property bool cacheUsable: cacheInputsEdited ? !!source.text.trim() && !!cache.text.trim()
                                                        : !!status.semantic_cache_ready
    readonly property var cachedSlice: status.cache_slice_settings || ({})
    readonly property bool canFinetune: (status.transformer_checkpoints||[]).some(function(item) {
        return item.schema === status.transformer_schema && (!panel.selectedCheckpoint || item.path === panel.selectedCheckpoint)
    })
    readonly property string taskStatus: active ? (p.state==="paused" ? "已暂停" : status.progress_stalled ? "进度未更新" : "运行中")
                                               : ({complete:"已完成",failed:"失败",stopped:"已停止",interrupted:"异常中断"})[p.state] || "未运行"
    function trainingPreset(size) {
        if (active || pending || ![2,4,8].includes(size)) return
        batch.text=String(size)
        accum.text=String(24/size)
    }
    function restoreConfig() {
        const c=status.config||{}
        if(c.epochs===undefined)return
        const nextSource=String(c.source===undefined?defaultSource:c.source)
        const nextCache=String(c.cache===undefined?defaultCache:c.cache)
        if(!configLoaded||active||source.text===savedSource)source.text=nextSource
        if(!configLoaded||active||cache.text===savedCache)cache.text=nextCache
        savedSource=nextSource
        savedCache=nextCache
        if(configLoaded&&!active)return
        mertModel.text=String(c.mert_model||"")
        epochs.text=String(c.epochs)
        batch.text=String(c.batch_size||4)
        accum.text=String(c.gradient_accumulation||8)
        workers.text=String(c.num_workers===undefined?2:c.num_workers)
        lr.text=String(c.learning_rate||0.0003)
        hours.text=String(c.hours===undefined?8:c.hours)
        patience.text=String(c.early_stopping_patience||5)
        warmup.text=String(c.warmup_fraction===undefined?0.05:c.warmup_fraction)
        minlr.text=String(c.min_lr_ratio===undefined?0.1:c.min_lr_ratio)
        windowSeconds.text=String(c.window_seconds===undefined?12:c.window_seconds)
        maxTokens.text=String(c.max_tokens===undefined?2048:c.max_tokens)
        audit.text=String(c.audit_samples||256)
        decay.text=String(c.weight_decay===undefined?0.01:c.weight_decay)
        clip.text=String(c.grad_clip||1)
        configLoaded=true
    }
    function refreshStatus() {
        restoreConfig()
        resumePicker.syncOptions(status.transformer_checkpoints || [], false)
    }
    onStatusChanged: Qt.callLater(refreshStatus)
    Component.onCompleted: refreshStatus()
    function learningValue(){return enhanced.checked?"plan-sustain-v1":"audio-context-v1"}
    function numberValue(field) { return field.text.trim() ? Number(field.text) : null }
    implicitHeight: content.implicitHeight + 40
    function values(action) {
        const data={source:source.text,cache:cache.text,epochs:numberValue(epochs),batch_size:numberValue(batch),
            gradient_accumulation:numberValue(accum),num_workers:numberValue(workers),learning_rate:numberValue(lr),hours:numberValue(hours),
            early_stopping_patience:numberValue(patience),warmup_fraction:numberValue(warmup),min_lr_ratio:numberValue(minlr),
            window_seconds:numberValue(windowSeconds),max_tokens:numberValue(maxTokens),weight_decay:numberValue(decay),grad_clip:numberValue(clip)}
        if(["build","train","both","save"].indexOf(action)>=0)data.audit_samples=numberValue(audit)
        if(action==="save"||action==="transformer-both")data.mert_model=mertModel.text.trim()
        if(status.learning_profiles)data.learning_profile=learningValue()
        if(localLevels.checked && ["transformer","transformer-both","transformer-finetune"].includes(action))
            data.local_levels=true
        return data
    }
    function run(action) { if(pending)return;const data=["build","train","both","save","transformer","transformer-both","transformer-upgrade","transformer-resume","transformer-finetune"].indexOf(action)>=0?values(action):({});if(action==="transformer-resume"||action==="transformer-finetune")data.checkpoint=selectedCheckpoint;settling=true; releasePending.restart(); controller.v4Action(action,data) }
    Timer {id:releasePending;interval:2000;onTriggered:panel.settling=false}
    ColumnLayout {
        id:content
        anchors.left:parent.left;anchors.right:parent.right;anchors.top:parent.top;anchors.margins:20
        spacing:14
        RowLayout {Layout.fillWidth:true
            Text {objectName:"transformerTrainingTitle";text:(status.app_name||"MaiGo!!!!!")+" v"+panel.trainingVersion+" · Transformer 训练";color:Theme.ink;font.pixelSize:18;font.bold:true}
            Item {Layout.fillWidth:true}
            Pill {objectName:"transformerTaskStatus";text:panel.transformerProgress && panel.taskStatus!=="未运行"
                       ? (panel.active?"本次任务":"上次任务")+(panel.p.training_version?" · "+panel.p.training_version:"")+" · "+panel.taskStatus
                       : panel.active?"规划器运行中":"未运行"}
        }
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12
            text:"训练学习快速出音的键位变化和上下段配置衔接，并加强已标记的非法组合监督。训练集相同且缓存已通过校验时，可直接使用现有切片。"}
        Text {Layout.fillWidth:true;visible:!!panel.status.progress_stalled;wrapMode:Text.Wrap;color:"#a44468";font.pixelSize:12
            text:"任务进程仍在，但超过 2 分钟没有进度更新。请查看本次日志；可安全请求暂停或停止，不会自动删除缓存和检查点。"}
        RowLayout {Layout.fillWidth:true
            SoftField {id:source;objectName:"transformerSource";Layout.fillWidth:true;enabled:!panel.active;text:panel.defaultSource;placeholderText:"谱面训练集目录"}
            FancyButton {text:"训练集目录";enabled:!panel.active;onClicked:{const path=panel.controller.pickPath("source_dir");if(path)source.text=path}}
        }
        RowLayout {Layout.fillWidth:true
            SoftField {id:cache;objectName:"transformerCache";Layout.fillWidth:true;enabled:!panel.active;text:panel.defaultCache;placeholderText:"已有完整音频缓存目录"}
            FancyButton {text:"音频缓存";enabled:!panel.active;onClicked:{const path=panel.controller.pickPath("source_dir");if(path)cache.text=path}}
        }
        RowLayout {Layout.fillWidth:true
            SoftField {id:mertModel;objectName:"transformerMertModel";Layout.fillWidth:true;enabled:!panel.active;placeholderText:"重切片用本地 MERT 模型目录（留空使用官方模型）"}
            FancyButton {text:"本地 MERT";enabled:!panel.active;onClicked:{const path=panel.controller.pickPath("source_dir");if(path)mertModel.text=path}}
        }
        RowLayout {Layout.fillWidth:true;spacing:10
            ParamField {id:epochs;Layout.fillWidth:true;enabled:!panel.active;text:"15";label:"训练轮数";integerOnly:true;minimum:1;maximum:100;helpText:"完整遍历配置训练集的次数。";largeEffect:"耗时增加，可能过拟合。";smallEffect:"速度快，可能欠拟合。"}
            ParamField {id:batch;Layout.fillWidth:true;enabled:!panel.active;text:"4";label:"Transformer Batch";integerOnly:true;minimum:1;maximum:8;helpText:"每个计算批次的音频窗口数。";largeEffect:"吞吐增加，占用更多显存。";smallEffect:"显存更少；配合梯度累积保持等效批量。"}
            ParamField {id:lr;Layout.fillWidth:true;enabled:!panel.active;text:"0.0003";label:"学习率";minimum:0.000001;maximum:0.01;helpText:"Transformer 每次更新的步长；后训练上限为 0.00002。";largeEffect:"可能震荡。";smallEffect:"收敛更慢。"}
            ParamField {id:hours;Layout.fillWidth:true;enabled:!panel.active;text:"8";label:"时限（小时）";minimum:0;maximum:72;helpText:"0 不限时，到期安全停止。";largeEffect:"允许更多计算时间。";smallEffect:"可能未完成计划轮数。"}
        }
        RowLayout {Layout.fillWidth:true;spacing:10
            ParamField {id:accum;Layout.fillWidth:true;enabled:!panel.active;text:"8";label:"梯度累积";integerOnly:true;minimum:1;maximum:64;helpText:"累计多个批次再更新，等效 Batch = Batch × 梯度累积。";largeEffect:"更新频率降低，等效批量增加。";smallEffect:"更新更频繁，梯度波动更大。"}
            ParamField {id:workers;Layout.fillWidth:true;enabled:!panel.active;text:"2";label:"加载进程";integerOnly:true;minimum:0;maximum:8;helpText:"读取音频缓存的进程数，0 表示由训练进程读取。";largeEffect:"可能减少等数据的时间，也增加系统内存。";smallEffect:"内存更少，可能降低吞吐。"}
        }
        RowLayout {Layout.fillWidth:true;spacing:8
            enabled:!panel.active && !panel.pending
            FancyButton {objectName:"speedBatch8";text:"高速 8 × 3";onClicked:panel.trainingPreset(8)}
            FancyButton {objectName:"balancedBatch4";text:"均衡 4 × 6";onClicked:panel.trainingPreset(4)}
            FancyButton {objectName:"compactBatch2";text:"省显存 2 × 12";onClicked:panel.trainingPreset(2)}
            Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12
                  text:"新训与微调每次更新使用 "+(Number(batch.text)*Number(accum.text)||0)+" 个窗口。高速档需要更多空闲显存，断点续训沿用原设置。"}
        }
        RowLayout {Layout.fillWidth:true;spacing:10
            ParamField {id:patience;Layout.fillWidth:true;enabled:!panel.active;text:"5";label:"早停耐心";integerOnly:true;minimum:1;maximum:50;helpText:"连续多少轮验证集指标没有改善后停止。";largeEffect:"给模型更多恢复机会。";smallEffect:"更早停止，节省训练时间。"}
            ParamField {id:warmup;Layout.fillWidth:true;enabled:!panel.active;text:"0.05";label:"Warmup 比例";minimum:0;maximum:0.5;helpText:"前段更新线性升到基础学习率，避免后训练首步震荡。";largeEffect:"启动更平稳，但前期学习更慢。";smallEffect:"更快进入主学习率。"}
            ParamField {id:minlr;Layout.fillWidth:true;enabled:!panel.active;text:"0.1";label:"最低 LR 比例";minimum:0.01;maximum:1;helpText:"余弦衰减末端保留的基础学习率比例。";largeEffect:"末段仍可调整，可能破坏最佳点。";smallEffect:"末段更稳定，但收敛幅度更小。"}
        }
        RowLayout {Layout.fillWidth:true;spacing:10
            ParamField {id:windowSeconds;objectName:"transformerWindowSeconds";Layout.fillWidth:true;enabled:!panel.active;text:"12";label:"重切片长度（秒）";integerOnly:true;minimum:2;maximum:30;helpText:"新切片的时长上限，也受 token 上限约束。";largeEffect:"每个窗口有更多上下文，增加内存消耗。";smallEffect:"更容易控制内存，每个窗口上下文变短。"}
            ParamField {id:maxTokens;objectName:"transformerMaxTokens";Layout.fillWidth:true;enabled:!panel.active;text:"2048";label:"重切片 token 上限";integerOnly:true;minimum:64;maximum:4096;helpText:"限制新切片可包含的谱面 token 数。";largeEffect:"保留更密集的谱面序列，提高显存需求。";smallEffect:"缩短密集段落的序列，降低显存需求。"}
        }
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12
            text:!panel.cacheInputsEdited && panel.cachedSlice.window_seconds!==undefined && panel.cachedSlice.max_tokens!==undefined
                 ? "复用时使用缓存记录的 "+panel.cachedSlice.window_seconds+" 秒 / "+panel.cachedSlice.max_tokens+" tokens。上方设置用于重切片。"
                 : "复用时使用现有切片的长度与 token 上限。上方设置用于重切片。"}
        RowLayout {Layout.fillWidth:true;spacing:10
            SoftToggle {id:localLevels;objectName:"transformerLocalLevels";text:"使用本地等级";checked:false;enabled:!panel.active&&!panel.pending}
            Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12
                text:"没有定数库时可开启。新训或微调仅按谱面标注的近似等级学习，续训沿用原记录。"}
        }
        Flow {Layout.fillWidth:true;spacing:9
            SoftToggle {id:enhanced;text:"强化配置规划与长音记忆 · 下次训练生效";checked:((panel.status.config||{}).learning_profile||"plan-sustain-v1")==="plan-sustain-v1";enabled:!panel.active&&!!panel.status.learning_profiles;disabledReason:"训练期间不能修改；旧服务需加载新链路"}
            FancyButton {objectName:"transformerRebuildTrain";text:"重切片并训练 "+panel.trainingVersion;primary:true;enabled:!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("transformer-both")}
            FancyButton {text:"复用旧缓存升级并训练";enabled:!!panel.status.upgrade_cache_ready&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:panel.status.upgrade_cache_reason||"需要完整的旧版语义缓存";onClicked:panel.run("transformer-upgrade")}
            FancyButton {text:"使用现有缓存从零训练";enabled:panel.cacheUsable&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:panel.status.cache_reason||"需要完整的多尺度缓存";onClicked:panel.run("transformer")}
            FancyButton {text:"使用现有缓存微调";primary:true;enabled:panel.cacheUsable&&panel.canFinetune&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:panel.canFinetune?(panel.status.cache_reason||"需要完整的多尺度缓存"):"请选择兼容的 MERT Transformer 检查点";onClicked:panel.run("transformer-finetune")}
            FancyButton {text:"保存参数";enabled:!panel.active&&!panel.pending&&!panel.controller.actionPending;onClicked:panel.run("save")}
            FancyButton {text:panel.showPlannerTools?"收起兼容规划器":"兼容规划器工具";enabled:!panel.active&&!panel.pending;onClicked:panel.showPlannerTools=!panel.showPlannerTools}
            FancyButton {visible:panel.showPlannerTools;text:"构建配置库";enabled:!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("build")}
            FancyButton {visible:panel.showPlannerTools;text:"构建并训练规划器";enabled:!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("both")}
            FancyButton {visible:panel.showPlannerTools;text:"复用配置库训练";enabled:!!panel.status.bank&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:"需要完整的 V5 配置库";onClicked:panel.run("train")}
            FancyButton {text:"暂停";enabled:panel.active&&panel.p.state!=="paused"&&!panel.pending;onClicked:panel.run("pause")}
            FancyButton {text:"继续";enabled:panel.active&&panel.p.state==="paused"&&!panel.pending;onClicked:panel.run("resume")}
            FancyButton {text:"停止任务";danger:true;enabled:panel.active&&!panel.pending;onClicked:panel.run("stop")}
        }
        Rectangle {Layout.fillWidth:true;implicitHeight:48;radius:16;color:panel.status.semantic_cache_ready||panel.status.upgrade_cache_ready?"#704ee0b2":"#70fff2f2";border.color:panel.status.semantic_cache_ready||panel.status.upgrade_cache_ready?"#8859c9aa":"#88e8a8b1"
            Text {anchors.fill:parent;anchors.margins:14;verticalAlignment:Text.AlignVCenter;wrapMode:Text.Wrap;color:panel.status.semantic_cache_ready||panel.status.upgrade_cache_ready?Theme.ink:"#914a5d";text:panel.cacheInputsEdited?"目录已修改 · 启动时校验缓存":panel.status.semantic_cache_ready?panel.status.cache_reason:panel.status.upgrade_cache_ready?"旧缓存可升级并复用音频特征":"⚠ "+(panel.status.cache_reason||"正在检查缓存")}
        }
        Text {text:"断点续训 / 微调的初始检查点";color:Theme.ink;font.bold:true}
        RowLayout {Layout.fillWidth:true
            SoftCombo {id:resumePicker;objectName:"trainingCheckpointPicker";Layout.fillWidth:true;Layout.minimumWidth:0;model:[];textRole:"label";valueRole:"path";enabled:!panel.active
                implicitHeight:48;leftPadding:18;rightPadding:42;hoverEnabled:true
                background:Rectangle {radius:18;color:resumePicker.down?"#d4ffe4e6":resumePicker.hovered?"#c9fff5f5":"#bcfffbfa";border.width:1;border.color:resumePicker.activeFocus?Theme.focus:"#b7dfc6d0"
                    Behavior on color {ColorAnimation {duration:180;easing.type:Easing.OutCubic}}
                    Behavior on border.color {ColorAnimation {duration:180}}}
                displayText:currentIndex>=0?currentText:"选择已保存的检查点"}
            FancyButton {text:"从检查点续训";primary:true;enabled:!!panel.selectedCheckpoint&&!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("transformer-resume")}
        }
        Text {Layout.fillWidth:true;wrapMode:Text.WrapAnywhere;color:Theme.secondary;text:panel.p.checkpoint?"最近安全保存："+panel.p.saved_updates+" 次更新 · "+panel.p.checkpoint:"断点续训恢复检查点记录的训练目标、优化器和批次进度。总轮数包含已完成的轮数。"}
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12;text:"断点续训按检查点保存的 Batch 和梯度累积恢复；从零训练和微调使用上方设置。"}
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12;text:"微调使用兼容的 MERT Transformer 权重，重置优化器，学习率上限 0.00002。留空时自动选择，启动提示会列出所用检查点。"}
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12;text:"强化机制：规划参与事件解码，训练后期完全使用预测计划；长音状态只读取已发生动作。质量标注可放在训练集的 mct_quality.json。新增模块需完成有效训练后才能加载生成。"}
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;font.pixelSize:12
              text:"MERT 双流 Transformer 使用上方 Batch、梯度累积、加载进程和学习参数。微调沿用所选权重。达到训练时限会在优化器步结束后保存并停止。"}
        ParamField {id:audit;objectName:"plannerAuditSamples";visible:panel.showPlannerTools;Layout.fillWidth:true;enabled:!panel.active;text:"256";label:"规划器无理标签原片段数";integerOnly:true;minimum:256;maximum:4096;helpText:"兼容规划器按此数量抽取片段生成反例，另有歌曲隔离验证样本。";largeEffect:"检查耗时增加，反例覆盖更广。";smallEffect:"检查更快，但泛化评估更不稳定。"}
        GridLayout {Layout.fillWidth:true;columns:width>700?2:1;columnSpacing:10
            ParamField {id:decay;Layout.fillWidth:true;enabled:!panel.active;text:"0.01";label:"Weight decay";minimum:0;maximum:1;helpText:"AdamW 权重衰减，抑制过拟合。";largeEffect:"约束更强，过大可能欠拟合。";smallEffect:"约束更弱，可能过拟合。"}
            ParamField {id:clip;Layout.fillWidth:true;enabled:!panel.active;text:"1";label:"梯度裁剪";minimum:0.01;maximum:100;helpText:"梯度范数的上限。";largeEffect:"允许更大的更新，可能不稳定。";smallEffect:"限制更新，过小收敛缓慢。"}
        }
        GridLayout {visible:panel.transformerProgress||panel.showPlannerTools;Layout.fillWidth:true;columns:width>800?4:2;columnSpacing:10;rowSpacing:10
            Repeater {model:panel.details.metrics||[]
                Rectangle {Layout.fillWidth:true;implicitHeight:80;radius:18;color:"#70ffffff";border.color:"#88cfb9c4"
                    ColumnLayout {anchors.fill:parent;anchors.margins:14;spacing:7
                        Text {text:modelData.label;color:Theme.secondary;font.pixelSize:12}
                        Text {Layout.fillWidth:true;text:modelData.value;color:Theme.ink;font.pixelSize:19;font.bold:true;elide:Text.ElideRight}
                    }
                }
            }
        }
        Rectangle {visible:panel.transformerProgress||panel.showPlannerTools;Layout.fillWidth:true;implicitHeight:165;radius:20;color:"#70ffffff";border.color:"#88cfb9c4"
            ColumnLayout {anchors.fill:parent;anchors.margins:16;spacing:10
                Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.ink;text:panel.p.error||panel.details.message||("阶段："+(panel.details.stage||"等待")+" · "+(panel.p.batch||0)+" / "+(panel.p.batches||0)+" · Epoch "+(panel.p.epoch||0)+" / "+(panel.p.epochs||epochs.text))}
                Text {text:panel.details.progress_label||("总训练进度 · "+Math.round((panel.details.total||0)*100)+"%");color:Theme.ink;font.bold:true;font.pixelSize:18}
                ProgressBar {id:overallProgress;Layout.fillWidth:true;implicitHeight:24;from:0;to:1;value:panel.details.progress_fraction??panel.details.total??0
                    background:Rectangle {radius:10;color:"#bfdccbd2"}
                    contentItem:Item {Rectangle {width:parent.width*overallProgress.visualPosition;height:parent.height;radius:10;color:Theme.accent;Behavior on width {NumberAnimation {duration:450;easing.type:Easing.OutCubic}}}}
                }
                Text {Layout.fillWidth:true;wrapMode:Text.Wrap;visible:!!text;text:panel.details.progress_note??("当前阶段进度 · "+Math.round((panel.details.batch||0)*100)+"% · "+(panel.details.stage||"等待"));color:Theme.secondary}
                Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;visible:!!panel.p.training_version;text:"任务训练目标 · "+(panel.p.training_version||"")}
            }
        }
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary
            readonly property var phase:panel.p.phase_timing || null
            visible:!!phase && panel.transformerProgress
            text:!phase ? "" : (phase.resumed_batch ? "最近完成的续训段" : "最近完成的一轮")
                 +" · 训练 "+Number(phase.train_seconds).toFixed(1)+" 秒"
                 +" · 验证 "+Number(phase.validation_seconds).toFixed(1)+" 秒"
                 +" · 保存 "+Number(phase.checkpoint_seconds).toFixed(1)+" 秒"
                 +" · 合计 "+Number(phase.epoch_seconds).toFixed(1)+" 秒"
        }
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:Theme.secondary;text:"音乐结构由 All-In-One 语义段落识别提供 intro / verse / chorus 等角色；低置信度不会伪造主副歌。通过无理检查也不等于官谱质量。"}
        Text {Layout.fillWidth:true;wrapMode:Text.WrapAnywhere;color:Theme.secondary;text:"Transformer 检查点（含旧版可选）："+(((panel.status.transformer_checkpoints||[])[0]||{}).path||"尚未训练")+"\n兼容规划器检查点："+(panel.status.checkpoint||"尚未就绪")+"\n当前任务："+(panel.status.job_folder||"—")+"\n运行方式：BF16/FP16 AMP · TF32 · Fused AdamW；损失下降不等于整谱质量通过。"}
        FancyButton {text:panel.followLog?"日志：跟随底部":"日志：已锁定";onClicked:{panel.frozenLog=panel.status.log||JSON.stringify(panel.p,null,2);panel.followLog=!panel.followLog}}
        ScrollView {id:logView;Layout.fillWidth:true;Layout.preferredHeight:145;clip:true
            TextArea {readOnly:true;wrapMode:TextEdit.Wrap;font.family:"Consolas";font.pixelSize:11;color:"#47627e";background:Rectangle {radius:14;color:"#60ffffff"}
                text:panel.followLog?(panel.status.log||JSON.stringify(panel.p,null,2)):panel.frozenLog
                onTextChanged:Qt.callLater(function(){if(panel.followLog&&logView.contentItem)logView.contentItem.contentY=Math.max(0,logView.contentItem.contentHeight-logView.contentItem.height)})
            }
        }
    }
}
