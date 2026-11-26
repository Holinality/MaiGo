import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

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
    property bool pending: false
    property bool configLoaded: false
    property string selectedCheckpoint: ""
    property bool showPlannerTools: false
    property bool transformerProgress: p.architecture==="context_transformer"||p.operation==="transformer"||p.operation==="transformer-both"||p.operation==="transformer-upgrade"
    readonly property string trainingVersion: status.version || "0.6.0"
    readonly property string taskStatus: active ? (p.state==="paused" ? "已暂停" : status.progress_stalled ? "进度未更新" : "运行中")
                                               : ({complete:"已完成",failed:"失败",stopped:"已停止",interrupted:"异常中断"})[p.state] || "未运行"
    function restoreConfig(){const c=status.config||{};if((configLoaded&&!active)||c.epochs===undefined)return;source.text=String(c.source||defaultSource);cache.text=String(c.cache||defaultCache);epochs.text=String(c.epochs);batch.text=String(c.batch_size||4);accum.text=String(c.gradient_accumulation||8);workers.text=String(c.num_workers===undefined?2:c.num_workers);lr.text=String(c.learning_rate||0.0003);hours.text=String(c.hours===undefined?8:c.hours);patience.text=String(c.early_stopping_patience||5);warmup.text=String(c.warmup_fraction===undefined?0.05:c.warmup_fraction);minlr.text=String(c.min_lr_ratio===undefined?0.1:c.min_lr_ratio);audit.text=String(c.audit_samples||64);decay.text=String(c.weight_decay===undefined?0.01:c.weight_decay);clip.text=String(c.grad_clip||1);configLoaded=true}
    onStatusChanged:Qt.callLater(restoreConfig)
    Component.onCompleted:restoreConfig()
    function learningValue(){return enhanced.checked?"plan-sustain-v1":"audio-context-v1"}
    implicitHeight: content.implicitHeight + 40
    function values() { const data={source:source.text,cache:cache.text,epochs:Number(epochs.text),batch_size:Number(batch.text),gradient_accumulation:Number(accum.text),num_workers:Number(workers.text),learning_rate:Number(lr.text),hours:Number(hours.text),early_stopping_patience:Number(patience.text),warmup_fraction:Number(warmup.text),min_lr_ratio:Number(minlr.text),audit_samples:Number(audit.text),weight_decay:Number(decay.text),grad_clip:Number(clip.text)};if(status.learning_profiles)data.learning_profile=learningValue();return data }
    function run(action) { const data=["build","train","both","save","transformer","transformer-both","transformer-upgrade","transformer-resume","transformer-finetune"].indexOf(action)>=0?values():({});if(action==="transformer-resume"||action==="transformer-finetune")data.checkpoint=selectedCheckpoint;pending=true; releasePending.restart(); controller.v4Action(action,data) }
    Timer {id:releasePending;interval:2000;onTriggered:panel.pending=false}
    ColumnLayout {
        id:content
        anchors.left:parent.left;anchors.right:parent.right;anchors.top:parent.top;anchors.margins:20
        spacing:14
        RowLayout {Layout.fillWidth:true
            Text {objectName:"transformerTrainingTitle";text:(status.app_name||"Mai Go!!!!!")+" v"+panel.trainingVersion+" · Transformer 训练";color:"#28567b";font.pixelSize:18;font.bold:true}
            Item {Layout.fillWidth:true}
            Pill {objectName:"transformerTaskStatus";text:panel.transformerProgress && panel.taskStatus!=="未运行"
                       ? (panel.active?"本次任务":"上次任务")+(panel.p.training_version?" · "+panel.p.training_version:"")+" · "+panel.taskStatus
                       : panel.active?"规划器运行中":"未运行"}
        }
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:"#46566b";font.pixelSize:12
            text:"训练学习快速出音的键位变化和上下段配置衔接，并加强已标记的非法组合监督。训练集相同且缓存已通过校验时，可直接使用现有切片。"}
        Text {Layout.fillWidth:true;visible:!!panel.status.progress_stalled;wrapMode:Text.Wrap;color:"#a44468";font.pixelSize:12
            text:"任务进程仍在，但超过 2 分钟没有进度更新。请查看本次日志；可安全请求暂停或停止，不会自动删除缓存和检查点。"}
        RowLayout {Layout.fillWidth:true
            SoftField {id:source;Layout.fillWidth:true;enabled:!panel.active;text:panel.defaultSource;placeholderText:"谱面训练集目录"}
            FancyButton {text:"训练集目录";enabled:!panel.active;onClicked:{const path=panel.controller.pickPath("source_dir");if(path)source.text=path}}
        }
        RowLayout {Layout.fillWidth:true
            SoftField {id:cache;Layout.fillWidth:true;enabled:!panel.active;text:panel.defaultCache;placeholderText:"已有完整音频缓存目录"}
            FancyButton {text:"音频缓存";enabled:!panel.active;onClicked:{const path=panel.controller.pickPath("source_dir");if(path)cache.text=path}}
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
        RowLayout {Layout.fillWidth:true;spacing:10
            ParamField {id:patience;Layout.fillWidth:true;enabled:!panel.active;text:"5";label:"早停耐心";integerOnly:true;minimum:1;maximum:50;helpText:"连续多少轮验证集指标没有改善后停止。";largeEffect:"给模型更多恢复机会。";smallEffect:"更早停止，节省训练时间。"}
            ParamField {id:warmup;Layout.fillWidth:true;enabled:!panel.active;text:"0.05";label:"Warmup 比例";minimum:0;maximum:0.5;helpText:"前段更新线性升到基础学习率，避免后训练首步震荡。";largeEffect:"启动更平稳，但前期学习更慢。";smallEffect:"更快进入主学习率。"}
            ParamField {id:minlr;Layout.fillWidth:true;enabled:!panel.active;text:"0.1";label:"最低 LR 比例";minimum:0.01;maximum:1;helpText:"余弦衰减末端保留的基础学习率比例。";largeEffect:"末段仍可调整，可能破坏最佳点。";smallEffect:"末段更稳定，但收敛幅度更小。"}
        }
        Flow {Layout.fillWidth:true;spacing:9
            SoftToggle {id:enhanced;text:"强化配置规划与长音记忆 · 下次训练生效";checked:((panel.status.config||{}).learning_profile||"plan-sustain-v1")==="plan-sustain-v1";enabled:!panel.active&&!!panel.status.learning_profiles;disabledReason:"训练期间不能修改；旧服务需加载新链路"}
            FancyButton {objectName:"transformerRebuildTrain";text:"重切片并训练 "+panel.trainingVersion;primary:true;enabled:!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("transformer-both")}
            FancyButton {text:"复用旧缓存升级并训练";enabled:!!panel.status.upgrade_cache_ready&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:panel.status.upgrade_cache_reason||"需要完整的旧版语义缓存";onClicked:panel.run("transformer-upgrade")}
            FancyButton {text:"使用现有缓存从零训练";enabled:!!panel.status.semantic_cache_ready&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:panel.status.cache_reason||"需要完整的多尺度缓存";onClicked:panel.run("transformer")}
            FancyButton {text:"使用现有缓存微调";primary:true;enabled:!!panel.status.semantic_cache_ready&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:panel.status.cache_reason||"需要完整的多尺度缓存";onClicked:panel.run("transformer-finetune")}
            FancyButton {text:"保存参数";enabled:!panel.active&&!panel.pending&&!panel.controller.actionPending;onClicked:panel.run("save")}
            FancyButton {text:panel.showPlannerTools?"收起兼容规划器":"兼容规划器工具";enabled:!panel.active&&!panel.pending;onClicked:panel.showPlannerTools=!panel.showPlannerTools}
            FancyButton {visible:panel.showPlannerTools;text:"构建配置库";enabled:!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("build")}
            FancyButton {visible:panel.showPlannerTools;text:"构建并训练规划器";enabled:!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("both")}
            FancyButton {visible:panel.showPlannerTools;text:"复用配置库训练";enabled:!!panel.status.bank&&!panel.active&&!panel.otherBusy&&!panel.pending;disabledReason:"需要完整的 V5 配置库";onClicked:panel.run("train")}
            FancyButton {text:"暂停";enabled:panel.active&&panel.p.state!=="paused"&&!panel.controller.actionPending;onClicked:panel.run("pause")}
            FancyButton {text:"继续";enabled:panel.active&&panel.p.state==="paused"&&!panel.controller.actionPending;onClicked:panel.run("resume")}
            FancyButton {text:"停止任务";danger:true;enabled:panel.active&&!panel.controller.actionPending;onClicked:panel.run("stop")}
        }
        Rectangle {Layout.fillWidth:true;implicitHeight:48;radius:16;color:panel.status.semantic_cache_ready||panel.status.upgrade_cache_ready?"#704ee0b2":"#70fff2f2";border.color:panel.status.semantic_cache_ready||panel.status.upgrade_cache_ready?"#8859c9aa":"#88e8a8b1"
            Text {anchors.fill:parent;anchors.margins:14;verticalAlignment:Text.AlignVCenter;wrapMode:Text.Wrap;color:panel.status.semantic_cache_ready||panel.status.upgrade_cache_ready?"#28567b":"#914a5d";text:panel.status.semantic_cache_ready?"✓ 多尺度缓存已校验 · 可用于 "+panel.trainingVersion+" 训练":panel.status.upgrade_cache_ready?"✓ 旧缓存可升级并复用音频特征":"⚠ "+(panel.status.cache_reason||"正在检查缓存")}
        }
        Text {text:"断点续训 / 微调的初始检查点";color:"#28567b";font.bold:true}
        RowLayout {Layout.fillWidth:true
            SoftCombo {id:resumePicker;Layout.fillWidth:true;Layout.minimumWidth:0;model:panel.status.transformer_checkpoints||[];textRole:"label";enabled:!panel.active
                implicitHeight:48;leftPadding:18;rightPadding:42;hoverEnabled:true
                background:Rectangle {radius:18;color:resumePicker.down?"#b8e7f3ff":resumePicker.hovered?"#98eff8ff":"#70f5faff";border.width:1;border.color:resumePicker.activeFocus?"#78b5e4":"#90c9dfef"
                    Behavior on color {ColorAnimation {duration:180;easing.type:Easing.OutCubic}}
                    Behavior on border.color {ColorAnimation {duration:180}}}
                popup:Popup {y:resumePicker.height+7;width:resumePicker.width;padding:7;implicitHeight:Math.min(260,contentItem.implicitHeight+14)
                    background:Rectangle {radius:18;color:"#f2f7fcff";border.color:"#b8d8ee"}
                    contentItem:ListView {clip:true;implicitHeight:contentHeight;model:resumePicker.popup.visible?resumePicker.delegateModel:null;currentIndex:resumePicker.highlightedIndex;ScrollIndicator.vertical:ScrollIndicator {}}
                    enter:Transition {NumberAnimation {property:"opacity";from:0;to:1;duration:140;easing.type:Easing.OutCubic}}
                    exit:Transition {NumberAnimation {property:"opacity";from:1;to:0;duration:100}}}
                delegate:ItemDelegate {width:resumePicker.width-12;height:38;highlighted:resumePicker.highlightedIndex===index
                    contentItem:Text {text:modelData.label;color:"#28567b";elide:Text.ElideRight;verticalAlignment:Text.AlignVCenter;font.pixelSize:12}
                    background:Rectangle {radius:10;color:highlighted?"#dceeff":"transparent"}}
                onActivated:panel.selectedCheckpoint=model[currentIndex].path
                Component.onCompleted:currentIndex=-1
                onModelChanged:{currentIndex=-1;for(let i=0;i<count;i++)if(model[i].path===panel.selectedCheckpoint){currentIndex=i;break}}
                displayText:currentIndex>=0?currentText:"选择已保存的检查点"}
            FancyButton {text:"从检查点续训";primary:true;enabled:!!panel.selectedCheckpoint&&!panel.active&&!panel.otherBusy&&!panel.pending;onClicked:panel.run("transformer-resume")}
        }
        Text {Layout.fillWidth:true;wrapMode:Text.WrapAnywhere;color:"#46566b";text:panel.p.checkpoint?"最近安全保存："+panel.p.saved_updates+" 次更新 · "+panel.p.checkpoint:"断点续训恢复检查点记录的训练目标、优化器和批次进度。总轮数包含已完成的轮数。"}
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:"#46566b";font.pixelSize:12;text:"要用旧权重学习 "+panel.trainingVersion+" 的新目标，请选择检查点后点「使用现有缓存微调」。微调重置优化器，学习率上限 0.00002。留空时自动选择，启动提示会列出所用检查点。"}
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:"#46566b";font.pixelSize:12;text:"强化机制：规划参与事件解码，训练后期完全使用预测计划；长音状态只读取已发生动作。质量标注可放在训练集的 mct_quality.json。新增模块需完成有效训练后才能加载生成。"}
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:"#46566b";font.pixelSize:12
              text:"Transformer：独立 38.3M 事件模型，使用上方 Batch、梯度累积、加载进程及学习参数；后训练沿用所选权重。到达时限会保存并停止，切片完整后直接训练。"}
        GridLayout {Layout.fillWidth:true;columns:width>700?3:1;columnSpacing:10
            ParamField {id:audit;Layout.fillWidth:true;enabled:!panel.active;text:"64";label:"无理标签原片段数";integerOnly:true;minimum:16;maximum:4096;helpText:"抽取这些原片段并生成多类扰动，另有歌曲隔离验证样本。";largeEffect:"检查耗时增加，反例覆盖更广。";smallEffect:"检查更快，但泛化评估更不稳定。"}
            ParamField {id:decay;Layout.fillWidth:true;enabled:!panel.active;text:"0.01";label:"Weight decay";minimum:0;maximum:1;helpText:"AdamW 权重衰减，抑制过拟合。";largeEffect:"约束更强，过大可能欠拟合。";smallEffect:"约束更弱，可能过拟合。"}
            ParamField {id:clip;Layout.fillWidth:true;enabled:!panel.active;text:"1";label:"梯度裁剪";minimum:0.01;maximum:100;helpText:"梯度范数的上限。";largeEffect:"允许更大的更新，可能不稳定。";smallEffect:"限制更新，过小收敛缓慢。"}
        }
        GridLayout {visible:panel.transformerProgress||panel.showPlannerTools;Layout.fillWidth:true;columns:width>800?4:2;columnSpacing:10;rowSpacing:10
            Repeater {model:panel.details.metrics||[]
                Rectangle {Layout.fillWidth:true;implicitHeight:80;radius:18;color:"#70ffffff";border.color:"#88d8e8f7"
                    ColumnLayout {anchors.fill:parent;anchors.margins:14;spacing:7
                        Text {text:modelData.label;color:"#46566b";font.pixelSize:12}
                        Text {Layout.fillWidth:true;text:modelData.value;color:"#28567b";font.pixelSize:19;font.bold:true;elide:Text.ElideRight}
                    }
                }
            }
        }
        Rectangle {visible:panel.transformerProgress||panel.showPlannerTools;Layout.fillWidth:true;implicitHeight:165;radius:20;color:"#70ffffff";border.color:"#88d8e8f7"
            ColumnLayout {anchors.fill:parent;anchors.margins:16;spacing:10
                Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:"#28567b";text:panel.p.error||("阶段："+(panel.p.stage||"等待")+" · "+(panel.p.batch||0)+" / "+(panel.p.batches||0)+" · Epoch "+(panel.p.epoch||0)+" / "+(panel.p.epochs||epochs.text))}
                Text {text:"总训练进度 · "+Math.round((panel.details.total||0)*100)+"%";color:"#28567b";font.bold:true;font.pixelSize:18}
                ProgressBar {id:overallProgress;Layout.fillWidth:true;implicitHeight:24;from:0;to:1;value:panel.details.total||0
                    background:Rectangle {radius:10;color:"#b6dce8f6"}
                    contentItem:Item {Rectangle {width:parent.width*overallProgress.visualPosition;height:parent.height;radius:10;color:"#73b7ea";Behavior on width {NumberAnimation {duration:450;easing.type:Easing.OutCubic}}}}
                }
                Text {text:"当前阶段进度 · "+Math.round((panel.details.batch||0)*100)+"% · "+(panel.details.stage||"等待");color:"#46566b"}
                Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:"#46566b";visible:!!panel.p.training_version;text:"任务训练目标 · "+(panel.p.training_version||"")}
            }
        }
        Text {Layout.fillWidth:true;wrapMode:Text.Wrap;color:"#46566b";text:"音乐结构由 All-In-One 语义段落识别提供 intro / verse / chorus 等角色；低置信度不会伪造主副歌。通过无理检查也不等于官谱质量。"}
        Text {Layout.fillWidth:true;wrapMode:Text.WrapAnywhere;color:"#46566b";text:"Transformer 检查点（含旧版可选）："+(((panel.status.transformer_checkpoints||[])[0]||{}).path||"尚未训练")+"\n兼容规划器检查点："+(panel.status.checkpoint||"尚未就绪")+"\n当前任务："+(panel.status.job_folder||"—")+"\n运行方式：BF16/FP16 AMP · TF32 · Fused AdamW；损失下降不等于整谱质量通过。"}
        FancyButton {text:panel.followLog?"日志：跟随底部":"日志：已锁定";onClicked:{panel.frozenLog=panel.status.log||JSON.stringify(panel.p,null,2);panel.followLog=!panel.followLog}}
        ScrollView {id:logView;Layout.fillWidth:true;Layout.preferredHeight:145;clip:true
            TextArea {readOnly:true;wrapMode:TextEdit.Wrap;font.family:"Consolas";font.pixelSize:11;color:"#47627e";background:Rectangle {radius:14;color:"#60ffffff"}
                text:panel.followLog?(panel.status.log||JSON.stringify(panel.p,null,2)):panel.frozenLog
                onTextChanged:Qt.callLater(function(){if(panel.followLog&&logView.contentItem)logView.contentItem.contentY=Math.max(0,logView.contentItem.contentHeight-logView.contentItem.height)})
            }
        }
    }
}
