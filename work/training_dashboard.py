from __future__ import annotations

import argparse
import json
import math
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
import warnings
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock, Timer

import psutil
import utf8_runtime
from app_version import APP_NAME, RELEASE_NAME, VERSION
from chart_preview import PreviewRegistry, open_miacode, send_media
from release_runtime import initialize
initialize()
import v3_dashboard
import mct_v4_dashboard


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output-5070"
CONFIG_PATH = ROOT / "configs" / "default.json"
HTML_PATH = Path(__file__).with_name("training_dashboard.html")
ASSET_DIR = Path(__file__).with_name("assets")
STARTED_AT = time.time()
PROCESS_PATH = OUTPUT / "dashboard_process.json"
CONTROL_LOG = OUTPUT / "training_console.log"
GEN_PROCESS_PATH = OUTPUT / "generation_process.json"
GEN_LOG = OUTPUT / "generation_console.log"
CONTROL_TOKEN = secrets.token_urlsafe(24)
CONTROL_LOCK = RLock()
PUBLICATION_LOCK = RLock()
PUBLICATION_CACHE = {}


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {} if default is None else default


def safe_stat(path: Path) -> dict:
    try:
        stat = path.stat()
        return {
            "name": path.name,
            "path": str(path),
            "size_bytes": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        }
    except OSError:
        return {"name": path.name, "path": str(path), "missing": True}


def gpu_info() -> dict:
    fields = [
        "name", "driver_version", "utilization.gpu", "memory.used", "memory.total",
        "temperature.gpu", "power.draw", "power.limit", "clocks.sm",
    ]
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, creationflags=flags, check=True,
        )
        values = [item.strip() for item in result.stdout.splitlines()[0].split(",")]
        data = dict(zip(fields, values))
        return {
            "available": True,
            "name": data["name"],
            "driver": data["driver_version"],
            "utilization": number(data["utilization.gpu"]),
            "memory_used_mb": number(data["memory.used"]),
            "memory_total_mb": number(data["memory.total"]),
            "temperature_c": number(data["temperature.gpu"]),
            "power_w": number(data["power.draw"]),
            "power_limit_w": number(data["power.limit"]),
            "clock_mhz": number(data["clocks.sm"]),
        }
    except (OSError, subprocess.SubprocessError, IndexError):
        return {"available": False}


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def model_parameters(config: dict) -> int | None:
    try:
        warnings.filterwarnings("ignore", category=UserWarning)
        sys.path.insert(0, str(ROOT / "work"))
        from model_v2 import ChartTransformerV2, ModelConfig, parameter_count

        model = ChartTransformerV2(ModelConfig(**config["model"]))
        return parameter_count(model)
    except Exception:
        return None


CONFIG = read_json(CONFIG_PATH)
PARAMETERS = model_parameters(CONFIG)


EDITABLE_FIELDS = {
    "training": {
        "batch_size": (int, 1, 32),
        "gradient_accumulation": (int, 1, 128),
        "epochs": (int, 1, 100),
        "learning_rate": (float, 1e-7, 1.0),
        "weight_decay": (float, 0.0, 1.0),
        "num_workers": (int, 0, 16),
        "clip_grad_norm": (float, 0.01, 100.0),
        "early_stopping_patience": (int, 1, 50),
    },
    "hardware": {
        "allow_amp": (bool, None, None),
        "allow_bfloat16": (bool, None, None),
        "allow_flash_attention": (bool, None, None),
        "allow_mem_efficient_attention": (bool, None, None),
        "allow_cudnn_attention": (bool, None, None),
        "fused_adamw": (bool, None, None),
    },
}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def append_control_log(message: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with CONTROL_LOG.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"[{stamp}] [dashboard] {message}\n")


def process_matches(process: psutil.Process, created: float | None = None) -> bool:
    try:
        if created is not None and abs(process.create_time() - created) > 2:
            return False
        command = " ".join(process.cmdline()).lower()
        return "train_transformer_5070.py" in command and str(ROOT).lower() in command
    except (psutil.Error, OSError):
        return False


def training_process() -> psutil.Process | None:
    record = read_json(PROCESS_PATH, {})
    if record.get("pid"):
        try:
            process = psutil.Process(int(record["pid"]))
            if process_matches(process, number(record.get("created"))):
                return process
        except (psutil.Error, ValueError):
            pass
    # Recover control after a dashboard restart, but only claim this exact project.
    for process in psutil.process_iter(["pid", "cmdline", "create_time"]):
        if process_matches(process):
            atomic_json(PROCESS_PATH, {"pid": process.pid, "created": process.create_time()})
            return process
    return None


def process_state() -> tuple[str, psutil.Process | None]:
    process = training_process()
    if process is None:
        return "stopped", None
    try:
        family = [process, *process.children(recursive=True)]
        statuses = {item.status() for item in family if item.is_running()}
        stopped = {getattr(psutil, "STATUS_STOPPED", "stopped"),
                   getattr(psutil, "STATUS_TRACING_STOP", "tracing-stop")}
        return ("paused" if statuses and statuses <= stopped else "running"), process
    except psutil.Error:
        return "stopped", None


def process_family(process: psutil.Process) -> list[psutil.Process]:
    try:
        return [process, *process.children(recursive=True)]
    except psutil.Error:
        return [process]


def run_preflight() -> str:
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    script = ROOT / "work" / "preflight_5070.py"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run([str(python), str(script)], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', timeout=180, creationflags=flags)
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode:
        raise RuntimeError("启动前检查失败：\n" + output[-3000:])
    return output


def start_training() -> dict:
    if mct_v4_dashboard.status()['active'] or generation_process():
        raise RuntimeError('新版本训练或生成任务正在运行，请先停止')
    if v3_dashboard.status()['active']:
        raise RuntimeError('v3 切片/训练正在运行，请先停止 v3 任务')
    state, _ = process_state()
    if state != "stopped":
        raise RuntimeError("训练进程已经存在")
    preflight = run_preflight()
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    script = ROOT / "work" / "train_transformer_5070.py"
    latest = OUTPUT / "latest.pt"
    baseline = ROOT / "checkpoint" / "m40_epoch3_latest.pt"
    resume = latest if latest.is_file() else baseline
    command = [str(python), "-u", str(script), "--config", str(CONFIG_PATH),
               "--train", "--resume", str(resume)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    append_control_log("预检通过，启动训练；resume=" + str(resume))
    append_control_log(preflight.replace("\n", " | "))
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with CONTROL_LOG.open("a", encoding="utf-8", newline="\n") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=flags)
    created = psutil.Process(process.pid).create_time()
    atomic_json(PROCESS_PATH, {"pid": process.pid, "created": created,
                               "resume": str(resume), "started": time.time()})
    return {"ok": True, "state": "running", "pid": process.pid, "resume": str(resume)}


def pause_training() -> dict:
    state, process = process_state()
    if process is None or state != "running":
        raise RuntimeError("没有可暂停的运行中训练")
    family = process_family(process)
    for item in reversed(family):
        try:
            item.suspend()
        except psutil.Error:
            pass
    append_control_log("训练已暂停（进程保留在内存/显存中）")
    return {"ok": True, "state": "paused", "processes": len(family)}


def resume_training() -> dict:
    state, process = process_state()
    if process is None or state != "paused":
        raise RuntimeError("没有可继续的已暂停训练")
    family = process_family(process)
    for item in family:
        try:
            item.resume()
        except psutil.Error:
            pass
    append_control_log("训练已继续")
    return {"ok": True, "state": "running", "processes": len(family)}


def stop_training() -> dict:
    state, process = process_state()
    if process is None:
        raise RuntimeError("没有可停止的训练进程")
    family = process_family(process)
    if state == "paused":
        for item in family:
            try:
                item.resume()
            except psutil.Error:
                pass
    for item in reversed(family):
        try:
            item.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(family, timeout=5)
    for item in alive:
        try:
            item.kill()
        except psutil.Error:
            pass
    append_control_log("训练已停止；未完成 epoch 的批次进度不会成为新检查点")
    try:
        PROCESS_PATH.unlink()
    except OSError:
        pass
    return {"ok": True, "state": "stopped", "processes": len(family)}


def set_training_deadline(hours: float) -> dict:
    if not 0.25 <= hours <= 72:
        raise ValueError("最长运行时间必须在 0.25 到 72 小时之间")
    state, process = process_state()
    if process is None or state not in ("running", "paused"):
        raise RuntimeError("请先启动训练")
    record = read_json(PROCESS_PATH, {})
    record.update(pid=process.pid, created=process.create_time(),
                  deadline=time.time() + hours * 3600, deadline_hours=hours)
    atomic_json(PROCESS_PATH, record)
    append_control_log(f"已设置最长运行 {hours:g} 小时；到点未完成将自动暂停")
    return {"ok": True, "deadline": record["deadline"]}


def watchdog_tick() -> None:
    try:
        record = read_json(PROCESS_PATH, {})
        deadline = number(record.get("deadline"))
        state, process = process_state()
        if deadline and process is not None and state == "running" and time.time() >= deadline:
            pause_training()
            append_control_log("达到最长运行时间，守护器已自动暂停训练")
    finally:
        timer = Timer(15, watchdog_tick)
        timer.daemon = True
        timer.start()


def update_config(changes: dict) -> dict:
    global CONFIG
    state, _ = process_state()
    if state != "stopped":
        raise RuntimeError("请先停止训练，再修改参数")
    if not isinstance(changes, dict):
        raise ValueError("配置格式无效")
    current = read_json(CONFIG_PATH)
    for section, rules in EDITABLE_FIELDS.items():
        incoming = changes.get(section, {})
        if not isinstance(incoming, dict):
            raise ValueError(f"{section} 必须是对象")
        unknown = set(incoming) - set(rules)
        if unknown:
            raise ValueError("不允许修改参数：" + ", ".join(sorted(unknown)))
        for key, value in incoming.items():
            expected, minimum, maximum = rules[key]
            if expected is bool:
                if type(value) is not bool:
                    raise ValueError(f"{key} 必须是开关值")
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{key} 必须是数字")
                value = expected(value)
                if not minimum <= value <= maximum:
                    raise ValueError(f"{key} 必须在 {minimum} 到 {maximum} 之间")
            current[section][key] = value
    backup = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".bak")
    shutil.copy2(CONFIG_PATH, backup)
    atomic_json(CONFIG_PATH, current)
    CONFIG = current
    append_control_log("训练参数已更新；旧配置备份：" + str(backup.relative_to(ROOT)))
    return {"ok": True, "config": editable_config()}


def editable_config() -> dict:
    config = read_json(CONFIG_PATH)
    return {section: {key: config.get(section, {}).get(key) for key in rules}
            for section, rules in EDITABLE_FIELDS.items()}


def recent_log(max_bytes: int = 24000) -> str:
    try:
        with CONTROL_LOG.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            return handle.read().decode("utf-8", errors="replace")[-max_bytes:]
    except OSError:
        return "尚无训练日志。"


def generation_process() -> psutil.Process | None:
    record = read_json(GEN_PROCESS_PATH, {})
    if not record.get("pid"):
        return None
    try:
        process = psutil.Process(int(record["pid"]))
        command = " ".join(process.cmdline()).lower()
        if (not record.get("created") or abs(process.create_time() - float(record["created"])) <= 2) \
                and any(name in command for name in ("generation_worker.py","generate_transformer_v2.py","generate_syntax_v3.py","generate_mct_v4.py","generate_context_v4.py")) and str(ROOT).lower() in command:
            return process
    except (psutil.Error, OSError, ValueError):
        pass
    return None


def publication_ready(output: Path) -> bool:
    """Verify once per immutable file state, not hash the whole song on every poll."""
    receipt = output.parent / 'publication-receipt.json'
    document = read_json(receipt, {})
    try:
        paths = (output, receipt, Path(document['audio']), Path(document['validation_report']))
        signature = tuple((str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths)
    except (KeyError, OSError, TypeError, ValueError):
        return False
    with PUBLICATION_LOCK:
        if PUBLICATION_CACHE.get('signature') == signature:
            return bool(PUBLICATION_CACHE['ready'])
        from generation_permits import verify_publication
        ready = verify_publication(output)
        PUBLICATION_CACHE.clear()
        PUBLICATION_CACHE.update(signature=signature, ready=ready)
        return ready


def generation_info() -> dict:
    process = generation_process()
    record = read_json(GEN_PROCESS_PATH, {})
    output = Path(record["output"]) if record.get("output") else None
    log = read_tail(Path(record.get('log') or GEN_LOG))
    result = None
    for line in reversed(log.splitlines()):
        try:
            candidate = json.loads(line)
        except (TypeError, json.JSONDecodeError):
            continue
        if (isinstance(candidate, dict) and output and
                candidate.get("requested_output", candidate.get("output")) == str(output)):
            result = candidate
            break
    if record.get('engine') in ('v4','v4-transformer') and output:
        composition=read_json(output.parent/'composition.json',{})
        if composition:
            final_gate=next((item.get('gate',{}) for item in reversed(composition.get('attempts',[])) if item.get('gate')), {})
            result={'passed':composition.get('passed',False),'playability':'passed' if composition.get('passed') else 'rejected',
                    'static_count':final_gate.get('static_count'),'dynamic_count':final_gate.get('dynamic_count'),
                    'checkpoint':(composition.get('transformer') or {}).get('checkpoint') or composition.get('checkpoint','MCT 0.4.0 配置规划器'),'report':str(output.parent/'composition.json'),
                    'timing':composition.get('timing',{}),
                    'slides':composition.get('quality',{}).get('metrics',{}).get('slides')}
            score = composition.get('chart_score') or {}
            reference = score.get('configuration', {}).get('references', {}).get('fit_source', {})
            result['chart_score'] = score.get('score')
            result['reference_geometry_overlap'] = reference.get('geometry', {}).get('overlap_score')
    job=read_json(output.parent/'generation-result.json',{}) if output else {}
    try:
        log_age=max(0.,time.time()-Path(record.get('log') or GEN_LOG).stat().st_mtime)
    except OSError:
        log_age=None
    ready=bool(output and output.is_file())
    if record.get('engine') in ('v4','v4-transformer'):
        ready=ready and bool(result and result.get('passed'))
        if ready:
            audio=Path(composition.get('audio',''))
            ready=audio.is_file()
        if ready:
            ready=publication_ready(output)
        ready=ready and job.get('state','completed')=='completed'
    state='running' if process else 'completed' if ready else 'cancelled' if record.get('cancel_requested') else job.get('state') or ('rejected' if result and result.get('passed') is False else 'interrupted' if record else 'idle')
    error=job.get('error')
    if state=='completed' and not ready:
        state='failed';error='结果记录已完成，但谱面或音频文件缺失，不能作为完整输出'
    if state=='interrupted':error='任务退出但未写入最终结果；请查看本次日志，不代表生成成功'
    return {
        "state": state,
        "error": error,
        "active": process is not None,
        "log_age_seconds": log_age,
        "progress_stalled": bool(process and log_age is not None and log_age>180),
        "engine": record.get('engine', 'v3'),
        "pid": process.pid if process else None,
        "output": str(output) if output else None,
        "output_ready": ready,
        "log": log,
        "result": result,
    }


def read_tail(path: Path, max_bytes: int = 24000) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            return handle.read().decode("utf-8", errors="replace")[-max_bytes:]
    except OSError:
        return "尚无日志。"


def pick_path(kind: str) -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if kind == "audio":
            value = filedialog.askopenfilename(title="选择音频", filetypes=[
                ("音频文件", "*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.opus *.wma"),
                ("所有文件", "*.*"),
            ])
        elif kind == "chart":
            value = filedialog.askopenfilename(title="选择谱面", filetypes=[
                ("maimai 谱面", "maidata.txt *.simai *.txt"), ("所有文件", "*.*")])
        elif kind == "sections":
            value = filedialog.askopenfilename(title="选择段落标注", filetypes=[("段落标注", "*.json *.csv *.lab"), ("所有文件", "*.*")])
        elif kind == "output":
            value = filedialog.askdirectory(title="选择生成结果目录")
        else:
            raise ValueError("未知的选择器类型")
        return value or ""
    finally:
        root.destroy()


def start_generation(options: dict) -> dict:
    engine = options.get('engine', 'v4')
    if engine not in ('v2','v3','v4','v4-transformer'):
        raise ValueError('未知谱面引擎')
    is_v4 = engine in ('v4', 'v4-transformer')
    from accent_priority import DEFAULT_MODE, DEFAULT_PLANNING_MODE
    mode = str(options.get('mode', DEFAULT_MODE if is_v4 else 'audio'))
    chart_type=options.get('chart_type','dx')
    version_raw=options.get('game_version')
    game_version=None
    if version_raw is not None and str(version_raw).strip():
        if not is_v4:
            raise ValueError('目标游戏版本仅支持 V4')
        from mct_game_versions import parse_game_version, validate_version_type
        game_version=parse_game_version(version_raw)
        validate_version_type(game_version,chart_type)
    if is_v4 and chart_type not in ('standard','dx'):
        raise ValueError('请选择标准或 DX 谱面')
    planning_mode = options.get('planning_mode', DEFAULT_PLANNING_MODE if is_v4 else 'joint')
    if planning_mode not in ('accent-first', 'joint', 'when-what-where', 'song-workload', 'locked-when'):
        raise ValueError('规划方式无效')
    if not is_v4 and planning_mode != 'joint':
        raise ValueError('三段规划仅支持 V4')
    if planning_mode in ('song-workload', 'locked-when') and mode != 'audio':
        raise ValueError('此规划方式适用于 Audio')
    seed = None
    seed_raw = options.get('seed')
    if is_v4 and seed_raw is not None and str(seed_raw).strip():
        try:
            if isinstance(seed_raw, bool):
                raise ValueError
            seed = int(seed_raw)
            if float(seed_raw) != seed or not 0 <= seed < 2**32:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise ValueError('随机种子必须为 0 到 4294967295 的整数') from None
    v4_state=mct_v4_dashboard.status()
    if v4_state['active'] and engine!='v4':
        raise RuntimeError('Transformer 训练中；如需边训练边预览，请选择“V4 配置规划器 · 基线”')
    if v3_dashboard.status()['active']:
        raise RuntimeError('v3 任务仍占用资源，请先停止 v3 任务再生成')
    if generation_process():
        raise RuntimeError("已有谱面生成任务正在运行")
    train_state, _ = process_state()
    if train_state == "running":
        raise RuntimeError("请先暂停训练，避免生成任务抢占 GPU")
    audio = Path(str(options.get("audio", ""))).expanduser()
    if not audio.is_file():
        raise ValueError("请选择有效的音频文件")
    if mode not in ("audio", "fit"):
        raise ValueError("生成模式无效")
    source = Path(str(options.get("source", ""))).expanduser() if options.get("source") else None
    if mode == "fit" and (source is None or not source.is_file()):
        raise ValueError("Fit 模式必须选择原谱面 maidata.txt")
    difficulty = int(options.get("difficulty", 5))
    if isinstance(options.get('difficulty',5),bool) or float(options.get('difficulty',5))!=difficulty:
        raise ValueError('难度槽必须为整数')
    level = float(options.get("level", 12.0))
    bpm = float(options.get("bpm", 0) or 0)
    offset_raw = str(options.get("offset", "")).strip()
    offset = float(offset_raw) if offset_raw else None
    if not 1 <= difficulty <= 7 or not 1 <= level <= 15.9 or not math.isfinite(bpm) or bpm < 0 or \
            (offset is not None and (not math.isfinite(offset) or abs(offset) > 3600)):
        raise ValueError("难度、定数、BPM 或乐曲偏移超出允许范围")
    checkpoint_key = str(options.get("checkpoint", "best"))
    candidates = {
        "best": OUTPUT / "best.pt",
        "latest": OUTPUT / "latest.pt",
        "baseline": ROOT / "checkpoint" / "m40_epoch3_best.pt",
    }
    checkpoint = candidates.get(checkpoint_key)
    if engine=='v4-transformer':
        choices=mct_v4_dashboard.transformer_checkpoints()
        selected=next((item for item in choices if item['path']==checkpoint_key),None)
        if selected is None:raise ValueError('请明确选择 MCT Transformer 检查点；不会换用规划器或旧模型')
        checkpoint=Path(selected['path'])
        if options.get('chart_type') not in ('standard','dx'):raise ValueError('请选择标准或 DX 谱面')
        planner_checkpoint=mct_v4_dashboard.status().get('checkpoint')
        if not planner_checkpoint or not Path(planner_checkpoint).is_file():
            raise ValueError('V4 Transformer 需要完整官谱配置规划器；请先完成 V4 配置库训练')
        if selected.get('generation_permit'):
            from generation_permits import supports
            if not supports(checkpoint,planner_checkpoint,mode,options.get('chart_type','dx'),int(options.get('difficulty',5))):
                raise ValueError('该预认证检查点不包含所选 Audio/Fit、标准/DX、难度槽组合')
    if engine=='v3':
        latest=v3_dashboard.status().get('checkpoint')
        checkpoint=Path(latest) if latest else None
        if checkpoint is None:raise ValueError('尚无 V3 训练检查点，请先完成新缓存训练；不会使用 V2 权重')
    if engine=='v4':
        latest=mct_v4_dashboard.status().get('checkpoint')
        checkpoint=Path(latest) if latest else None
        if checkpoint is None:raise ValueError('尚无完整 MCT 0.4.1 配置规划器：请构建配置库并训练，不会使用旧 V3 权重')
    if checkpoint is None:
        raise ValueError("检查点选项无效")
    if not checkpoint.is_file():
        raise ValueError(f"所选检查点不存在：{checkpoint.name}；请明确选择 latest 或 M40 基线，禁止静默替换")
    baseline_during_training=bool(v4_state['active'] and engine=='v4')
    auto_resume_control=None
    if baseline_during_training:
        operation=v4_state.get('progress',{}).get('operation')
        if operation not in ('transformer','transformer-both','transformer-upgrade'):
            raise RuntimeError('当前运行的不是 Transformer 训练，不能并发使用同一配置库')
        if v4_state.get('progress',{}).get('state')!='paused':
            auto_resume_control=Path(v4_state['job_folder'])/'control.json'
    output_base = Path(str(options.get("output", ""))).expanduser() if options.get("output") else \
        (ROOT/'output-mct-v4' if engine in ('v4','v4-transformer') else ROOT/'output-syntax-v3' if engine=='v3' else OUTPUT) / "generated"
    output_dir = output_base / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_file = output_dir / "maidata.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-X", "utf8", "-u",
               str(ROOT / "work" / ("generate_mct_v4.py" if engine in ('v4','v4-transformer') else "generate_syntax_v3.py" if engine=='v3' else "generate_transformer_v2.py")),
               "--checkpoint", str(planner_checkpoint if engine=='v4-transformer' else checkpoint), "--audio", str(audio),
               "--output", str(output_file), "--mode", mode,
               "--difficulty", str(difficulty), "--level", str(level)]
    # A paused trainer still owns its CUDA allocations. Keep the baseline on
    # CPU to avoid OOM on the 8 GB 5070 while preserving the training state.
    if baseline_during_training:command.extend(['--device','cpu'])
    if source:
        command.extend(["--source", str(source)])
    if bpm > 0:
        command.extend(["--bpm", str(bpm)])
    if offset is not None:
        command.extend(["--offset", str(offset)])
    if engine in ('v4','v4-transformer'):
        command.extend(['--planning-mode', planning_mode])
        command.extend(['--chart-type',chart_type])
        if game_version is not None:command.extend(['--game-version',str(game_version)])
        if str(options.get('sections','')).strip():
            sections=Path(str(options['sections'])).expanduser()
            if not sections.is_file() or sections.suffix.lower() not in ('.json','.csv','.lab'):
                raise ValueError('段落标注必须是存在的 JSON/CSV/LAB 文件')
            command.extend(['--sections',str(sections.resolve())])
    if engine=='v4-transformer':command.extend(['--transformer-checkpoint',str(checkpoint)])
    if is_v4 and seed is not None:
        command.extend(['--seed',str(seed)])
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    job_log=output_dir/'generation.log'
    if engine in ('v4','v4-transformer'):
        wrapper=[command[0],'-X','utf8','-u',str(ROOT/'work/generation_worker.py'),'--output',str(output_file)]
        if auto_resume_control:wrapper.extend(['--resume-control',str(auto_resume_control)])
        command=[*wrapper,'--',*command]
    if auto_resume_control:
        mct_v4_dashboard.action('pause',{})
        try:
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                current=mct_v4_dashboard.status()
                if not current['active']:
                    raise RuntimeError('Transformer 在等待暂停时已经退出，请检查训练日志')
                if current.get('progress',{}).get('state')=='paused':break
                time.sleep(.1)
            else:raise RuntimeError('Transformer 未在 30 秒内到达安全暂停边界，未启动基线生成')
        except Exception:
            if read_json(auto_resume_control,{}).get('action')=='pause':
                atomic_json(auto_resume_control,{'action':'run','reason':'baseline_generation_pause_failed','updated':time.time()})
            raise
    try:
        with job_log.open("w", encoding="utf-8", newline="\n") as log:
            log.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] 开始生成：{audio}\n")
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, creationflags=flags)
    except Exception:
        if auto_resume_control and read_json(auto_resume_control,{}).get('action')=='pause':
            atomic_json(auto_resume_control,{'action':'run','reason':'baseline_generation_launch_failed','updated':time.time()})
        raise
    try:
        created = psutil.Process(process.pid).create_time()
        atomic_json(GEN_PROCESS_PATH, {"pid": process.pid, "created": created,
                                       "output": str(output_file), "started": time.time(),"log":str(job_log),"engine":engine,
                                       "auto_paused_training":baseline_during_training,
                                       "resume_control":str(auto_resume_control) if auto_resume_control else None})
    except Exception:
        process.terminate()
        if auto_resume_control and read_json(auto_resume_control,{}).get('action')=='pause':
            atomic_json(auto_resume_control,{'action':'run','reason':'baseline_generation_registration_failed','updated':time.time()})
        raise
    return {"ok": True, "state": "running", "pid": process.pid, "output": str(output_file)}


def stop_generation() -> dict:
    process = generation_process()
    if process is None:
        raise RuntimeError("没有运行中的生成任务")
    family = process_family(process)
    record=read_json(GEN_PROCESS_PATH,{})
    record['cancel_requested']=time.time()
    atomic_json(GEN_PROCESS_PATH,record)
    for item in reversed(family):
        try:
            item.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(family, timeout=5)
    for item in alive:
        try:
            item.kill()
        except psutil.Error:
            pass
    control_path=record.get('resume_control')
    if control_path:
        control=read_json(Path(control_path),{})
        if control.get('action')=='pause':
            atomic_json(Path(control_path),{'action':'run','reason':'baseline_generation_stopped','updated':time.time()})
    return {"ok": True, "state": "stopped"}


def training_info() -> dict:
    progress_path = OUTPUT / "progress.json"
    progress = read_json(progress_path, {})
    settings = CONFIG.get("training", {})
    try:
        age = max(0.0, time.time() - progress_path.stat().st_mtime)
    except OSError:
        age = None
    batch = int(progress.get("batch", 0) or 0)
    batches = int(progress.get("batches", 0) or 0)
    elapsed = float(progress.get("elapsed_seconds", 0) or 0)
    batches_per_second = batch / elapsed if batch and elapsed else 0.0
    batch_size = int(settings.get("batch_size", 0) or 0)
    remaining = max(0, batches - batch)
    eta = remaining / batches_per_second if batches_per_second else None
    state, process = process_state()
    record = read_json(PROCESS_PATH, {})
    deadline = number(record.get("deadline"))
    return {
        "state": state,
        "fresh": state == "running" and age is not None and age < 20,
        "pid": process.pid if process else None,
        "can_start": state == "stopped",
        "can_pause": state == "running",
        "can_resume": state == "paused",
        "can_stop": state in ("running", "paused"),
        "deadline": datetime.fromtimestamp(deadline).isoformat(timespec="seconds") if deadline else None,
        "deadline_remaining_seconds": max(0, deadline - time.time()) if deadline else None,
        "age_seconds": age,
        "stage": progress.get("stage", "waiting"),
        "epoch": int(progress.get("epoch", 0) or 0) + 1 if progress else 0,
        "epochs": int(settings.get("epochs", 0) or 0),
        "batch": batch,
        "batches": batches,
        "progress_percent": batch / batches * 100 if batches else 0.0,
        "loss": progress.get("loss"),
        "lr": progress.get("lr"),
        "update": progress.get("update"),
        "gpu_memory_gb": progress.get("gpu_memory_gb"),
        "elapsed_seconds": elapsed,
        "batches_per_second": batches_per_second,
        "samples_per_second": batches_per_second * batch_size,
        "eta_seconds": eta,
    }


def system_info() -> dict:
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(str(ROOT.anchor))
    cpu_name = platform.processor() or "CPU"
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu_name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return {
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu_name": cpu_name,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": psutil.cpu_count(logical=True),
        "memory_used_gb": (memory.total - memory.available) / 2**30,
        "memory_total_gb": memory.total / 2**30,
        "memory_percent": memory.percent,
        "disk_used_gb": disk.used / 2**30,
        "disk_total_gb": disk.total / 2**30,
        "disk_percent": disk.percent,
        "dashboard_uptime": time.time() - STARTED_AT,
    }


def recent_history(limit: int = 120) -> list[dict]:
    path = OUTPUT / "training_history.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records = []
    for line in lines[-2000:]:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("type") == "train" and item.get("loss") is not None:
            records.append({"loss": item["loss"], "update": item.get("update"),
                            "batch": item.get("batch"), "time": item.get("time")})
    return records[-limit:]


def payload() -> dict:
    global CONFIG
    CONFIG = read_json(CONFIG_PATH)
    cache = read_json(ROOT / "cache" / "summary.json", {})
    model = CONFIG.get("model", {})
    hardware = CONFIG.get("hardware", {})
    checkpoints = [OUTPUT / "latest.pt", OUTPUT / "best.pt"]
    checkpoints.extend(sorted(OUTPUT.glob("epoch_*.pt"), reverse=True))
    checkpoints.append(ROOT / "checkpoint" / "m40_epoch3_latest.pt")
    from mct_game_versions import GAME_VERSIONS
    return {
        "release_root": str(ROOT),
        "game_versions": GAME_VERSIONS,
        "app_name": APP_NAME,
        "release_name": RELEASE_NAME,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "control_token": CONTROL_TOKEN,
        "training": training_info(),
        "gpu": gpu_info(),
        "system": system_info(),
        "model": {
            "name": CONFIG.get("name", "maimai transformer"),
            "parameters": PARAMETERS,
            "d_model": model.get("d_model"),
            "nhead": model.get("nhead"),
            "encoder_layers": model.get("encoder_layers"),
            "decoder_layers": model.get("decoder_layers"),
            "dim_ff": model.get("dim_ff"),
            "dropout": model.get("dropout"),
            "precision": hardware.get("precision"),
            "profile": hardware.get("profile"),
        },
        "data": cache,
        "history": recent_history(),
        "config": editable_config(),
        "log": recent_log(),
        "generation": generation_info(),
        "v3": v3_dashboard.status(),
        "v4": mct_v4_dashboard.status(),
        "checkpoints": [safe_stat(path) for path in checkpoints],
    }


PREVIEWS = PreviewRegistry()
MIACODE_CANDIDATES = ()


class Handler(BaseHTTPRequestHandler):
    server_version = f"MaiGo/{VERSION}"

    def serve_preview(self, path):
        route = path.split('/')
        if len(route) != 4:
            self.send_error(404)
            return
        job = PREVIEWS.get(route[2])
        if job is None:
            self.send_error(404)
            return
        document, track, background = job
        if route[3] == 'data':
            self.send_json(200, document)
        elif route[3] in ('audio', 'background'):
            media = track if route[3] == 'audio' else background
            if media is None or not media.is_file():
                self.send_error(404)
                return
            try:
                send_media(self, media)
            except OSError:
                # Seeking or closing the player can cancel an in-flight range.
                self.close_connection = True
        elif route[3] == '':
            body = Path(__file__).with_name('chart_preview.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith('/preview/'):
            self.serve_preview(path)
            return
        if path == "/api/status":
            body = json.dumps(payload(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
        elif path == "/api/system":
            body = json.dumps({"gpu": gpu_info(), "system": system_info(), "timestamp": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
        elif path in ("/", "/index.html"):
            try:
                body = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
            except OSError:
                body = b"Dashboard HTML missing"
                self.send_response(500)
                self.send_header("Content-Type", "text/plain")
        elif path == "/assets/mct-logo.svg":
            asset = ASSET_DIR / Path(path).name
            try:
                body = asset.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png" if asset.suffix == ".png" else "image/svg+xml; charset=utf-8")
                self.send_header("Cache-Control", "public, max-age=3600")
            except OSError:
                body = b"Asset missing"
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
        else:
            body = b"Not found"
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, value: dict):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        supplied = self.headers.get("X-Dashboard-Token", "")
        if not secrets.compare_digest(supplied, CONTROL_TOKEN):
            self.send_json(403, {"ok": False, "error": "控制令牌无效"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 65536:
                raise ValueError("请求过大")
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("请求内容必须是 JSON 对象")
            path = self.path.split("?", 1)[0]
            with CONTROL_LOCK:
                if path.startswith('/api/v4/'):
                    action = path.rsplit('/',1)[-1]
                    if action in ('build','train','both','transformer','transformer-both','transformer-upgrade','transformer-resume','transformer-finetune') and (training_process() or generation_process() or v3_dashboard.status()['active']):
                        raise RuntimeError('训练或生成任务仍存在，请先停止以释放资源')
                    result = mct_v4_dashboard.action(action,data)
                elif path.startswith('/api/v3/'):
                    action = path.rsplit('/',1)[-1]
                    if action in ('cache','train','both','benchmark','checkpoint_resume') and (training_process() or generation_process() or mct_v4_dashboard.status()['active']):
                        raise RuntimeError('旧训练或生成任务仍存在，请先停止以释放资源')
                    result = v3_dashboard.action(action,data)
                elif path == "/api/control/start":
                    result = start_training()
                elif path == "/api/control/pause":
                    result = pause_training()
                elif path == "/api/control/resume":
                    result = resume_training()
                elif path == "/api/control/stop":
                    result = stop_training()
                elif path == "/api/control/deadline":
                    result = set_training_deadline(float(data.get("hours", 0)))
                elif path == "/api/config":
                    result = update_config(data)
                elif path == "/api/pick":
                    result = {"ok": True, "path": pick_path(str(data.get("kind", "")))}
                elif path == "/api/generate/start":
                    result = start_generation(data)
                elif path == "/api/generate/stop":
                    result = stop_generation()
                elif path in ("/api/generate/preview", "/api/generate/miacode"):
                    if data:
                        raise ValueError('预览仅打开最近一次通过验收的导出')
                    generated = generation_info()
                    if not generated.get('output_ready') or generated.get('engine') not in ('v4','v4-transformer'):
                        raise ValueError('尚无可预览的已验收输出')
                    output = Path(generated['output'])
                    if path.endswith('/preview'):
                        result = {'ok': True, 'url': PREVIEWS.register(output)}
                    else:
                        open_miacode(output, ROOT, MIACODE_CANDIDATES)
                        result = {'ok': True, 'message': '已在 MiaCode 中打开谱面'}
                else:
                    self.send_json(404, {"ok": False, "error": "接口不存在"})
                    return
            self.send_json(200, result)
        except (RuntimeError, ValueError, TypeError, OverflowError, OSError, subprocess.SubprocessError, psutil.Error) as exc:
            self.send_json(400, {"ok": False, "error": str(exc)})

    def log_message(self, format, *args):
        return


def main():
    parser = argparse.ArgumentParser(description=RELEASE_NAME)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MCT_PORT","5070")))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Maimai 训练仪表盘：{url}")
    print("按 Ctrl+C 关闭仪表盘；关闭网页不会停止训练。")
    watchdog_tick()
    if args.open:
        Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
