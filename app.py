"""清流智检 | YOLO26s 水面漂浮物检测与治理决策辅助系统 v1.1

启动：D:\\yolo_env\\Scripts\\python.exe app.py
本机浏览器：http://127.0.0.1:5000

默认本地规则建议；可选 OpenAI-compatible /chat/completions API。
发送给大模型的只有检测统计和用户填写的现场情况，不包括图片。
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from threading import RLock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from flask import Flask, abort, render_template, request, send_file, send_from_directory, url_for
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / "models" / "best.pt"
UPLOADS = BASE / "runs" / "uploads"
RESULTS = BASE / "runs" / "results"
REPORTS = BASE / "runs" / "reports"
NAMES = {0: "塑料垃圾", 1: "自然漂浮物", 2: "其他杂物"}
COLORS = {0: "#277FA6", 1: "#399580", 2: "#C38C42"}
PATTERN = re.compile(r"^[0-9a-f]{16}$")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

_detector = None
_model_lock = RLock()


def get_detector():
    """延迟加载，首次检测时才导入 Ultralytics 与模型。"""
    global _detector
    with _model_lock:
        if _detector is None:
            if not WEIGHTS.is_file() or WEIGHTS.stat().st_size < 1_000_000:
                raise FileNotFoundError("未找到有效的 YOLO26s best.pt，请检查 models 文件夹。")
            from ultralytics import YOLO
            _detector = YOLO(str(WEIGHTS))
            names = _detector.names
            if len(names) != 3:
                _detector = None
                raise ValueError(f"模型包含 {len(names)} 个类别，与本项目的三个类别不一致。")
            app.logger.info("YOLO26s model loaded: %s; classes=%s", WEIGHTS, names)
        return _detector


def get_device_name():
    try:
        import torch
        return "CUDA GPU" if torch.cuda.is_available() else "CPU"
    except ImportError:
        return "待初始化"


def load_image(upload):
    data = upload.read()
    if not data:
        raise ValueError("请先选择一张图片。")
    if len(data) > 15 * 1024 * 1024:
        raise ValueError("图片不能超过 15 MB。")
    try:
        with Image.open(BytesIO(data)) as test:
            if test.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise ValueError("仅支持 JPG / PNG / WEBP / BMP。")
            w, h = test.size
            if w <= 0 or h <= 0 or w * h > 25_000_000:
                raise ValueError("图片分辨率过高（最多 2500 万像素）。")
            test.verify()
        with Image.open(BytesIO(data)) as src:
            return ImageOps.exif_transpose(src).convert("RGB").copy()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("无法读取图片，请换一张有效图片。").with_traceback(None) from exc


def font_for(size):
    for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
               "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                continue
    return ImageFont.load_default()


def mark_image(image, detections):
    img = image.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    font = font_for(max(15, min(30, int(min(w, h) * .028))))
    line = max(2, min(6, round(min(w, h) / 350)))
    for d in detections:
        x1, y1, x2, y2 = [round(v) for v in d["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = COLORS[d["class_id"]]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line)
        label = f"{d['class_name']} {d['confidence']:.0%}"
        bounds = draw.textbbox((0, 0), label, font=font)
        tw, th = bounds[2] - bounds[0], bounds[3] - bounds[1]
        margin = 6
        posy = y1 - th - 2 * margin if y1 > th + 2 * margin else y1 + 3
        posx = min(x1, max(0, w - tw - 2 * margin))
        draw.rounded_rectangle((posx, posy, posx + tw + 2 * margin, posy + th + 2 * margin),
                               radius=5, fill=color)
        draw.text((posx + margin, posy + margin - bounds[1]), label, fill="white", font=font)
    return img


def save_record(record):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{record['id']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def read_record(key):
    if not key or not PATTERN.fullmatch(key):
        return None
    fp = REPORTS / f"{key}.json"
    if not fp.is_file():
        return None
    try:
        return json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def rule_plan(record, scene, flow, access, remark):
    """保守的演示规则：结果是现场核查建议，不是行政决策。"""
    s = record["summary"]
    plastic, nature, other = (s[str(i)] for i in range(3))
    total = plastic + nature + other
    if total == 0:
        priority = "待人工复核"
        reason = "当前阈值下未检出目标，不等于水面一定无漂浮物。"
    elif flow == "湍急" or other >= 3 or plastic >= 6:
        priority = "优先现场核查"
        reason = "检测到较多待处理目标，或现场存在较高作业不确定性。"
    elif total >= 4:
        priority = "安排常规巡检"
        reason = "当前画面检出多个目标，建议现场确认规模与分布。"
    else:
        priority = "持续观察并核实"
        reason = "检出目标较少，可先实地确认再决定是否组织清理。"

    actions = ["先由工作人员复核识别框，确认类别、实际数量及水流、岸线情况。"]
    if plastic:
        actions.append(f"针对检出的 {plastic} 个塑料垃圾目标，优先考虑分类打捞、收集与回收，避免二次漂散。")
    if nature:
        actions.append(f"针对检出的 {nature} 个自然漂浮物目标，先判断是否影响通航、排水或水生态，不建议一律清除。")
    if other:
        actions.append(f"针对检出的 {other} 个其他杂物目标，先核实材质与潜在风险；不明物品交由专业人员处置。")
    if not total:
        actions.append("可换角度或调整置信度重新检测，必要时安排人员到场巡检。")
    if flow == "湍急":
        actions.append("水流较急时暂停近水高风险作业，先制定安全防护和岸上作业方案。")
    if access == "不易到达":
        actions.append("优先勘察可安全到达的作业点，评估是否需要专业打捞设备。")
    actions.append("清理后拍摄同角度照片进行复测，保留前后对比记录。")
    return {
        "priority": priority,
        "reason": reason,
        "actions": actions,
        "scene": scene,
        "flow": flow,
        "access": access,
        "remark": remark,
        "source": "本地规则建议（无需 API）",
        "llm_text": "",
        "llm_error": "",
        "notice": "仅根据单张图片的检测数量与用户输入给出初步建议；不能据此判定污染程度、清理成本或法定治理等级。须经现场人员审核。",
    }


def optional_llm_text(record, plan):
    """支持兼容 chat/completions 的大模型端点。图片和密钥不向前端传输。"""
    secret = os.environ.get("LLM_API_KEY", "").strip()
    if not secret:
        return "", "尚未配置 LLM_API_KEY，已保留本地规则建议。"
    base = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4.1-mini")
    if not base.startswith("https://"):
        return "", "大模型接口地址必须以 https:// 开头，已使用本地规则。"
    # 用户可配置的 URL 仅由服务器环境变量提供，前端不能提交任意地址。
    features = {
        "模型": "YOLO26s 三类水面漂浮物检测",
        "检测数量": {NAMES[i]: record["summary"][str(i)] for i in range(3)},
        "置信度阈值": record["confidence"],
        "水域类型": plan["scene"],
        "水流状况": plan["flow"],
        "岸边可达性": plan["access"],
        "现场补充说明": plan["remark"],
        "本地预案": plan["actions"],
    }
    payload = {
        "model": model,
        "temperature": 0.3,
        "max_tokens": 650,
        "messages": [
            {"role": "system", "content": "你是水域环境巡检辅助分析员。仅依据给定检测统计与现场信息生成简短中文建议，依次包括：核查重点、清理顺序、安全注意事项、复测方式。不能编造面积、重量、水质、污染等级、法规依据、地理信息或精度保证。不能把图像单次检测当成政策决定。强调现场人工审核；未知材质不要求人员直接触碰。不要执行任何动作。"},
            {"role": "user", "content": json.dumps(features, ensure_ascii=False)},
        ],
    }
    try:
        req = Request(base + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                      headers={"Authorization": f"Bearer {secret}", "Content-Type": "application/json"},
                      method="POST")
        with urlopen(req, timeout=20) as response:
            result = json.loads(response.read(256_000).decode("utf-8"))
        msg = result["choices"][0]["message"]["content"]
        if not isinstance(msg, str) or not msg.strip():
            raise ValueError("接口没有返回有效文本")
        return msg.strip()[:4000], ""
    except (HTTPError, URLError, ValueError, KeyError, IndexError, OSError) as exc:
        app.logger.warning("LLM call unavailable: %s", type(exc).__name__)
        return "", f"大模型暂时不可用（{type(exc).__name__}），已保留本地规则建议。"


def page_context(record=None, plan=None, error=None, confidence=.25):
    counts = record["summary"] if record else {str(i): 0 for i in NAMES}
    return {
        "result": record,
        "plan": plan,
        "error": error,
        "counts": counts,
        "names": NAMES,
        "colors": COLORS,
        "confidence": confidence,
        "device": get_device_name(),
        "online_ready": bool(os.environ.get("LLM_API_KEY", "").strip()),
    }


@app.get("/")
def index():
    record = read_record(request.args.get("id", ""))
    return render_template("index.html", **page_context(record, record.get("plan") if record else None))


@app.post("/detect")
def detect():
    try:
        upload = request.files.get("image")
        if not upload or not upload.filename:
            raise ValueError("请先选择一张水面图片。")
        try:
            conf = float(request.form.get("confidence", "0.25"))
        except ValueError as exc:
            raise ValueError("置信度格式不正确。") from exc
        if not 0.05 <= conf <= 0.90:
            raise ValueError("置信度必须介于 0.05～0.90。")
        image = load_image(upload)
        key = uuid4().hex[:16]
        UPLOADS.mkdir(parents=True, exist_ok=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        image.save(UPLOADS / f"{key}.jpg", quality=93)
        with _model_lock:
            predictor = get_detector()
            # 让 Ultralytics 自己选择 GPU/CPU，不从网络加载权重。
            prediction = predictor.predict(source=str(UPLOADS / f"{key}.jpg"),
                                           imgsz=640, conf=conf, verbose=False)[0]
        detections = []
        if prediction.boxes is not None:
            for box in prediction.boxes:
                cid = int(box.cls.item())
                if cid not in NAMES:
                    continue
                detections.append({
                    "class_id": cid,
                    "class_name": NAMES[cid],
                    "confidence": round(float(box.conf.item()), 5),
                    "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()],
                })
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        summary = Counter(d["class_id"] for d in detections)
        mark_image(image, detections).save(RESULTS / f"{key}_result.jpg", quality=94)
        record = {
            "id": key,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "name": Path(upload.filename).name[:100],
            "confidence": conf,
            "dimensions": list(image.size),
            "summary": {str(i): summary.get(i, 0) for i in NAMES},
            "total": len(detections),
            "detections": detections,
        }
        save_record(record)
        return render_template("index.html", **page_context(record, confidence=conf))
    except (ValueError, FileNotFoundError) as exc:
        return render_template("index.html", **page_context(error=str(exc))), 400
    except Exception as exc:
        app.logger.exception("检测失败")
        return render_template("index.html", **page_context(error=f"检测未完成：{type(exc).__name__}。请查看终端报错。")), 500


@app.post("/plan")
def make_plan():
    record = read_record(request.form.get("id", ""))
    if not record:
        return render_template("index.html", **page_context(error="没有找到检测记录，请重新上传图片。")), 404
    scene = request.form.get("scene", "河道")
    flow = request.form.get("flow", "未知")
    access = request.form.get("access", "未知")
    if scene not in {"河道", "湖泊", "城市景观水体", "其他水域"}:
        scene = "其他水域"
    if flow not in {"平缓", "湍急", "未知"}:
        flow = "未知"
    if access not in {"容易到达", "不易到达", "未知"}:
        access = "未知"
    remark = request.form.get("remark", "")[:180].strip()
    plan = rule_plan(record, scene, flow, access, remark)
    if request.form.get("use_llm") == "yes":
        plan["llm_text"], plan["llm_error"] = optional_llm_text(record, plan)
        if plan["llm_text"]:
            plan["source"] = "本地规则 + 联网大模型辅助建议"
    record["plan"] = plan
    save_record(record)
    return render_template("index.html", **page_context(record, plan))


@app.get("/files/<kind>/<filename>")
def files(kind, filename):
    if kind not in ("uploads", "results"):
        abort(404)
    if not re.fullmatch(r"[0-9a-f]{16}(?:_result)?\.jpg", filename):
        abort(404)
    return send_from_directory(UPLOADS if kind == "uploads" else RESULTS, filename)


@app.get("/report/<key>.txt")
def report(key):
    record = read_record(key)
    if not record:
        abort(404)
    plan = record.get("plan")
    lines = ["清流智检 · 水面漂浮物检测及清理建议报告", "=" * 38,
             f"检测时间：{record['created_at']}", f"图片：{record['name']}",
             f"模型：YOLO26s；置信度阈值：{record['confidence']:.0%}",
             f"检测目标：{record['total']} 个", ""]
    for i in NAMES:
        lines.append(f"{NAMES[i]}：{record['summary'][str(i)]} 个")
    lines.append("")
    if plan:
        lines.extend(["清理方案（辅助建议，需人工审核）", f"现场核查优先级：{plan['priority']}",
                      f"依据：{plan['reason']}", "操作建议："])
        lines.extend(f"  {j}. {s}" for j, s in enumerate(plan["actions"], 1))
        if plan.get("llm_text"):
            lines.extend(["", "大模型补充建议：", plan["llm_text"]])
        lines.extend(["", plan["notice"]])
    else:
        lines.append("尚未生成清理建议。")
    txt = "\n".join(lines) + "\n"
    data = BytesIO(txt.encode("utf-8-sig"))
    return send_file(data, as_attachment=True, download_name="water_debris_report.txt", mimetype="text/plain; charset=utf-8")


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", **page_context(error="文件太大，请上传 15 MB 以内的图片。")), 413


if __name__ == "__main__":
    print("=" * 56)
    print("清流智检 | YOLO26s 水面漂浮物智能检测与清理辅助系统")
    print("模型：", WEIGHTS)
    print("网页：http://127.0.0.1:5000")
    print("清理建议：本地规则；配置 LLM_API_KEY 后可选择联网大模型")
    print("=" * 56)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)
