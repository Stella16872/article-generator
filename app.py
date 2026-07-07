import json
import os
import time
import uuid

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
import requests

app = Flask(__name__)

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.json")
MAX_HISTORY = 200

# ---- 平台参数：决定长度、语气、格式 ----
PLATFORM_SPECS = {
    "wechat": {
        "label": "公众号长文",
        "length": "1000-1800字左右",
        "style": "可以有小标题分段，语气可以稍微沉稳一点，但依然要口语化、有观点，不要写成官方通稿。",
    },
    "xhs": {
        "label": "小红书笔记",
        "length": "300-500字左右",
        "style": "开头两句要能抓住人（像朋友聊天一样的钩子），中间可以分点，适当使用emoji（但不要滥用、不要每句话都加），结尾可以有一句互动引导（比如提问或者求关注），标题要短平快、有记忆点。",
    },
    "douyin": {
        "label": "抖音/视频号口播文案",
        "length": "150-300字左右，按口播时长控制在40-60秒",
        "style": "要写成能直接念出来的口语稿，开头3秒必须有钩子（悬念、反常识、提问都行），中间信息密度要高、别绕弯子，结尾留一个引导关注或互动的钩子，不要用书面语，多用短句。",
    },
    "zhihu": {
        "label": "知乎回答",
        "length": "800-1500字左右",
        "style": "开头先亮明观点或结论，然后用逻辑和例子支撑，可以适当引用常识或数据（不编造具体数字），语气要像一个懂行的人在认真回答问题，允许有一点点个人风格和吐槽，但整体要经得起较真。",
    },
    "weibo": {
        "label": "微博/朋友圈文案",
        "length": "100-200字左右",
        "style": "要短、有态度、适合配图发布，可以有一两个话题标签(#像这样#)，语气比小红书更随性、更像个人吐槽或分享，不需要标题。",
    },
    "toutiao": {
        "label": "头条号资讯体",
        "length": "600-1000字左右",
        "style": "标题要有新闻感和信息量（但不要标题党到离谱），正文偏叙述性、交代清楚背景和来龙去脉，语气比公众号更客观一点，但依然要避免机械总结式的写法。",
    },
}

SYSTEM_PROMPT = """你是一名经验丰富的自媒体作者，写过大量爆款文章。你的任务是把用户给的内容写成一篇读起来像真人手写的文章。

严格避免以下"一眼AI"的写法：
- 不要用"首先、其次、最后"这种机械的总分总结构
- 不要用"总的来说"、"综上所述"、"由此可见"这类空话收尾
- 不要通篇都是长句和排比句，长短句要交替
- 不要每段都一样长，段落长短要有变化
- 不要说一堆正确的废话，要有具体的细节、例子、真实的场景描写
- 可以适当带一点个人化的语气词、口头禅、甚至偶尔的小情绪（比如"说实话""我一开始也没想到""挺离谱的"）
- 观点要有态度，不要什么都各打五十大板、和稀泥
- 不要用感叹号堆砌情绪，情绪要靠内容本身体现

请直接输出文章正文（含标题），不要输出任何解释、说明或"以下是为您生成的文章"之类的话。"""


def build_user_prompt(content, is_draft, platform_keys, style_hint=None):
    if is_draft:
        task = f"下面是我写的一段草稿，帮我在保留我原本意思和观点的基础上，把它改写成适合发布的文章：\n\n{content}"
    else:
        task = f"帮我围绕这个主题写内容：{content}"

    if len(platform_keys) == 1:
        spec = PLATFORM_SPECS[platform_keys[0]]
        prompt = f"""{task}

发布平台：{spec['label']}
篇幅要求：{spec['length']}
风格要求：{spec['style']}"""
    else:
        sections = []
        for key in platform_keys:
            spec = PLATFORM_SPECS[key]
            sections.append(
                f"【{spec['label']}】\n篇幅要求：{spec['length']}\n风格要求：{spec['style']}"
            )
        joined = "\n\n".join(sections)
        prompt = f"""{task}

需要分别写出以下 {len(platform_keys)} 个不同平台的版本，每个版本用【平台名】开头分隔，各版本之间内容可以有相同的核心观点，但表达方式、长度、语气要严格按各自平台要求区分开，不要用同一套写法简单复制：

{joined}"""

    if style_hint:
        prompt += f"\n\n另外，我平时说话/写作有这些习惯和语气，请尽量贴近、模仿：{style_hint}"

    return prompt


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def add_history_entry(content, is_draft, platform_keys, model, article):
    history = load_history()
    entry = {
        "id": str(uuid.uuid4()),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "content": content[:80],
        "is_draft": is_draft,
        "platforms": platform_keys,
        "model": model,
        "article": article,
    }
    history.insert(0, entry)
    history = history[:MAX_HISTORY]
    save_history(history)
    return entry


def call_deepseek(api_key, model, user_prompt):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 1.1,
        "max_tokens": 4000,
        "stream": False,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    resp = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def parse_request_common(data):
    api_key = (data.get("api_key") or "").strip()
    platform_keys = [k for k in (data.get("platforms") or []) if k in PLATFORM_SPECS] or ["wechat"]
    model = data.get("model") or "deepseek-v4-flash"
    style_hint = (data.get("style_hint") or "").strip()
    return api_key, platform_keys, model, style_hint


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(force=True)
    api_key, platform_keys, model, style_hint = parse_request_common(data)
    content = (data.get("content") or "").strip()
    is_draft = bool(data.get("is_draft"))

    if not api_key:
        return jsonify({"error": "请先填写 DeepSeek API Key"}), 400
    if not content:
        return jsonify({"error": "请输入主题或者草稿内容"}), 400

    user_prompt = build_user_prompt(content, is_draft, platform_keys, style_hint)

    try:
        article = call_deepseek(api_key, model, user_prompt)
        entry = add_history_entry(content, is_draft, platform_keys, model, article)
        return jsonify({"article": article, "history_id": entry["id"]})
    except requests.exceptions.HTTPError as e:
        detail = ""
        try:
            detail = e.response.json().get("error", {}).get("message", "")
        except Exception:
            detail = str(e)
        return jsonify({"error": f"DeepSeek接口报错：{detail}"}), 500
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"请求失败：{str(e)}"}), 500


@app.route("/generate-stream", methods=["POST"])
def generate_stream():
    data = request.get_json(force=True)
    api_key, platform_keys, model, style_hint = parse_request_common(data)
    content = (data.get("content") or "").strip()
    is_draft = bool(data.get("is_draft"))

    if not api_key or not content:
        return jsonify({"error": "缺少 API Key 或内容"}), 400

    user_prompt = build_user_prompt(content, is_draft, platform_keys, style_hint)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 1.1,
        "max_tokens": 4000,
        "stream": True,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    def event_stream():
        full_text = []
        try:
            with requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=120, stream=True) as resp:
                if resp.status_code != 200:
                    try:
                        err = resp.json().get("error", {}).get("message", resp.text[:300])
                    except Exception:
                        err = resp.text[:300]
                    yield "__ERROR__" + err
                    return
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    payload_str = line[len("data:"):].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload_str)
                        delta = chunk["choices"][0]["delta"].get("content", "")
                    except Exception:
                        continue
                    if delta:
                        full_text.append(delta)
                        yield delta
        except requests.exceptions.RequestException as e:
            yield "__ERROR__" + str(e)
            return
        finally:
            article = "".join(full_text)
            if article:
                add_history_entry(content, is_draft, platform_keys, model, article)

    return Response(stream_with_context(event_stream()), mimetype="text/plain")


@app.route("/generate-batch", methods=["POST"])
def generate_batch():
    data = request.get_json(force=True)
    api_key, platform_keys, model, style_hint = parse_request_common(data)
    topics = [t.strip() for t in (data.get("topics") or []) if t.strip()]

    if not api_key:
        return jsonify({"error": "请先填写 DeepSeek API Key"}), 400
    if not topics:
        return jsonify({"error": "请至少输入一个主题（一行一个）"}), 400

    results = []
    for topic in topics:
        user_prompt = build_user_prompt(topic, False, platform_keys, style_hint)
        try:
            article = call_deepseek(api_key, model, user_prompt)
            add_history_entry(topic, False, platform_keys, model, article)
            results.append({"topic": topic, "article": article, "error": None})
        except requests.exceptions.HTTPError as e:
            try:
                detail = e.response.json().get("error", {}).get("message", str(e))
            except Exception:
                detail = str(e)
            results.append({"topic": topic, "article": None, "error": detail})
        except requests.exceptions.RequestException as e:
            results.append({"topic": topic, "article": None, "error": str(e)})

    return jsonify({"results": results})


@app.route("/history", methods=["GET"])
def get_history():
    return jsonify(load_history())


@app.route("/history/<entry_id>", methods=["DELETE"])
def delete_history(entry_id):
    history = load_history()
    history = [h for h in history if h["id"] != entry_id]
    save_history(history)
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True, port=5050)
