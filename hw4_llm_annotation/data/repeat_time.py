import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from kaggle_secrets import UserSecretsClient

english = (
    "Label the main explicit complaint in each Russian review. "
    "0 none (including neutral advice or a withdrawn complaint), "
    "1 size or fit, 2 quality, material or defect, "
    "3 mismatch with listing, photo or color, "
    "4 shipping, packaging, missing or wrong item sent, "
    "5 other, service, price or unspecified dissatisfaction. "
    "A refund does not erase a defect or non-delivery. "
    "For equally important complaints pick the first."
)
russian = (
    "Определи главную явную претензию в каждом русском отзыве. "
    "0 нет (включая нейтральный совет или снятую жалобу), "
    "1 размер или посадка, 2 качество, материал или дефект, "
    "3 расхождение с описанием, фото или цветом, "
    "4 доставка, упаковка, недостача или прислали другой товар, "
    "5 прочее, сервис, цена или недовольство без причины. "
    "Возврат денег не отменяет дефект или недоставку. "
    "При равной важности выбери первую претензию."
)
models = {
    "Qwen": "qwen/qwen4-35b-a3b",
    "Solar": "upstage/solar-mini-4-5",
    "DeepSeek": "deepseek/deepseek-v4.1-flash-1017",
    "Inkling": "thinkingmachines/inkling-2-mini",
    "Luna": "openai/gpt-6-luna",
    "Haiku": "anthropic/claude-haiku-5.5",
}
api = "https://openrouter.ai/api/v1"
journal = Path("/kaggle/working/repeat_time.jsonl")
budget = 0.25
settings = {}
prices = {}
max_price = {"prompt": 0.25, "completion": 1.0, "request": 0}

format_en = (
    "Return exactly one line for each numbered review. Copy its numeric "
    "review number, then an equals sign, then one class digit (0 to 5). "
    "Example for review number 7 assigned class 2: 7=2. "
    "No header, blank lines, words or extra symbols."
)
format_ru = (
    "Верни ровно одну строку для каждого отзыва. Скопируй его числовой "
    "номер, затем знак равенства и одну цифру класса (от 0 до 5). "
    "Пример для отзыва номер 7 с классом 2: 7=2. "
    "Без заголовка, пустых строк, слов и лишних символов."
)


folder = next(Path("/kaggle/input").rglob("terra.json")).parent
dev = json.loads((folder / "dev.json").read_text())
test = json.loads((folder / "test.json").read_text())


def read_calls() -> list[dict]:
    if not journal.exists():
        return []
    return [json.loads(line) for line in journal.read_text().splitlines()]


def get_token() -> str:
    value = UserSecretsClient().get_secret("OPENROUTER_API_KEY").strip()
    matches = re.findall(r"sk-or-v1-[a-zA-Z0-9_-]{40,}", value)
    if len(matches) != 1:
        raise RuntimeError("Expected one OpenRouter API key in Kaggle Secrets")
    return matches[0]


def prepare() -> None:
    catalog = requests.get(api + "/models", timeout=30).json()["data"]
    for item in catalog:
        if item["id"] in models.values():
            prices[item["id"]] = item["pricing"]
    Path("repeat_time_prices.json").write_text(json.dumps(prices))
    key = get_token()
    status = requests.get(
        api + "/key",
        headers={"Authorization": "Bearer " + key},
        timeout=20,
        allow_redirects=False,
    )
    if status.status_code != 200:
        raise RuntimeError("OpenRouter authentication failed")
    print("Доступ подтверждён", len(prices), flush=True)


def generate(
    tag: str,
    model: str,
    prompt: str,
    limit: int = 2400,
    effort: str | None = None,
) -> dict:
    calls = read_calls()
    for row in calls:
        if row["tag"] == tag:
            assert row["prompt"] == prompt and row["model"] == model
            return row
    if model not in models.values() or model not in prices:
        raise ValueError(model)
    if len(prompt.encode()) > 32000 or limit > 4800:
        raise ValueError("Request too large")
    reserve = ((len(prompt.encode()) + 4096) * 0.25 + limit) / 1e6 + 0.0005
    if sum(r["reserve"] for r in calls) + reserve > budget:
        raise RuntimeError("Run budget reached")
    mode = effort if effort is not None else settings.get(model, "none")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit,
        "provider": {"max_price": max_price, "allow_fallbacks": False},
    }
    if model not in (models["Haiku"], models["Luna"]):
        body["temperature"] = 0
    if mode != "default":
        body["reasoning"] = {"effort": mode, "exclude": True}
    token = get_token()
    row = dict(
        tag=tag,
        model=model,
        prompt=prompt,
        limit=limit,
        mode=mode,
        reserve=reserve,
        utc=datetime.now(timezone.utc).isoformat(),
        status=0,
        usage={},
        answer="",
        error="",
        provider=None,
        finish=None,
    )
    with journal.open("a") as file:
        print(json.dumps(row, ensure_ascii=False), file=file)
    start = time.perf_counter()
    try:
        res = requests.post(
            api + "/chat/completions",
            json=body,
            timeout=150,
            headers={"Authorization": "Bearer " + token},
            allow_redirects=False,
        )
        row.update(seconds=time.perf_counter() - start, status=res.status_code)
        data = res.json()
        choice = (data.get("choices") or [{}])[0]
        row.update(
            provider=data.get("provider"),
            actual=data.get("model"),
            usage=data.get("usage") or {},
            finish=choice.get("finish_reason"),
            answer=choice.get("message", {}).get("content") or "",
            error=str((data.get("error") or {}).get("message", ""))[:180],
        )
    except (requests.RequestException, ValueError) as exc:
        row.update(
            seconds=time.perf_counter() - start,
            status=0,
            error=type(exc).__name__,
        )
    calls.append(row)
    temp = journal.with_suffix(".tmp")
    temp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in calls)
    )
    temp.replace(journal)
    cost = row["usage"].get("cost")
    print(
        tag,
        row["status"],
        row["provider"],
        round(row["seconds"], 2),
        row["usage"].get("total_tokens"),
        cost,
        row["finish"],
        row["error"],
        flush=True,
    )
    if row["status"] == 200 and (cost is None or cost > reserve):
        raise RuntimeError("Check reported cost")
    return row


def annotate(
    tag: str,
    model: str,
    rule: str,
    rows: list[dict],
    style: str = format_en,
    effort: str | None = None,
) -> dict:
    texts = "\n".join(f"{i} {r['text']}" for i, r in enumerate(rows, 1))
    return generate(tag, model, f"{rule}\n{style}\n\n{texts}", effort=effort)


try:
    connected = bool(UserSecretsClient().get_secret("OPENROUTER_API_KEY"))
except Exception as exc:
    raise RuntimeError("Attach OPENROUTER_API_KEY") from exc
print("Доступ к OpenRouter через Kaggle Secrets", connected)


if connected:
    prepare()
    for i in range(5):
        annotate(f"clock-late-{i}", models["Qwen"], english, dev[:10])


pilot_rule = (
    "Label the single main explicit complaint in each Russian"
    " product review. Output the class ID only.\n\n0 none: "
    "praise, neutral advice, or a complaint the reviewer "
    'withdrew or dropped (e.g., "already found a cheaper one,'
    ' can I get a refund?" is 0).\n1 size or fit: length, '
    "width, sleeve or sizing problems, including fit issues "
    "caused by cut or shape.\n2 quality, material or defect: "
    "poor fabric, seams, tearing, odor, broken parts, flimsy "
    "build, cut or shape flaws that are not about size.\n3 "
    "mismatch with listing, photo or color: different from "
    "photos or description, wrong color, texture, thickness, "
    "or missing features shown in the listing.\n4 shipping, "
    "packaging, missing or wrong item: non-delivery, delay, "
    "wrong item, damage in transit, seller not responding "
    "about a missing order.\n5 other: service, price, or "
    "unspecified dissatisfaction without a concrete product "
    "issue.\n\nA refund or resolution does not erase the "
    "original complaint. If a defect or non-delivery is "
    "mentioned, label it. If several complaints are equally "
    "important, choose the first mentioned. Dissatisfaction "
    'that is stated only as "didn\'t like it" with no reason, '
    "or a value-for-money comparison, is 5, not 0."
)

if connected:
    for i in range(0, 100, 25):
        annotate(
            f"control-{i}", models["Qwen"], pilot_rule, test[slice(i, i + 25)]
        )
    print("USD", sum(r["usage"].get("cost", 0) for r in read_calls()))


def parse(answer: str, size: int) -> list[int]:
    found = {}
    for line in answer.strip().splitlines():
        match = re.fullmatch(r"\s*(\d+)\s*=\s*([0-5])(?:\s+.*)?", line)
        if match:
            i, value = map(int, match.groups())
            found[i] = value if i not in found else -1
    return [found.get(i, -1) for i in range(1, size + 1)]


def classify(
    tag: str, model: str, rule: str, style: str, items: list[dict]
) -> list[int]:
    result = []
    for i in range(0, len(items), 25):
        batch = items[slice(i, i + 25)]
        row = annotate(f"{tag}-{i}", model, rule, batch, style)
        result.extend(parse(row["answer"], len(batch)))
    return result


if connected:
    en = classify("vote-en", models["Solar"], english, format_en, test)
    ru = classify("vote-ru", models["Solar"], russian, format_ru, test)
    disputed = [
        row for row, a, b in zip(test, en, ru, strict=True) if a != b or a < 0
    ]
    print("Повторная проверка", len(disputed))
    classify("judge", models["Luna"], english, format_en, disputed)
    classify("all-luna", models["Luna"], english, format_en, test)
    print("USD", sum(r["usage"].get("cost", 0) for r in read_calls()))


grouped = (
    "Return five lines. Each line starts with the first review number "
    "of that group followed by = and five single class digits separated "
    "by spaces, in review order. Use starting numbers 1, 6, 11, 16, 21. "
    "Example of the first line: 1=2 0 4 3 1. No other text."
)
if connected:
    for i in range(0, 100, 25):
        annotate(
            f"grouped-{i}",
            models["Qwen"],
            english,
            test[slice(i, i + 25)],
            grouped,
        )
    print("USD", sum(r["usage"].get("cost", 0) for r in read_calls()))
