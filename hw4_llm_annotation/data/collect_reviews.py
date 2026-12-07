import contextlib
import hashlib
import io
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import gepa
import numpy as np
import pandas as pd
import requests
from gepa.core.adapter import EvaluationBatch
from IPython.display import display
from kaggle_secrets import UserSecretsClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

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
journal = Path("/kaggle/working/collect_reviews.jsonl")
budget = 1.30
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


def load(name: str) -> dict | list:
    return json.loads((folder / f"{name}.json").read_text())


train, dev, test = (load(name) for name in ("train", "dev", "test"))
labels = load("terra")
parts = {"Обучение": train, "Подбор": dev, "Тест": test}
assert len({r["text"] for rows in parts.values() for r in rows}) == 200
assert set(labels) == {r["id"] for rows in parts.values() for r in rows}
names = ["Нет жалобы", "Размер", "Качество", "Описание", "Доставка", "Другое"]
counts = pd.DataFrame(
    {
        name: [sum(labels[r["id"]] == k for r in rows) for k in range(6)]
        for name, rows in parts.items()
    },
    index=names,
)
display(counts)


vectorizer = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
)
features = vectorizer.fit_transform([r["text"] for r in train])
target = [labels[r["id"]] for r in train]
model_local = LogisticRegression(C=5, max_iter=500, random_state=404)
model_local.fit(features, target)
truth = np.array([labels[r["id"]] for r in test])
start_local = time.perf_counter()
local_pred = model_local.predict(
    vectorizer.transform([r["text"] for r in test])
)
local_time = time.perf_counter() - start_local


def quality(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "Accuracy": accuracy_score(y, pred),
        "Macro-F1": f1_score(
            y, pred, labels=list(range(6)), average="macro", zero_division=0
        ),
    }


display(
    pd.DataFrame(
        {
            "Частый класс": quality(
                truth, np.full(len(test), np.bincount(target).argmax())
            ),
            "TF-IDF": quality(truth, local_pred),
        }
    ).T.round(3)
)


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
    Path("collect_reviews_prices.json").write_text(json.dumps(prices))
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


def parse(answer: str, size: int) -> list[int]:
    found = {}
    for line in answer.strip().splitlines():
        match = re.fullmatch(r"\s*(\d+)\s*=\s*([0-5])(?:\s+.*)?", line)
        if match:
            i, value = map(int, match.groups())
            found[i] = value if i not in found else -1
    return [found.get(i, -1) for i in range(1, size + 1)]


def checked(row: dict, size: int) -> list[int]:
    if row["status"] != 200 or not row["answer"]:
        raise RuntimeError(f"Request failed: {row['tag']}")
    return parse(row["answer"], size)


def examples(rows: list[dict], targets: dict) -> str:
    chosen = [
        next(r["text"] for r in rows if targets[r["id"]] == k)
        for k in range(6)
    ]
    return "\n".join(f"{text} -> {k}" for k, text in enumerate(chosen))


pony = (
    "Take the simplest sufficient approach. Reuse the given classes. "
    "Skip speculative problems and unnecessary detail. Stop as soon as "
    "the explicit complaint is identified. "
)
cave = (
    "Caveman mode. Few words. Drop articles and filler. "
    "Keep exact meaning, negation and required format. "
)
brief = (
    "Russian reviews. Main explicit complaint (first if tied). "
    "0 none/advice, 1 fit, 2 quality, 3 unlike listing, "
    "4 delivery/wrong item, 5 other. Refund doesn't erase issue."
)

reason = (
    "Return exactly one line per review. Copy its numeric review number, "
    "then an equals sign, then one class digit (0 to 5), a space and a "
    "short explanation in English. Example for review number 7 assigned "
    "class 2: 7=2 Torn seam. No header."
)


class ReviewAdapter:
    propose_new_texts = None

    def evaluate(
        self, batch: list[dict], candidate: dict, capture_traces: bool = False
    ) -> EvaluationBatch:
        rule = candidate["rule"]
        key = digest(rule + str([r["id"] for r in batch]))
        row = annotate("fit-" + key, base, rule, batch)
        pred = checked(row, len(batch))
        truth = [labels[r["id"]] for r in batch]
        scores = [float(a == b) for a, b in zip(pred, truth)]
        traces = [
            {"Review": r["text"], "Prediction": a, "Target": b}
            for r, a, b in zip(batch, pred, truth)
        ]
        return EvaluationBatch(
            outputs=pred,
            scores=scores,
            trajectories=traces if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict,
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> dict:
        return {"rule": eval_batch.trajectories}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def reflect(prompt: str) -> str:
    row = generate("reflect-" + digest(prompt), teacher, prompt, 2400)
    if not row["answer"]:
        raise RuntimeError("Empty reflection")
    return row["answer"]


def optimize_rule() -> dict:
    template = (
        "Improve this classification instruction using the labeled examples. "
        "Keep the exact class IDs and meanings. Resolve recurring mistakes. "
        "Use at most 140 English words. Write only classification criteria. "
        "Never describe the output format. "
        "The caller supplies it separately. "
        "Return only the new rule inside triple backticks.\n"
        "Current rule: <curr_param>\nExamples: <side_info>"
    )
    result = gepa.optimize(
        seed_candidate={"rule": english},
        trainset=train,
        valset=dev,
        adapter=ReviewAdapter(),
        reflection_lm=reflect,
        reflection_prompt_template=template,
        reflection_minibatch_size=20,
        max_metric_calls=360,
        skip_perfect_score=False,
        acceptance_criterion="improvement_or_equal",
        seed=404,
    )
    return dict(
        rules=[c["rule"] for c in result.candidates],
        scores=list(result.val_aggregate_scores),
        best=int(result.best_idx),
        calls=int(result.total_metric_calls),
    )


dev_x = vectorizer.transform([r["text"] for r in dev])
dev_y = np.array([labels[r["id"]] for r in dev])
dev_prob = model_local.predict_proba(dev_x)
dev_class = model_local.classes_[dev_prob.argmax(axis=1)]
confidence = dev_prob.max(axis=1)
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
gate_rows = []
for threshold in thresholds:
    keep = confidence >= threshold
    correct = int((dev_class[keep] == dev_y[keep]).sum())
    gate_rows.append(
        {
            "Порог": threshold,
            "Принято": int(keep.sum()),
            "Верно": correct,
            "Доля верных": correct / max(1, keep.sum()),
        }
    )
gate_table = pd.DataFrame(gate_rows)
display(gate_table.round(3))


eligible = gate_table.query("Принято >= 10 and `Доля верных` >= 0.85")
cutoff = float(eligible["Порог"].min()) if len(eligible) else 1.01
route_start = time.perf_counter()
test_prob = model_local.predict_proba(
    vectorizer.transform([r["text"] for r in test])
)
accept = test_prob.max(axis=1) >= cutoff
pending = [r for r, keep in zip(test, accept) if not keep]
route_time = time.perf_counter() - route_start
print("Порог", cutoff)
print("Оставил у классификатора", int(accept.sum()))
print("Совпали с разметкой", int((local_pred[accept] == truth[accept]).sum()))
print("Передаю языковой модели", len(pending))


try:
    connected = bool(UserSecretsClient().get_secret("OPENROUTER_API_KEY"))
except Exception as exc:
    raise RuntimeError("Attach OPENROUTER_API_KEY") from exc
print("Доступ к OpenRouter через Kaggle Secrets", connected)


def measure_time(window: str) -> None:
    for i in range(5):
        annotate(f"clock-{window}-{i}", base, english, dev[:10])


def tune() -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        result = optimize_rule()
    Path("collect_reviews_tuning.json").write_text(json.dumps(result))
    print("GEPA", result["scores"], flush=True)
    return result


def variants(available: list[str], result: dict) -> dict:
    runs = {
        "RU": (base, russian, format_ru),
        "EN": (base, english, format_en),
        "Explain": (base, english, reason),
        "Ponytail": (base, english, pony + reason),
        "Caveman": (base, english, cave + reason),
        "Short": (base, brief, format_en),
        "Few-shot": (
            base,
            english + "\nExamples:\n" + examples(train, labels),
            format_en,
        ),
    }
    if result:
        chosen = result["best"]
        if chosen:
            runs["GEPA"] = (base, result["rules"][chosen], format_en)
        elif len(result["rules"]) > 1:
            alt = max(
                range(1, len(result["rules"])),
                key=lambda i: result["scores"][i],
            )
            runs["Candidate"] = (base, result["rules"][alt], format_en)
    for name in available:
        if models[name] != base:
            runs[name] = (models[name], english, format_en)
    return runs


def run_test(runs: dict) -> None:
    rng = random.Random(404)
    for start in range(0, 100, 25):
        order = list(runs)
        rng.shuffle(order)
        for name in order:
            model, rule, style = runs[name]
            annotate(
                f"test-{name}-{start}",
                model,
                rule,
                test[slice(start, start + 25)],
                style,
            )


def extras() -> None:
    for i in range(0, len(pending), 25):
        annotate(f"route-{i}", base, english, pending[slice(i, i + 25)])
    for size in (1, 5, 10, 20):
        for i in range(0, 20, size):
            annotate(
                f"batch-{size}-{i}", base, english, dev[slice(i, i + size)]
            )
    compact = (
        "Return one line containing exactly 25 digits, one digit per "
        "review in input order. Use digits 0 to 5 only. No spaces, "
        "IDs or explanations. Example for three reviews: 204."
    )
    for i in range(0, 100, 25):
        annotate(f"packed-{i}", base, english, test[slice(i, i + 25)], compact)
    for i in range(5):
        annotate(f"reasoning-{i}", base, english, dev[:10], effort="low")


def run() -> None:
    global base, teacher
    prepare()
    available = list(models)
    settings[models["Inkling"]] = "minimal"
    if not available:
        return
    base = models[available[0]]
    teacher = next(
        models[name]
        for name in ("Haiku", "Luna", "DeepSeek", "Qwen", "Inkling", "Solar")
        if name in available
    )
    print("Основная модель", base, "GEPA", teacher, flush=True)
    measure_time("fixed")
    try:
        result = tune()
    except Exception as exc:
        print("GEPA", type(exc).__name__, str(exc)[:100], flush=True)
        result = {}
    runs = variants(available, result)
    if "GEPA" in runs or "Candidate" in runs:
        variant = runs.get("GEPA", runs.get("Candidate"))
        runs["Transfer"] = (models["Solar"], variant[1], format_en)
    run_test(runs)
    extras()
    print("USD", sum(r["usage"].get("cost", 0) for r in read_calls()))


if connected:
    run()
