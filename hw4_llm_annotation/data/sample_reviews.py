import csv
import json
import random
import re
from pathlib import Path

banks = [[], [], [], [], [], []]
patterns = [
    r"размер|маломер|велик|тесн|коротк|узк|длинн",
    r"качеств|ткан|шов|швы|дыр|нитк|синтетик|запах",
    r"фото|описан|картин|цвет|соответств|вместо",
    r"достав|продав|посыл|приш[ел]|трек|месяц|заказ|упаков",
    r"цен|деньг|возврат|стоит|разочар|ужас|плох|кошмар",
]
seen = set()
r = random.Random(404)
with open("reviews.tsv", encoding="utf-8-sig") as f:
    for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
        s = " ".join(row["review"].split())
        key = re.sub(r"[^а-я0-9]", "", s.lower().replace("ё", "е"))
        if (
            not 45 <= len(s) <= 230
            or len(key) < 33
            or key in seen
            or re.search(
                r"@|https?|www\.|\d{6}|(?:\d[ .()-]*){9}|\b[a-z]+\.[a-z]+",
                s,
                re.I,
            )
        ):
            continue
        seen.add(key)
        hits = [
            j
            for j, pattern in enumerate(patterns, 1)
            if re.search(pattern, s, re.I)
        ]
        banks[r.choice(hits) if hits else 0].append((i, s))
for bank in banks:
    r.shuffle(bank)
print([len(b) for b in banks])
for name, counts in [
    ("train", [7, 10, 10, 12, 11, 10]),
    ("dev", [5, 7, 7, 8, 7, 6]),
    ("test", [12, 17, 17, 20, 18, 16]),
]:
    entries = [
        (*banks[j].pop(), j) for j, n in enumerate(counts) for _ in range(n)
    ]
    r.shuffle(entries)
    rows = [
        dict(id=f"{name}-{i + 1:03}", row=index, bucket=j, text=text)
        for i, (index, text, j) in enumerate(entries)
    ]
    Path(name + ".json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1)
    )
    print(name, [x["text"] for x in rows[:2]])
