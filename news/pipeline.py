#!/usr/bin/env python3
"""
Ежедневный выпуск учебных новостей на иврите для приложения «Иврит».

Каждый день — 3 новости: Общество, Технологии, Культура. Уровни по кругу (алеф / бет / гимель):
у каждой темы каждый день свой, за три дня тема проходит все три уровня.

Как соблюдаются права:
  * с новостных сайтов берутся ТОЛЬКО факты — заголовки из RSS Google Новостей (факты не охраняются
    авторским правом); текст статей и фото не копируются;
  * учебный текст пишет Gemini — своими словами, упрощённо, с русским заголовком и переводом;
  * картинка — только со свободной лицензией из Wikimedia Commons (CC0 / PD / CC BY / CC BY-SA)
    с указанием автора; если подходящей нет — приложение покажет значок темы;
  * в выпуске сохраняются ссылки на исходные сообщения.

Дальше: никуд — модель Dicta (dicta-il/dictabert-large-char-menaked, CC BY 4.0),
голос — Google Cloud TTS, Chirp 3 HD «Iapetus» (как в приложении).

Ключи — только из переменных окружения (секреты GitHub): GEMINI_API_KEY, GOOGLE_TTS_API_KEY.

  python news/pipeline.py                 # сделать выпуск на сегодня
  python news/pipeline.py --date 2026-11-15 --no-nikud --no-audio   # быстрый прогон без модели и голоса
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hebrew import audio_name, strip_nikud, words_plain  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEED = ROOT / "feed"
AUDIO = ROOT / "audio"
KEEP_DAYS = 14         # в latest.json — последние 14 дней
AUDIO_KEEP_DAYS = 30   # MP3 старше месяца удаляются, чтобы репозиторий не рос бесконечно
UA = "HebrewLearningNews/1.0 (personal learning app; github actions)"
# Для RSS — «обычный» User-Agent: с самодельным Google чаще отвечает 503.
RSS_UA = "Mozilla/5.0 (compatible; HebrewLearningNews/1.0; +https://github.com/bella-SOCanalyst/hebrew-news)"

# Модель Gemini: можно задать переменной GEMINI_MODEL; иначе берём самую новую доступную «flash».
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "")
VOICE = "he-IL-Chirp3-HD-Iapetus"

# Темы: (ключ, русское название, раздел Google Новостей)
CATEGORIES = [
    ("society", "Общество", "NATION"),
    ("tech", "Технологии", "TECHNOLOGY"),
    ("culture", "Культура", "ENTERTAINMENT"),
]
# Запасной поиск, если раздел Google Новостей недоступен.
SEARCH = {"NATION": "ישראל חברה", "TECHNOLOGY": "טכנולוגיה", "ENTERTAINMENT": "תרבות"}

# Минимальная длина текста в словах иврита (для всех уровней).
MIN_WORDS = 200

LEVELS = {
    1: dict(name="алеф", cefr="A1–A2", spec=(
        "Level ALEF (absolute beginner, ulpan alef): 26–32 short sentences (6–9 words each). "
        "Only the most frequent ~1000 words. Mostly present tense, simple subject–verb–object. "
        "No idioms, no construct chains (smichut) except very common ones, no passive.")),
    2: dict(name="бет", cefr="A2–B1", spec=(
        "Level BET (ulpan bet): 20–24 sentences (8–12 words each). Common vocabulary, past and future tense "
        "allowed, simple connectors (כי, אבל, לכן, ש־). Avoid rare words and long smichut chains.")),
    3: dict(name="гимель", cefr="B1–B2", spec=(
        "Level GIMEL (ulpan gimel): 16–20 sentences (11–16 words each). Natural newspaper style, "
        "smichut, relative clauses, all tenses and binyanim, typical news vocabulary.")),
}


def levels_for(day: dt.date) -> dict[str, int]:
    """Уровень каждой темы на дату: круговой сдвиг, за 3 дня каждая тема — алеф, бет и гимель."""
    n = day.toordinal()
    return {key: (n + i) % 3 + 1 for i, (key, _, _) in enumerate(CATEGORIES)}


# ---------------------------------------------------------------- сеть

def http(url: str, body: dict | None = None, timeout: int = 60, headers: dict | None = None) -> bytes:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = {"User-Agent": UA}
    if body is not None:
        h["Content-Type"] = "application/json; charset=utf-8"
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        # В журнал — адрес без ключа и начало ответа сервера, чтобы было понятно, что сломалось.
        safe = re.sub(r"key=[^&]+", "key=***", url)
        detail = e.read().decode("utf-8", "replace")[:300].replace("\n", " ")
        raise RuntimeError(f"HTTP {e.code} {safe} — {detail}") from None


# ---------------------------------------------------------------- 1. факты (только заголовки)

# Google Новости с серверов GitHub иногда отвечают 503 («Sorry…») — это временный отказ: ждём и пробуем снова.
RSS_WAITS = (20, 45, 90, 150, 240)


def headlines(topic: str, limit: int = 12) -> list[dict]:
    """Заголовки Google Новостей (Израиль, иврит) по разделу. Это факты, тексты статей не берём."""
    urls = [
        f"https://news.google.com/rss/headlines/section/topic/{topic}?hl=he&gl=IL&ceid=IL:he",
        "https://news.google.com/rss/search?" + urllib.parse.urlencode(
            {"q": SEARCH[topic] + " when:1d", "hl": "he", "gl": "IL", "ceid": "IL:he"}),
    ]
    last: Exception | None = None
    for attempt in range(len(RSS_WAITS) + 1):
        for url in urls:
            try:
                items = parse_rss(http(url, headers={"User-Agent": RSS_UA}).decode("utf-8"), limit)
                if items:
                    return items
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"  заголовки: {str(e)[:160]}", flush=True)
        if attempt < len(RSS_WAITS):
            print(f"  заголовки не получены — повтор через {RSS_WAITS[attempt]} с", flush=True)
            time.sleep(RSS_WAITS[attempt])
    if last:
        raise last
    return []


# ---------------------------------------------------------------- повторы: не брать новость, которая уже выходила

REPEAT_OVERLAP = 0.6   # доля общих слов заголовков, начиная с которой считаем, что это та же новость


def _link_key(url: str) -> str:
    """Ссылка без параметров: Google добавляет ?oc=5 и т. п., а сама статья та же."""
    return (url or "").split("?")[0].strip()


def _title_words(text: str) -> set[str]:
    """Слова заголовка (3+ буквы, без никуда): так заголовки одной истории из разных изданий похожи."""
    return set(re.findall(r"[א-ת]{3,}", strip_nikud(text or "")))


def recent_items(day: dt.date, days: int = KEEP_DAYS) -> list[dict]:
    """Выпуски последних [days] дней ДО указанной даты: ссылки и заголовки уже опубликованных новостей."""
    out = []
    for d in range(1, days + 1):
        f = FEED / "archive" / f"{(day - dt.timedelta(days=d)).isoformat()}.json"
        if not f.exists():
            continue
        try:
            items = json.loads(f.read_text(encoding="utf-8"))["items"]
        except (ValueError, KeyError):
            continue
        for it in items:
            src = (it.get("sources") or [{}])[0]
            out.append({"url": _link_key(src.get("url", "")), "title_he": src.get("title", "") + " " + it.get("title_plain", ""),
                        "title_ru": it.get("title_ru", "")})
    return out


def is_repeat(head: dict, recent: list[dict]) -> bool:
    """Заголовок — повтор, если ссылка уже была или слова заголовка почти те же, что у вышедшей новости."""
    link = _link_key(head.get("link", ""))
    words = _title_words(head.get("title", ""))
    for r in recent:
        if link and link == r["url"]:
            return True
        rw = _title_words(r["title_he"])
        if len(words) >= 3 and rw and len(words & rw) / min(len(words), len(rw)) >= REPEAT_OVERLAP:
            return True
    return False


def parse_rss(xml_text: str, limit: int = 12) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        source = (item.findtext("source") or "").strip()
        # «Заголовок - Источник» → отделяем источник
        if source and title.endswith(" - " + source):
            title = title[: -len(" - " + source)]
        if title:
            out.append({"title": html.unescape(title), "source": source, "link": link,
                        "related": related_headlines(item.findtext("description") or "", title)})
        if len(out) >= limit:
            break
    return out


def related_headlines(description_html: str, main_title: str, limit: int = 5) -> list[str]:
    """В описании элемента Google Новостей — заголовки других изданий о том же событии: больше фактов."""
    out = []
    for m in re.finditer(r"<a [^>]*>(.*?)</a>", html.unescape(description_html), re.S):
        t = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
        if t and t != main_title and t not in out:
            out.append(t)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- 2. текст (Gemini)

ARTICLE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "chosen_index": {"type": "INTEGER"},
        "title_he": {"type": "STRING"},
        "title_ru": {"type": "STRING"},
        "sentences": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {"he": {"type": "STRING"}, "ru": {"type": "STRING"}},
            "required": ["he", "ru"],
        }},
        "image_query": {"type": "STRING"},
        "glossary": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {
                "form": {"type": "STRING"},
                "lemma": {"type": "STRING"},
                "pos": {"type": "STRING", "enum": [
                    "NOUN", "VERB", "ADJECTIVE", "ADVERB", "PRONOUN", "PREPOSITION",
                    "CONJUNCTION", "PARTICLE", "NUMERAL", "PROPER_NOUN", "PHRASE"]},
                "ru": {"type": "STRING"},
                "root": {"type": "STRING"},
                "binyan": {"type": "STRING", "enum": [
                    "NONE", "PAAL", "NIFAL", "PIEL", "PUAL", "HIFIL", "HUFAL", "HITPAEL"]},
            },
            "required": ["form", "lemma", "pos", "ru"],
        }},
    },
    "required": ["chosen_index", "title_he", "title_ru", "sentences", "image_query", "glossary"],
}


def prompt_for(category_ru: str, level: int, heads: list[dict], avoid: list[str] | None = None) -> str:
    lv = LEVELS[level]
    avoid_text = ""
    if avoid:
        avoid_text = ("\nStories already published in the last days — do NOT choose a headline about the same event "
                      "or topic, even from another outlet or with other words:\n"
                      + "\n".join(f"  - {a}" for a in avoid[:15]) + "\n")
    def head_line(i: int, h: dict) -> str:
        rel = "".join(f"\n     · {r}" for r in h.get("related", []))
        return f"{i}. {h['title']} ({h['source']}){rel}"
    lines = "\n".join(head_line(i, h) for i, h in enumerate(heads))
    return f"""You write ORIGINAL news texts in Hebrew for Russian-speaking adult learners of Hebrew.

Topic: {category_ru}. Today's Israeli headlines (facts only; lines with · are other outlets' headlines about the same story):
{lines}
{avoid_text}
1. Choose ONE headline (chosen_index) that suits learners: prefer neutral or positive, everyday,
   understandable stories; avoid graphic violence, casualties, crime details and partisan politics.
2. Write the story in YOUR OWN WORDS — do not reproduce any outlet's wording. Use only facts from the
   headlines plus widely known background; do not invent names, numbers, quotes or details.
3. {lv['spec']}
   Structure: what happened (facts from the headlines) → background a learner needs to understand it
   (what the place / organization / phenomenon is — only well-known general facts) → why it matters
   for everyday life in Israel. Reach the required length with this context, never with invented details.
   LENGTH IS MANDATORY: the whole text must have at least {MIN_WORDS} Hebrew words (aim for {MIN_WORDS + 30}).
4. Spelling: modern Israeli full spelling (כתיב מלא) WITHOUT nikud, like a newspaper.
5. title_he: short Hebrew headline (no nikud). title_ru: natural Russian headline.
6. sentences: each Hebrew sentence with an accurate natural Russian translation.
7. image_query: 2–4 English words for a free stock photo on Wikimedia Commons (a generic scene or object,
   never a real person's name), e.g. "electric bus city", "theater stage".
8. glossary: every content word of the text once (nouns, verbs, adjectives, adverbs, numerals, phrases;
   skip names of people). form = exactly as in the text but WITHOUT prefixes ו/ה/ב/ל/כ/מ/ש;
   lemma = dictionary form without nikud (verbs: infinitive, nouns: singular, adjectives: masculine singular);
   ru = short Russian translation of the lemma; root = consonants with dashes like "כ-ת-ב" or "" ;
   binyan for verbs, otherwise NONE.
"""


_model_cache: list[str] = []


def pick_models(api_key: str) -> list[str]:
    """Модели «flash» от лучшей к запасным (имена моделей Google со временем меняются)."""
    if GEMINI_MODEL:
        return [GEMINI_MODEL]
    if _model_cache:
        return _model_cache
    data = json.loads(http(f"https://generativelanguage.googleapis.com/v1beta/models?pageSize=200&key={api_key}"))
    names = [
        m["name"].removeprefix("models/") for m in data.get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
        and "flash" in m["name"] and not any(x in m["name"] for x in ("image", "tts", "audio", "live", "thinking", "exp"))
    ]
    if not names:
        raise RuntimeError("Gemini: не найдено ни одной модели flash — проверьте, что ключ от Google AI Studio")

    def rank(n: str) -> tuple:
        nums = re.findall(r"\d+(?:\.\d+)?", n)
        # сначала стабильные, затем новее; «lite» — только как запасная
        return ("preview" not in n, "lite" not in n, float(nums[0]) if nums else 0.0, n)

    # Все подходящие модели: у самых новых бесплатная дневная квота маленькая — тогда идём к следующим.
    _model_cache.extend(sorted(names, key=rank, reverse=True)[:8])
    print("Модели Gemini (по порядку): " + ", ".join(_model_cache), flush=True)
    return _model_cache


RETRYABLE = ("HTTP 429", "HTTP 500", "HTTP 503", "HTTP 504", "timed out", "Connection reset", "Remote end closed")

# Модели, у которых на сегодня кончилась квота: в этом запуске больше не пробуем (и не ждём впустую).
_exhausted: set[str] = set()


def quota_exhausted(msg: str) -> bool:
    """429 из-за квоты (дневной лимит бесплатного уровня), а не кратковременной перегрузки."""
    m = msg.lower()
    return "429" in m and ("quota" in m or "resource_exhausted" in m or "квот" in m)


def gemini(api_key: str, prompt: str, schema: dict) -> dict:
    """Запрос к Gemini с повторами: при перегрузке (503/429) и таймауте ждём и пробуем снова, затем — запасную модель."""
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.6,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    last: Exception | None = None
    for model in pick_models(api_key):
        if model in _exhausted:
            continue
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(3):
            try:
                resp = json.loads(http(url, body, timeout=300))
                text = resp["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
            except Exception as e:  # noqa: BLE001
                last = e
                msg = str(e)
                if quota_exhausted(msg):
                    # Квота модели на сегодня кончилась — ждать бесполезно, сразу следующая модель.
                    _exhausted.add(model)
                    print(f"  {model}: квота на сегодня исчерпана — беру следующую модель", flush=True)
                    break
                if not any(r in msg for r in RETRYABLE):
                    break  # ошибка не временная — сразу следующая модель
                wait = 20 * (attempt + 1)
                print(f"  {model}: {msg[:120]} — повтор через {wait} с", flush=True)
                time.sleep(wait)
        print(f"  {model} не ответила, пробую запасную модель", flush=True)
    raise last or RuntimeError("Gemini не ответил")


def clean_hebrew(s: str) -> str:
    """Убираем никуд (если модель всё-таки поставила) и лишние пробелы."""
    return re.sub(r"\s+", " ", strip_nikud(s)).strip()


# ---------------------------------------------------------------- 3. картинка (Wikimedia Commons)

FREE = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? [0-9.]+)", re.IGNORECASE)


def commons_image(query: str) -> dict | None:
    params = {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": "15",
        "prop": "imageinfo", "iiprop": "url|extmetadata|size", "iiurlwidth": "960",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    data = json.loads(http(url, timeout=30))
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    for p in pages:
        info = (p.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        lic = (meta.get("LicenseShortName") or {}).get("value", "")
        if not FREE.match(lic.strip()) or info.get("width", 0) < 600 or info.get("width", 0) < info.get("height", 1):
            continue
        artist = re.sub(r"<[^>]+>", "", (meta.get("Artist") or {}).get("value", "")).strip() or "автор не указан"
        return {
            "url": info.get("thumburl") or info.get("url"),
            "author": html.unescape(artist)[:80],
            "license": lic,
            "page": info.get("descriptionurl"),
        }
    return None


# ---------------------------------------------------------------- 4. никуд (Dicta)

class Nikud:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer  # импорт только при запуске
        mid = "dicta-il/dictabert-large-char-menaked"
        self.tok = AutoTokenizer.from_pretrained(mid)
        self.model = AutoModel.from_pretrained(mid, trust_remote_code=True)
        self.model.eval()

    def vocalize(self, plain: list[str]) -> list[str]:
        # '*' помечает буквы-огласовки (ктив мале): убираем знак, буквы оставляем — как в «שער למתחיל».
        out = []
        for i in range(0, len(plain), 16):
            out.extend(self.model.predict(plain[i:i + 16], self.tok, mark_matres_lectionis="*"))
        return [s.replace("*", "") for s in out]


class NoNikud:
    def vocalize(self, plain: list[str]) -> list[str]:
        return list(plain)


def align_forms(plain: str, vocal: str) -> dict[str, str]:
    """Слово без никуда → то же слово с никудом (буквы и пробелы у Dicta совпадают с исходником)."""
    pw, vw = plain.split(" "), vocal.split(" ")
    if len(pw) != len(vw):
        return {}
    out = {}
    for p, v in zip(pw, vw):
        key = words_plain(p)
        if key and strip_nikud(words_plain(v)) == key:
            out[key] = words_plain(v)
    return out


# ---------------------------------------------------------------- 5. голос (Google TTS)

def synthesize(api_key: str, text: str) -> bytes:
    url = f"https://texttospeech.googleapis.com/v1/text:synthesize?key={api_key}"
    body = {
        "input": {"text": text},
        "voice": {"languageCode": "he-IL", "name": VOICE},
        "audioConfig": {"audioEncoding": "MP3", "speakingRate": 1.0},
    }
    return base64.b64decode(json.loads(http(url, body))["audioContent"])


# ---------------------------------------------------------------- сборка выпуска

def count_words(sentences: list[dict]) -> int:
    """Число слов иврита в тексте (токены, где есть хотя бы одна буква)."""
    return sum(1 for s in sentences for t in s["plain"].split() if words_plain(t))


def make_item(day: dt.date, key: str, cat_ru: str, topic: str, level: int, gemini_key: str,
              recent: list[dict] | None = None) -> dict | None:
    heads = headlines(topic)
    if not heads:
        print(f"[{cat_ru}] нет заголовков", flush=True)
        return None
    recent = recent or []
    fresh = [h for h in heads if not is_repeat(h, recent)]
    if len(fresh) < len(heads):
        print(f"[{cat_ru}] уже выходили: {len(heads) - len(fresh)} из {len(heads)} заголовков — пропускаю", flush=True)
    if fresh:
        heads = fresh
    else:
        print(f"[{cat_ru}] все заголовки уже выходили — беру как есть", flush=True)
    avoid = [r["title_ru"] for r in recent if r.get("title_ru")]
    prompt = prompt_for(cat_ru, level, heads, avoid)
    art = gemini(gemini_key, prompt, ARTICLE_SCHEMA)
    # Модели часто пишут короче, чем просили: если меньше MIN_WORDS — один повтор с указанием длины.
    n = count_words([{"plain": clean_hebrew(s.get("he", ""))} for s in art.get("sentences", [])])
    if n < MIN_WORDS:
        print(f"[{cat_ru}] текст {n} слов < {MIN_WORDS} — прошу длиннее", flush=True)
        retry = gemini(gemini_key, prompt + (
            f"\nIMPORTANT: a previous draft had only {n} words — far too short. Write the same story again with "
            f"at least {MIN_WORDS + 40} Hebrew words: add more background and context, keep the level's sentence length.\n"
        ), ARTICLE_SCHEMA)
        n2 = count_words([{"plain": clean_hebrew(s.get("he", ""))} for s in retry.get("sentences", [])])
        if n2 > n:
            art, n = retry, n2
    print(f"[{cat_ru}] длина: {n} слов", flush=True)
    chosen = heads[min(max(art.get("chosen_index", 0), 0), len(heads) - 1)]
    sentences = [{"plain": clean_hebrew(s["he"]), "ru": s["ru"].strip()} for s in art["sentences"] if s.get("he")]
    image = None
    try:
        image = commons_image(art.get("image_query", ""))
    except Exception as e:  # картинка не обязательна
        print(f"[{cat_ru}] картинка: {e}", flush=True)
    return {
        "id": f"{day.isoformat()}-{key}",
        "date": day.isoformat(),
        "category": cat_ru,
        "level": level,
        "cefr": LEVELS[level]["cefr"],
        "title_ru": art["title_ru"].strip(),
        "title_plain": clean_hebrew(art["title_he"]),
        "sentences": sentences,
        "glossary": [
            {k: (g.get(k) or "").strip() for k in ("form", "lemma", "pos", "ru", "root", "binyan")}
            for g in art.get("glossary", []) if g.get("lemma")
        ],
        "image": image,
        "sources": [{"title": chosen["title"], "outlet": chosen["source"], "url": chosen["link"]}],
    }


def add_nikud(items: list[dict], nikud) -> None:
    for it in items:
        plains = [it["title_plain"]] + [s["plain"] for s in it["sentences"]]
        vocal = nikud.vocalize(plains)
        it["title_he"] = vocal[0]
        forms: dict[str, str] = {}
        for s, v in zip(it["sentences"], vocal[1:]):
            s["he"] = v
            forms.update(align_forms(s["plain"], v))
        lemmas = [clean_hebrew(g["lemma"]) for g in it["glossary"]]
        lemma_vocal = nikud.vocalize(lemmas) if lemmas else []
        for g, lv in zip(it["glossary"], lemma_vocal):
            g["lemma"] = clean_hebrew(g["lemma"])
            g["lemma_nikud"] = lv
            g["form"] = clean_hebrew(g["form"])
            g["form_nikud"] = forms.get(g["form"], "")


def add_audio(items: list[dict], tts_key: str, day: dt.date) -> None:
    folder = AUDIO / day.isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    for it in items:
        for s in it["sentences"]:
            name = audio_name(strip_nikud(s["he"])) + ".mp3"
            path = folder / name
            if not path.exists():
                path.write_bytes(synthesize(tts_key, s["plain"]))
            s["audio"] = f"audio/{day.isoformat()}/{name}"


def write_feed(day: dt.date, items: list[dict]) -> None:
    (FEED / "archive").mkdir(parents=True, exist_ok=True)
    (FEED / "archive" / f"{day.isoformat()}.json").write_text(
        json.dumps({"date": day.isoformat(), "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    # latest.json — все выпуски за последние KEEP_DAYS дней (приложение берёт то, чего у него нет).
    all_items = []
    for d in range(KEEP_DAYS):
        f = FEED / "archive" / f"{(day - dt.timedelta(days=d)).isoformat()}.json"
        if f.exists():
            all_items += json.loads(f.read_text(encoding="utf-8"))["items"]
    (FEED / "latest.json").write_text(json.dumps({
        "format": 1,
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "items": all_items,
    }, ensure_ascii=False, indent=1), encoding="utf-8")


def prune_audio(day: dt.date) -> None:
    if not AUDIO.exists():
        return
    for d in AUDIO.iterdir():
        try:
            if (day - dt.date.fromisoformat(d.name)).days > AUDIO_KEEP_DAYS:
                shutil.rmtree(d)
        except ValueError:
            pass


_T0 = time.time()


def stamp(what: str) -> None:
    """Сколько прошло с начала запуска — чтобы по логу было видно, на каком шаге уходит время."""
    print(f"⏱ {int(time.time() - _T0) // 60} мин {int(time.time() - _T0) % 60} с — {what}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="дата выпуска YYYY-MM-DD (по умолчанию — сегодня по Израилю)")
    ap.add_argument("--no-nikud", action="store_true")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--force", action="store_true", help="пересоздать выпуск, даже если он уже есть")
    args = ap.parse_args(argv)

    israel = dt.timezone(dt.timedelta(hours=2))
    day = dt.date.fromisoformat(args.date) if args.date else dt.datetime.now(israel).date()
    if (FEED / "archive" / f"{day.isoformat()}.json").exists() and not args.force:
        print(f"Выпуск {day} уже есть.")
        return 0

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    tts_key = os.environ.get("GOOGLE_TTS_API_KEY", "").strip()
    if not gemini_key:
        print("Нет GEMINI_API_KEY (секрет репозитория).")
        return 2

    lv = levels_for(day)
    recent = recent_items(day)
    items = []
    for key, cat_ru, topic in CATEGORIES:
        try:
            it = make_item(day, key, cat_ru, topic, lv[key], gemini_key, recent)
            if it:
                items.append(it)
                print(f"[{cat_ru}] уровень {LEVELS[lv[key]]['name']}: {it['title_ru']}", flush=True)
        except Exception as e:  # одна тема упала — остальные всё равно выйдут
            print(f"[{cat_ru}] ошибка: {e}", flush=True)
    if not items:
        print("Не получилось ни одной новости.")
        return 1

    stamp(f"тексты готовы ({len(items)} шт.), загружаю модель никуда")
    nikud = NoNikud() if args.no_nikud else Nikud()
    stamp("модель никуда загружена, ставлю никуд")
    add_nikud(items, nikud)
    stamp("никуд поставлен, озвучиваю")
    if not args.no_audio and tts_key:
        add_audio(items, tts_key, day)
    stamp("голос готов, записываю выпуск")
    write_feed(day, items)
    prune_audio(day)
    stamp(f"готово: {len(items)} новости за {day}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
