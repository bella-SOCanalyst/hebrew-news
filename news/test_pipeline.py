import datetime as dt
import json
import unittest

import pipeline as p
from hebrew import audio_name, strip_nikud


class LevelsTest(unittest.TestCase):
    def test_every_day_has_alef_bet_gimel(self):
        for d in range(30):
            lv = p.levels_for(dt.date(2026, 11, 1) + dt.timedelta(days=d))
            self.assertEqual(sorted(lv.values()), [1, 2, 3])

    def test_each_topic_rotates_through_all_levels_in_3_days(self):
        start = dt.date(2026, 11, 14)
        for key, _, _ in p.CATEGORIES:
            seen = {p.levels_for(start + dt.timedelta(days=d))[key] for d in range(3)}
            self.assertEqual(seen, {1, 2, 3})


class QuotaTest(unittest.TestCase):
    def test_quota_switches_model_without_waiting(self):
        calls = []

        def fake_http(url, body=None, timeout=60, headers=None):
            calls.append(url)
            if "big-flash" in url:
                raise RuntimeError('HTTP 429 ... { "error": { "code": 429, "message": "You exceeded your current quota", "status": "RESOURCE_EXHAUSTED" } }')
            return json.dumps({"candidates": [{"content": {"parts": [{"text": '{"ok": 1}'}]}}]}).encode()

        old_http, old_cache, old_sleep = p.http, list(p._model_cache), p.time.sleep
        p.http = fake_http
        p._model_cache[:] = ["big-flash", "small-flash"]
        p._exhausted.clear()
        p.time.sleep = lambda s: self.fail("не должно быть ожидания при исчерпанной квоте")
        try:
            self.assertEqual(p.gemini("k", "x", {}), {"ok": 1})
            self.assertEqual(p.gemini("k", "y", {}), {"ok": 1})
            self.assertEqual(sum("big-flash" in c for c in calls), 1)  # второй раз исчерпанную модель не трогаем
        finally:
            p.http, p.time.sleep = old_http, old_sleep
            p._model_cache[:] = old_cache
            p._exhausted.clear()


class LengthTest(unittest.TestCase):
    def test_count_words_skips_punctuation(self):
        self.assertEqual(p.count_words([{"plain": "שלום עולם , היום - יום יפה."}, {"plain": "כן"}]), 6)

    def test_prompt_demands_min_words(self):
        prompt = p.prompt_for("Общество", 1, [{"title": "כותרת", "source": "ynet"}])
        self.assertIn(str(p.MIN_WORDS), prompt)


class RssTest(unittest.TestCase):
    def test_source_suffix_removed(self):
        xml = """<rss><channel>
        <item><title>רכבת חדשה לחיפה - ynet</title><link>https://x/1</link><source url="https://ynet">ynet</source></item>
        <item><title>פסטיבל בתל אביב &amp; ביפו - כאן</title><link>https://x/2</link><source>כאן</source></item>
        </channel></rss>"""
        items = p.parse_rss(xml)
        self.assertEqual(items[0]["title"], "רכבת חדשה לחיפה")
        self.assertEqual(items[0]["source"], "ynet")
        self.assertEqual(items[1]["title"], "פסטיבל בתל אביב & ביפו")


class AlignTest(unittest.TestCase):
    def test_forms_mapped_with_punctuation(self):
        m = p.align_forms("הספרייה נפתחה, היום", "הַסִּפְרִיָּה נִפְתְּחָה, הַיּוֹם")
        self.assertEqual(m["נפתחה"], "נִפְתְּחָה")
        self.assertEqual(m["היום"], "הַיּוֹם")

    def test_length_mismatch_gives_nothing(self):
        self.assertEqual(p.align_forms("א ב", "אַ"), {})


class AudioNameTest(unittest.TestCase):
    def test_same_as_app(self):
        # То же имя, что считает SpeechPlayer.audioName(stripNikud(textWithNikud)).
        self.assertEqual(audio_name(strip_nikud("שָׁלוֹם")), audio_name("שלום"))
        self.assertEqual(len(audio_name("שלום")), 16)


class HeadlinesRetryTest(unittest.TestCase):
    RSS = "<rss><channel><item><title>כותרת - מקור</title><link>http://x</link><source>מקור</source></item></channel></rss>"

    def test_retries_after_503_then_succeeds(self):
        calls = []

        def fake_http(url, *a, **k):
            calls.append(url)
            if len(calls) < 5:  # две полные попытки (по два адреса) отказ, дальше — ответ
                raise RuntimeError("HTTP 503 https://news.google.com — Sorry")
            return self.RSS.encode("utf-8")

        old_http, old_sleep, old_waits = p.http, p.time.sleep, p.RSS_WAITS
        p.http, p.time.sleep, p.RSS_WAITS = fake_http, lambda s: None, (1, 1, 1)
        try:
            items = p.headlines("NATION")
        finally:
            p.http, p.time.sleep, p.RSS_WAITS = old_http, old_sleep, old_waits
        self.assertEqual(items[0]["title"], "כותרת")
        self.assertEqual(len(calls), 5)

    def test_gives_up_after_all_attempts(self):
        def fake_http(url, *a, **k):
            raise RuntimeError("HTTP 503")

        old_http, old_sleep, old_waits = p.http, p.time.sleep, p.RSS_WAITS
        p.http, p.time.sleep, p.RSS_WAITS = fake_http, lambda s: None, (1, 1)
        try:
            with self.assertRaises(RuntimeError):
                p.headlines("NATION")
        finally:
            p.http, p.time.sleep, p.RSS_WAITS = old_http, old_sleep, old_waits


class RepeatTest(unittest.TestCase):
    def setUp(self):
        import tempfile, pathlib
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        (self.tmp / "archive").mkdir()
        self.old_feed = p.FEED
        p.FEED = self.tmp
        item = {"title_ru": "Google открывает ИИ-агента", "title_plain": "גוגל פותחת סוכן בינה מלאכותית",
                "sources": [{"title": "גוגל פותחת סוכן בינה מלאכותית לשימוש חופשי", "url": "https://news.google.com/rss/articles/AAA?oc=5"}]}
        (self.tmp / "archive" / "2026-12-04.json").write_text(json.dumps({"items": [item]}, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        p.FEED = self.old_feed

    def test_recent_items_exclude_the_day_itself_and_future(self):
        self.assertEqual(len(p.recent_items(dt.date(2026, 12, 5))), 1)
        self.assertEqual(len(p.recent_items(dt.date(2026, 12, 4))), 0)

    def test_same_link_with_other_query_is_repeat(self):
        recent = p.recent_items(dt.date(2026, 12, 5))
        head = {"title": "משהו אחר לגמרי", "link": "https://news.google.com/rss/articles/AAA?oc=9"}
        self.assertTrue(p.is_repeat(head, recent))

    def test_same_story_other_outlet_is_repeat(self):
        recent = p.recent_items(dt.date(2026, 12, 5))
        head = {"title": "גוגל פותחת סוכן בינה מלאכותית חינם לכולם", "link": "https://x/other"}
        self.assertTrue(p.is_repeat(head, recent))

    def test_new_story_is_not_repeat(self):
        recent = p.recent_items(dt.date(2026, 12, 5))
        head = {"title": "קו רכבת חדש נפתח בצפון הארץ", "link": "https://x/new"}
        self.assertFalse(p.is_repeat(head, recent))

    def test_prompt_lists_recent_titles(self):
        heads = [{"title": "כותרת", "source": "מקור", "link": "u", "related": []}]
        text = p.prompt_for("Технологии", 1, heads, ["Google открывает ИИ-агента"])
        self.assertIn("do NOT choose", text)
        self.assertIn("Google открывает ИИ-агента", text)
        self.assertNotIn("do NOT choose", p.prompt_for("Технологии", 1, heads))


if __name__ == "__main__":
    unittest.main()
