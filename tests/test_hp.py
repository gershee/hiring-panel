"""Unit tests for the pieces that can be checked without calling an API. Run: python -m unittest discover -s tests"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hp.judge import cell_seed, validate  # noqa: E402
from hp.report import newcombe_diff, rank_themes  # noqa: E402
from hp.snapshot import decode_cf_emails, html_to_text, mask_phone  # noqa: E402
from hp.stats import bootstrap_mean_ci, summarize, wilson  # noqa: E402


class StatsTests(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi = wilson(0, 15)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2039, places=3)
        lo, hi = wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)

    def test_wilson_empty(self):
        self.assertEqual(wilson(0, 0), (0.0, 1.0))

    def test_bootstrap_degenerate_and_bounds(self):
        self.assertEqual(bootstrap_mean_ci([3, 3, 3]), (3, 3))
        lo, hi = bootstrap_mean_ci([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertTrue(1 < lo < 5.5 < hi < 10)

    def test_bootstrap_is_seeded(self):
        xs = [2, 3, 3, 4, 8]
        self.assertEqual(bootstrap_mean_ci(xs), bootstrap_mean_ci(xs))

    def test_summarize(self):
        js = [{"advance": "yes", "score": 8}, {"advance": "no", "score": 4}, {"advance": "no", "score": 3}]
        s = summarize(js)
        self.assertEqual((s["n"], s["advance_k"]), (3, 1))
        self.assertAlmostEqual(s["mean_score"], 5.0)

    def test_newcombe_zero_diff_contains_zero(self):
        d, lo, hi = newcombe_diff(3, 15, 3, 15)
        self.assertEqual(d, 0)
        self.assertTrue(lo < 0 < hi)

    def test_newcombe_clear_gain(self):
        d, lo, hi = newcombe_diff(14, 15, 0, 15)
        self.assertGreater(lo, 0.5)


class JudgeTests(unittest.TestCase):
    good = {"advance": "no", "score": 3, "strengths": ["a", "b", "c"], "red_flags": ["x", "y", "z"],
            "what_i_think_this_person_is": "a founder", "fixes_to_flip": ["do this"]}

    def test_validate_ok(self):
        self.assertEqual(validate(dict(self.good))["score"], 3)

    def test_validate_rejects_bad(self):
        for patch in ({"advance": "maybe"}, {"score": 11}, {"score": "3"}, {"strengths": ["a"]}, {"fixes_to_flip": []},
                      {"what_i_think_this_person_is": ""}):
            with self.assertRaises(ValueError, msg=str(patch)):
                validate({**self.good, **patch})

    def test_validate_truncates_extra(self):
        j = validate({**self.good, "strengths": ["a", "b", "c", "d"]})
        self.assertEqual(len(j["strengths"]), 3)

    def test_seed_stable_and_distinct(self):
        self.assertEqual(cell_seed("r", "p", "s", 0), cell_seed("r", "p", "s", 0))
        self.assertNotEqual(cell_seed("r", "p", "s", 0), cell_seed("r", "p", "s", 1))


class ThemeTests(unittest.TestCase):
    def test_counts_distinct_judgments_once(self):
        block = {"themes": [{"id": "T1", "label": "L", "definition": "d"}],
                 "items": [{"jid": "a", "source": "resume", "text": "x"}, {"jid": "a", "source": "resume", "text": "y"},
                           {"jid": "b", "source": "website", "text": "x"}],
                 "assign": ["T1", "T1", "T1"]}
        rows = rank_themes(block, 10)
        self.assertEqual(rows[0]["n"], 2)
        self.assertEqual(rows[0]["by_source"], {"resume": 1, "website": 1, "linkedin": 0})


class SnapshotTests(unittest.TestCase):
    def test_phone_masked(self):
        self.assertEqual(mask_phone("call (305) 555-0123 now"), "call [phone number] now")
        self.assertEqual(mask_phone("2026-12-03 and 1.37 MB"), "2026-12-03 and 1.37 MB")

    def test_cloudflare_email_decoded(self):
        # 'me@gershee.com' xor-encoded with key 0x42
        key = 0x42
        enc = f"{key:02x}" + "".join(f"{ord(c) ^ key:02x}" for c in "me@gershee.com")
        html = f'<a href="/cdn-cgi/l/email-protection#{enc}"><span class="__cf_email__" data-cfemail="{enc}">[email&#160;protected]</span></a>'
        self.assertIn("me@gershee.com", decode_cf_emails(html))
        text, _ = html_to_text(html, "https://x.test")
        self.assertIn("me@gershee.com", text)

    def test_html_text_skips_scripts_and_shows_links(self):
        text, links = html_to_text("<html><head><title>T</title></head><body><script>var x=1</script><p>Hi <a href='https://a.test/x'>there</a></p></body></html>",
                                   "https://x.test")
        self.assertNotIn("var x", text)
        self.assertIn("[link: https://a.test/x]", text)
        self.assertEqual(links, ["https://a.test/x"])


if __name__ == "__main__":
    unittest.main()
