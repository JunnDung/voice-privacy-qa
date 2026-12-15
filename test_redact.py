import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave
from struct import pack
from redact import Word, detect, mask_pcm16

def seq(tokens, prob=.97, start=.6):
    return [Word(t,start+i*.18,start+i*.18+.14,prob)
            for i,t in enumerate(tokens.split("|"))]

SPOKEN="không|chín|tám|bảy|sáu|năm|bốn|ba|hai|một"

class Tests(unittest.TestCase):
    def test_normalized_formats(self):
        for source in (SPOKEN,"0987|654|321","+84|987|654|321",
                       "0987.654.321","không|987|654321",
                       "không|chín|tám|bẩy|sáu|lăm|tư|ba|hai|mốt",
                       "0|987654321","084|321|4567"):
            with self.subTest(source=source):
                self.assertEqual([d["kind"] for d in detect(seq(source))],["phone"])

    def test_low_confidence_is_masked_but_needs_review(self):
        self.assertEqual(detect(seq(SPOKEN,.45))[0]["action"],"mask_and_review")

    def test_near_miss_stays_flagged(self):
        self.assertEqual(detect(seq("098765432"))[0]["action"],"review")

    def test_no_substring_of_long_id(self):
        self.assertFalse(any(d["action"].startswith("mask") for d in detect(seq("098765432123"))))

    def test_unrelated_number_sequences(self):
        for source in ("ngày|15|12|2026","tổng|1250000","mã|1234567890"):
            self.assertEqual(detect(seq(source)),[])

    def test_long_pause_prevents_wrong_join(self):
        self.assertEqual(detect(seq("0987")+seq("654321",start=3)),[])

    def test_stereo_mask_replaces_original_samples(self):
        rate=1000
        frame=pack("<hh",544,640)
        original=frame*1000
        out, ranges = mask_pcm16(original,rate,2,[{"start":.3,"end":.65,"action":"mask"}])
        lo,hi=ranges[0]
        self.assertTrue(lo <= 300 and hi >= 650)
        self.assertEqual(out[lo*4:hi*4],b"\0"*((hi-lo)*4))
        self.assertEqual(out[:lo*4],original[:lo*4])
        self.assertEqual(out[hi*4:],original[hi*4:])

    def test_cli_does_not_export_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            words=seq(SPOKEN)
            with wave.open(str(p/"tone.wav"),"wb") as audio:
                audio.setparams((1,2,16000,48000,"NONE","not compressed"))
                audio.writeframes(pack("<h",1234)*48000)
            (p/"words.json").write_text(json.dumps([vars(w) for w in words]),encoding="utf-8")
            subprocess.run([sys.executable,str(Path(__file__).with_name("redact.py")),
                            str(p/"tone.wav"),str(p/"preview.wav"),
                            "--words",str(p/"words.json"),"--report",str(p/"report.json")],check=True)
            report=(p/"report.json").read_text()
            self.assertNotIn("0987654321",report)
            self.assertNotIn("chín",report)
            self.assertEqual(json.loads(report)["state"],"review_required")
            with wave.open(str(p/"preview.wav"),"rb") as audio:
                audio.setpos(16000)
                self.assertEqual(audio.readframes(100),b"\0"*200)

if __name__ == "__main__":
    unittest.main(verbosity=2)

