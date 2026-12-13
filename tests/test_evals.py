import json
import subprocess
import sys
import wave
from pathlib import Path

import run_task_eval
from conftest import tone
from voice_agent.agent import Agent
from voice_agent.baseline import RuleBasedLLM
from voice_agent.llm import ScriptedLLM, TextDelta

ROOT = Path(__file__).resolve().parents[1]


def test_scenarios_are_consistent(menu):
    subprocess.run([sys.executable, str(ROOT / "eval" / "make_scenarios.py")], check=True, capture_output=True)
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))
    assert len(scenarios) == 50
    assert len({s["id"] for s in scenarios}) == 50
    for s in scenarios:
        for item_id, size, qty in s["expect"]["items"]:
            item = menu.get(item_id)
            assert item and menu.is_available(item_id) and qty >= 1
            assert (size is None) == (not item.sizes), s["id"]


def test_spoken_prices():
    assert run_task_eval.spoken_prices("That's rupees 240 and ₹1,040 total, 60 rupees each") == [240, 1040, 60]


def test_run_scenario_flags_hallucinated_price(menu):
    agent = Agent(ScriptedLLM(lambda m: [TextDelta("Butter naan is rupees 999.")]), menu)
    sc = {"id": "x", "lang": "en", "category": "browse", "turns": ["price of naan?"],
          "expect": {"items": [], "mode": None, "confirmed": False}}
    r = run_task_eval.run_scenario(agent, sc)
    assert r["ungrounded_prices"] == [999]


def test_baseline_passes_simple_scenarios(menu):
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))
    agent = Agent(RuleBasedLLM(menu), menu)
    results = [run_task_eval.run_scenario(agent, s) for s in scenarios if s["id"] in ("en01", "hi01", "hi03")]
    assert all(r["success"] for r in results)
    md = run_task_eval.report(results, "t")
    assert "**100% (3/3)**" in md


def test_wer_eval_helpers(menu):
    import run_wer_eval
    p = RuleBasedLLM(menu)
    assert run_wer_eval.order_slots(p, "do butter naan aur ek dal makhani") == \
        run_wer_eval.order_slots(p, "दो बटर नान और एक दाल मखनी")
    assert run_wer_eval.is_devanagari("दो बटर नान") and not run_wer_eval.is_devanagari("do butter naan")


def test_wer_eval_reads_wav(tmp_path):
    import run_wer_eval
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(tone(100))
    assert len(run_wer_eval.read_wav(path)) == 3200


def test_latency_helpers():
    import run_latency_eval
    pcm = tone(100, rate=22_050)
    assert abs(len(run_latency_eval.to_16k(22_050, pcm)) - 3200) <= 4
    assert run_latency_eval.pctl([1, 2, 3, 4, 100], 50) == 3
