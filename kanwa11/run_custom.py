"""閑話放題11：自作の問いを、本番と同じボットに聞く。Metaculus には投稿しない。

安全の仕掛け
- publish_to_metaculus=False で作る
- METACULUS_TOKEN を渡さない（環境から消す）
- 投稿の関数を、呼ばれたら止まる形に置き換える
"""
import asyncio
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

BOT_DIR = Path(sys.argv[1]).resolve()
QUESTIONS = Path(sys.argv[2]).resolve()
OUT = Path(sys.argv[3]).resolve()
FAKE = "--fake" in sys.argv

sys.path.insert(0, str(BOT_DIR))
import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *a, **k: False
os.environ.pop("METACULUS_TOKEN", None)

import main as bot_main  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    GeneralLlm,
    MetaculusClient,
    NumericQuestion,
)

os.environ.pop("METACULUS_TOKEN", None)


def _refuse(*args, **kwargs):
    raise RuntimeError("Metaculus への投稿は禁止")


for _name in dir(MetaculusClient):
    if "post_" in _name and callable(getattr(MetaculusClient, _name)):
        if _name.lstrip("_").startswith("post_"):
            setattr(MetaculusClient, _name, _refuse)
            setattr(bot_main.PublishTrackingMetaculusClient, _name, _refuse)

JST = timezone(timedelta(hours=9))


def build(q):
    common = dict(
        question_text=q["question"],
        background_info=q["background"],
        resolution_criteria=q["resolution"],
        fine_print=q.get("fine_print", ""),
        page_url=f"custom:{q['id']}",
    )
    if q["type"] == "binary":
        return BinaryQuestion(**common)
    return NumericQuestion(
        **common,
        lower_bound=q["lower"],
        upper_bound=q["upper"],
        open_lower_bound=q.get("open_lower", True),
        open_upper_bound=q.get("open_upper", True),
        unit_of_measure=q["unit"],
        zero_point=None,
    )


calls = []
_orig = GeneralLlm.invoke


async def recorded(self, prompt, *a, **k):
    started = datetime.now(JST).isoformat(timespec="seconds")
    if FAKE:
        if "research assistant to a superforecaster" in str(prompt):
            text = "LATEST VALUE: 100 (test)\nfake research"
        elif "Percentile 10" in str(prompt) and "professional forecaster" in str(prompt):
            text = "\n".join(
                f"Percentile {p}: {v}"
                for p, v in [(10, 5000), (20, 5200), (40, 5400), (60, 5600), (80, 5900), (90, 6200)]
            )
        elif "professional forecaster" in str(prompt):
            text = "Probability: 37%"
        elif "Probability: 37%" in str(prompt):
            text = '{"prediction_in_decimal": 0.37}'
        else:
            text = json.dumps(
                [
                    {"percentile": p, "value": v}
                    for p, v in [(0.1, 5000), (0.2, 5200), (0.4, 5400), (0.6, 5600), (0.8, 5900), (0.9, 6200)]
                ]
            )
    else:
        text = await _orig(self, prompt, *a, **k)
    calls.append({"at": started, "model": self.model, "prompt": str(prompt), "answer": text})
    return text


GeneralLlm.invoke = recorded


async def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    failed = 0
    for q in questions:
        target = OUT / f"{q['id']}.json"
        if target.exists():
            print("skip (記録あり)", q["id"])
            continue
        calls.clear()
        bot = bot_main.make_bot(publish_to_metaculus=False)
        bot.skip_previously_forecasted_questions = False
        started = datetime.now(JST).isoformat(timespec="seconds")
        report = (await bot.forecast_questions([build(q)], return_exceptions=True))[0]
        record = {"question": q, "started_jst": started, "finished_jst": datetime.now(JST).isoformat(timespec="seconds"), "calls": list(calls)}
        if isinstance(report, BaseException):
            failed += 1
            record["error"] = f"{type(report).__name__}: {report}"
            print("FAILED", q["id"], record["error"][:300])
            target = OUT / f"{q['id']}.failed-{datetime.now(JST):%H%M%S}.json"
        else:
            p = report.prediction
            record["prediction"] = p if isinstance(p, (int, float)) else [
                {"percentile": x.percentile, "value": x.value} for x in p.declared_percentiles
            ]
            record["explanation"] = report.explanation
            record["price_estimate"] = report.price_estimate
            print("OK", q["id"], record["prediction"], report.price_estimate)
        body = json.dumps(record, ensure_ascii=False, indent=1)
        target.write_text(body, encoding="utf-8")
        print("  sha256", hashlib.sha256(body.encode()).hexdigest())
    sys.exit(1 if failed else 0)


asyncio.run(main())
