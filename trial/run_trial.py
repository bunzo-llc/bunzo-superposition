"""
Trial: would Claude Opus 5.6 have forecast better than Opus 5.5 did?

Replays already-resolved questions with the research, date and prompt of the day,
and compares the result with the forecast the bot really posted. It never posts to
Metaculus: every request that is not a GET to metaculus.com is refused.

Modes (TRIAL_MODE):
  prepare  no model is called. Rebuilds every prompt, rechecks the 5.5 scores.
  smoke    5 questions through the bot's own LLM wrapper (litellm). Costs money.
  run      all questions through the Message Batches API. Costs money.

The repository and its logs are public, so only numbers are printed, never the
question text, the research or the reasoning.
"""

from __future__ import annotations

import asyncio
import collections
import importlib.util
import json
import logging
import math
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NEW_MODEL, OLD_MODEL = "claude-opus-5-6", "claude-opus-5-5"
MAX_TOKENS = 16000  # the same as main.make_anthropic_llms
FORECASTERS = 3
REQUIRED = 2  # the bot needs at least half of its 3 forecasts
INPUT_PRICE, OUTPUT_PRICE = 4e-6, 20e-6  # USD per token, the same for both models
BATCH_DISCOUNT = 0.5
FIRST_CHUNK, CHUNK = 40, 90  # questions per batch
LOG_LINE = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ")
NEXT_RECORD = r"(?=\n20\d\d-\d\d-\d\d \d\d:\d\d:\d\d,\d+ - |\Z)"


def block_writes_to_metaculus() -> None:
    real_request = requests.Session.request

    def guarded(self, method, url, *args, **kwargs):
        if "metaculus.com" in str(url) and str(method).upper() != "GET":
            raise RuntimeError(f"The trial must not write to Metaculus: {method}")
        return real_request(self, method, url, *args, **kwargs)

    requests.Session.request = guarded


class FrozenDatetime(datetime):
    """`datetime` for main.py, whose prompts say "Today is ...". Set `moment` first."""

    moment = datetime(2026, 11, 1, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.moment.astimezone(tz) if tz else cls.moment.replace(tzinfo=None)


def load_bot(sha: str):
    """The bot exactly as main.py was at `sha`, with "today" under our control."""
    source = subprocess.run(
        ["git", "show", f"{sha}:main.py"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    path = ROOT / "trial" / f"_main_{sha[:7]}.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    module.datetime = FrozenDatetime
    return module.make_bot(publish_to_metaculus=False)


class PromptCaptured(Exception):
    pass


class StubLlm:
    """Stands in for the forecaster: hands back a saved answer, or grabs the prompt."""

    def __init__(self, answer: str | None = None) -> None:
        self.answer, self.prompt = answer, None

    async def invoke(self, prompt: str) -> str:
        self.prompt = prompt
        if self.answer is None:
            raise PromptCaptured
        return self.answer


async def run_forecaster(bot, question, research: str, llm):
    from forecasting_tools import (
        BinaryQuestion,
        DateQuestion,
        MultipleChoiceQuestion,
        NumericQuestion,
    )

    # A per-call view of the bot, so questions running side by side keep their own answer.
    view = object.__new__(type(bot))
    view.__dict__.update(bot.__dict__)
    view.get_llm = lambda purpose="default", kind=None: (
        llm if purpose == "default" else bot.get_llm(purpose, kind)
    )
    for question_type, method in (
        (BinaryQuestion, view._run_forecast_on_binary),
        (MultipleChoiceQuestion, view._run_forecast_on_multiple_choice),
        (NumericQuestion, view._run_forecast_on_numeric),
        (DateQuestion, view._run_forecast_on_date),
    ):
        if isinstance(question, question_type):
            return (await method(question, research)).prediction_value
    raise ValueError(f"Unexpected question type {type(question)}")


##################################### SCORES #####################################


def probability_of_outcome(question_json: dict, values: list[float]) -> float:
    """
    What a forecast gave to the outcome. `values` is in Metaculus' own layout:
    [no, yes], one probability per option, or the CDF over the question's grid.
    """
    resolution = str(question_json["resolution"])
    if question_json["type"] == "binary":
        return values[1] if resolution.lower() == "yes" else values[0]
    if question_json["type"] == "multiple_choice":
        options = question_json["options"]
        if len(values) != len(options):
            options = question_json["all_options_ever"]
        return values[options.index(resolution)]
    if resolution == "above_upper_bound":
        return 1 - values[-1]
    if resolution == "below_lower_bound":
        return values[0]
    scaling = question_json["scaling"]
    low, high, zero = scaling["range_min"], scaling["range_max"], scaling["zero_point"]
    try:
        x = float(resolution)
    except ValueError:
        x = datetime.fromisoformat(resolution.replace("Z", "+00:00")).timestamp()
    if zero is None:
        location = (x - low) / (high - low)
    else:
        location = math.log((x - zero) / (low - zero)) / math.log(
            (high - zero) / (low - zero)
        )
    steps = len(values) - 1
    index = min(max(math.ceil(location * steps - 1e-9), 1), steps)
    return values[index] - values[index - 1]


def log_score(question_json: dict, values: list[float]) -> float:
    """
    The part of the peer score that depends on our own forecast. The other forecasters'
    part is the same for both models, so a difference of two of these is a difference
    in peer score.
    """
    weight = 100 if question_json["type"] in ("binary", "multiple_choice") else 50
    return weight * math.log(probability_of_outcome(question_json, values))


def baseline_score(question_json: dict, values: list[float]) -> float:
    p = probability_of_outcome(question_json, values)
    if question_json["type"] == "binary":
        return 100 * math.log(p / 0.5) / math.log(2)
    if question_json["type"] == "multiple_choice":
        n = len(question_json["options"])
        return 100 * math.log(p * n) / math.log(n)
    if question_json["resolution"] in ("above_upper_bound", "below_lower_bound"):
        reference = 0.05
    else:
        open_bounds = (
            question_json["open_lower_bound"] + question_json["open_upper_bound"]
        )
        reference = (1 - 0.05 * open_bounds) / (len(values) - 1)
    return 50 * math.log(p / reference)


def as_metaculus_values(question_json: dict, prediction) -> list[float]:
    if question_json["type"] == "binary":
        return [1 - prediction, prediction]
    if question_json["type"] == "multiple_choice":
        by_name = {o.option_name: o.probability for o in prediction.predicted_options}
        return [by_name[name] for name in question_json["options"]]
    return [point.percentile for point in prediction.get_cdf()]


##################################### MATERIALS #####################################


def fetch_research(item: dict) -> str:
    """The research the bot had on the day, from the public log of that run."""
    api = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions"
    headers = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"}
    for attempt in range(4):
        try:
            jobs = requests.get(
                f"{api}/runs/{item['run_id']}/jobs", headers=headers, timeout=60
            )
            jobs.raise_for_status()
            log = requests.get(
                f"{api}/jobs/{jobs.json()['jobs'][0]['id']}/logs",
                headers=headers,
                timeout=60,
            )
            log.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    return research_from_log(log.content.decode("utf-8-sig"), item["post_id"])


def research_from_log(log: str, post_id: int) -> str:
    text = "\n".join(LOG_LINE.sub("", line) for line in log.split("\n"))
    found = re.findall(
        rf"Found Research for URL https://www\.metaculus\.com/questions/{post_id}\b\S*:\n"
        rf"(.*?){NEXT_RECORD}",
        text,
        re.S,
    )
    if len(found) != 1:
        raise ValueError(f"{post_id}: found {len(found)} research texts in the log")
    return found[0]


def later_edit_hints(question_json: dict, forecast_at: datetime) -> list[str]:
    """Dates after the forecast that sit next to words like "resolved" in the text."""
    text = " ".join(
        question_json.get(key) or ""
        for key in ("title", "description", "resolution_criteria", "fine_print")
    )
    hints = re.findall(
        r"(?i)(?:\[?edit(?:ed)?\b|\bupdated? (?:on|as of)|\bresolved (?:as|to|on)\b|"
        r"\bthis question (?:has )?(?:been )?(?:resolved|annulled))[^.\n]{0,60}",
        text,
    )
    return hints


def load_cases(bots: dict) -> tuple[list[dict], collections.Counter]:
    from forecasting_tools import MetaculusClient

    manifest = json.loads((ROOT / "trial" / "manifest.json").read_text())
    if os.environ.get("TRIAL_MODE") == "smoke":
        manifest = [item for item in manifest if item["smoke"]]
    with ThreadPoolExecutor(6) as pool:
        research = list(pool.map(fetch_research, manifest))
    client = MetaculusClient()
    cases, skipped = [], collections.Counter()
    for item, text in zip(manifest, research):
        question = client.get_question_by_post_id(item["post_id"])
        case = make_case(item, text, question, skipped)
        if case:
            FrozenDatetime.moment = case["forecast_at"]
            stub = StubLlm()
            try:
                asyncio.run(run_forecaster(bots[item["sha"]], question, text, stub))
            except PromptCaptured:
                pass
            case["prompt"] = stub.prompt
            cases.append(case)
    return cases, skipped


def make_case(item, research, question, skipped) -> dict | None:
    question_json = question.api_json["question"]
    if question_json.get("resolution") in (None, "annulled", "ambiguous"):
        skipped["annulled or without an answer"] += 1
        return None
    latest = (question_json.get("my_forecasts") or {}).get("latest")
    if not latest or not latest.get("forecast_values"):
        skipped["no posted 5.5 forecast"] += 1
        return None
    forecast_at = datetime.fromisoformat(item["forecast_at"]).replace(
        tzinfo=timezone.utc
    )
    return {
        **item,
        "forecast_at": forecast_at,
        "research": research,
        "question": question,
        "json": question_json,
        "posted": latest["forecast_values"],
        "hints": later_edit_hints(question_json, forecast_at),
    }


def report_preparation(cases: list[dict], skipped: collections.Counter) -> None:
    print(f"PREPARED {len(cases)} questions, skipped {dict(skipped)}")
    print("TYPES", dict(collections.Counter(c["json"]["type"] for c in cases)))
    print("CONTROL", sum(c["control"] for c in cases), "SMOKE", sum(c["smoke"] for c in cases))
    checked, off = 0, []
    for c in cases:
        scores = (c["json"].get("my_forecasts") or {}).get("score_data") or {}
        official = scores.get("spot_baseline_score")
        if official is None:
            continue
        checked += 1
        ours = baseline_score(c["json"], c["posted"])
        if abs(ours - official) > 0.5:
            off.append((c["post_id"], round(ours, 1), round(official, 1)))
    print(f"SCORE_CHECK {checked} compared with Metaculus, {len(off)} differ: {off}")
    wrong_date = [
        c["post_id"]
        for c in cases
        if f"Today is {c['forecast_at']:%Y-%m-%d}" not in c["prompt"]
    ]
    print(f"WRONG_DATE {wrong_date}")
    empty = [c["post_id"] for c in cases if not (c["json"].get("resolution_criteria"))]
    print(f"EMPTY_CRITERIA {empty}")
    print(f"PROMPT_CHARS total {sum(len(c['prompt']) for c in cases)}")
    for c in cases:
        if c["hints"]:
            print("CHECK_TEXT", c["post_id"], [h[:70] for h in c["hints"]][:4])


##################################### MODEL CALLS #####################################


def run_batches(cases: list[dict], cap: float, batch_ids: list[str]) -> dict:
    """
    {(model, post_id, n): answer}. Sends the questions in chunks and stops before a chunk
    that could take the total over `cap`, judging by the dearest chunk so far.
    """
    import anthropic

    client = anthropic.Anthropic()
    answers: dict = {}
    spent = 0.0

    def collect(batch_id: str) -> float:
        while client.messages.batches.retrieve(batch_id).processing_status != "ended":
            time.sleep(60)
        cost = 0.0
        for entry in client.messages.batches.results(batch_id):
            arm, post_id, n = entry.custom_id.split("_")
            key = (NEW_MODEL if arm == "new" else OLD_MODEL, int(post_id), int(n))
            if entry.result.type != "succeeded":
                print("BATCH_ITEM", entry.custom_id, entry.result.type)
                continue
            message = entry.result.message
            details = getattr(message, "stop_details", None)
            answers[key] = {
                "text": "".join(b.text for b in message.content if b.type == "text"),
                "stop": message.stop_reason,
                "category": getattr(details, "category", None),
                "input": message.usage.input_tokens,
                "output": message.usage.output_tokens,
            }
            cost += BATCH_DISCOUNT * price(answers[key])
        return cost

    for batch_id in batch_ids:
        spent += collect(batch_id)
        print(f"BATCH {batch_id} read back, total so far ${spent:.2f}")

    # The control questions go first: they carry both models.
    ordered = sorted(cases, key=lambda c: not c["control"])
    chunks = [ordered[:FIRST_CHUNK]] + [
        ordered[i : i + CHUNK] for i in range(FIRST_CHUNK, len(ordered), CHUNK)
    ]
    dearest = 0.075  # USD per request at batch price; replaced by what we measure
    for number, chunk in enumerate(chunks):
        wanted = [
            (arm, model, case, n)
            for case in chunk
            for arm, model in (("new", NEW_MODEL), ("old", OLD_MODEL))
            if arm == "new" or case["control"]
            for n in range(FORECASTERS)
            if (model, case["post_id"], n) not in answers
        ]
        if not wanted:
            continue
        if spent + len(wanted) * dearest > cap:
            print(f"STOPPED before chunk {number}: ${spent:.2f} spent, cap ${cap:.2f}")
            break
        batch = client.messages.batches.create(
            requests=[
                {
                    "custom_id": f"{arm}_{case['post_id']}_{n}",
                    "params": {
                        "model": model,
                        "max_tokens": MAX_TOKENS,
                        "messages": [{"role": "user", "content": case["prompt"]}],
                    },
                }
                for arm, model, case, n in wanted
            ]
        )
        print(f"BATCH {batch.id} sent, {len(wanted)} requests", flush=True)
        cost = collect(batch.id)
        spent += cost
        dearest = 1.3 * cost / len(wanted) if cost else dearest
        print(f"BATCH {batch.id} done ${cost:.2f}, total ${spent:.2f}", flush=True)
    print(f"SPENT ${spent:.2f} on forecasts (the parser's Haiku calls are extra)")
    return answers


def price(answer: dict) -> float:
    return answer["input"] * INPUT_PRICE + answer["output"] * OUTPUT_PRICE


async def rebuild_forecast(bot, case: dict, answers: list[dict]) -> list[float] | None:
    """The forecast the bot would have posted from these answers, or None."""
    predictions = []
    for answer in answers:
        if answer["stop"] != "end_turn" or not answer["text"]:
            continue
        try:
            predictions.append(
                await run_forecaster(
                    bot, case["question"], case["research"], StubLlm(answer["text"])
                )
            )
        except Exception as error:
            print("PARSE_FAILED", case["post_id"], type(error).__name__, str(error)[:55])
    if len(predictions) < REQUIRED:
        return None
    combined = await bot._aggregate_predictions(predictions, case["question"])
    return as_metaculus_values(case["json"], combined)


async def score_model(bots, cases, answers, model) -> dict:
    gate = asyncio.Semaphore(6)

    async def one(case):
        mine = [answers.get((model, case["post_id"], n)) for n in range(FORECASTERS)]
        if any(a is None for a in mine):
            return None  # not sent, or lost by the Batches API: not the model's fault
        async with gate:
            try:
                values = await rebuild_forecast(bots[case["sha"]], case, mine)
            except Exception as error:
                print("AGGREGATE_FAILED", case["post_id"], type(error).__name__, str(error)[:55])
                values = None
        old = log_score(case["json"], case["posted"])
        return {
            "case": case,
            "diff": None if values is None else log_score(case["json"], values) - old,
            "cost": sum(price(a) for a in mine),
            "refused": [a["category"] or "none" for a in mine if a["stop"] == "refusal"],
            "stops": [a["stop"] for a in mine],
            "output": sum(a["output"] for a in mine),
        }

    results = await asyncio.gather(*(one(c) for c in cases))
    return {r["case"]["post_id"]: r for r in results if r}


##################################### SUMMARY #####################################


def interval(diffs: list[float]) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(
        sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(5000)
    )
    return means[250], means[4749]


def summarise(label: str, results: list[dict]) -> None:
    diffs = [r["diff"] for r in results if r["diff"] is not None]
    if len(diffs) < 2:
        print(f"RESULT {label}: too few questions ({len(diffs)})")
        return
    low, high = interval(diffs)
    without_best = (sum(diffs) - max(diffs)) / (len(diffs) - 1)
    print(
        f"RESULT {label}: n={len(diffs)} mean={sum(diffs) / len(diffs):+.2f} "
        f"90%=[{low:+.2f}, {high:+.2f}] without_best={without_best:+.2f}"
    )


def report(new: dict, old: dict) -> None:
    for name, results in (("5.6", new), ("5.5-again", old)):
        for post_id, r in sorted(results.items()):
            diff = "none" if r["diff"] is None else f"{r['diff']:+.1f}"
            print(
                f"Q {name} {post_id} {r['case']['json']['type']} diff={diff} "
                f"cost={r['cost']:.4f} stops={','.join(r['stops'])}"
            )
        everything = list(results.values())
        if not everything:
            continue
        summarise(f"{name} minus posted 5.5, all", everything)
        for kind in ("binary", "multiple_choice", "numeric", "discrete"):
            summarise(
                f"{name}, {kind}",
                [r for r in everything if r["case"]["json"]["type"] == kind],
            )
        cutoff = datetime(2026, 11, 15, tzinfo=timezone.utc)
        summarise(
            f"{name}, forecast from Nov 15",
            [r for r in everything if r["case"]["forecast_at"] >= cutoff],
        )
        refused = [r for r in everything if r["refused"]]
        print(
            f"REFUSED {name}: {len(refused)} questions with a refusal, "
            f"{sum(r['diff'] is None for r in everything)} questions without a forecast, "
            f"categories {dict(collections.Counter(c for r in refused for c in r['refused']))}"
        )
        print(
            f"COST {name}: ${sum(r['cost'] for r in everything) / len(everything):.4f} "
            f"per question at normal prices, {len(everything)} questions"
        )
    both = [p for p in old if p in new]
    if both:
        ratio = sum(new[p]["cost"] for p in both) / sum(old[p]["cost"] for p in both)
        for kind in ("", "multiple_choice"):
            paired = [
                {"diff": new[p]["diff"] - old[p]["diff"]}
                for p in both
                if kind in ("", new[p]["case"]["json"]["type"])
                and None not in (new[p]["diff"], old[p]["diff"])
            ]
            summarise(f"5.6 minus 5.5-again, same day same text, {kind or 'all'}", paired)
        print(f"COST_RATIO 5.6 / 5.5 on the same {len(both)} questions: {ratio:.2f}")


async def smoke(bots: dict, cases: list[dict]) -> None:
    from forecasting_tools import GeneralLlm, MonetaryCostManager

    with MonetaryCostManager(5) as cost:
        for case in cases:
            llm = GeneralLlm(
                model=f"anthropic/{NEW_MODEL}",
                max_tokens=MAX_TOKENS,
                timeout=300,
                allowed_tries=2,
            )
            outcomes = await asyncio.gather(
                *(
                    run_forecaster(bots[case["sha"]], case["question"], case["research"], llm)
                    for _ in range(FORECASTERS)
                ),
                return_exceptions=True,
            )
            good = [o for o in outcomes if not isinstance(o, BaseException)]
            errors = [type(o).__name__ for o in outcomes if isinstance(o, BaseException)]
            print("SMOKE", case["post_id"], case["json"]["type"], f"ok={len(good)}", errors)
        print(f"SMOKE_COST ${cost.current_usage:.4f}")


def main() -> None:
    mode = os.environ.get("TRIAL_MODE", "prepare")
    cap = float(os.environ.get("TRIAL_CAP_USD") or 0)
    if mode not in ("prepare", "smoke", "run"):
        sys.exit(f"Unknown mode {mode}")
    if mode != "prepare" and not 0 < cap <= 35:
        sys.exit("A paid mode needs TRIAL_CAP_USD, above 0 and at most 35")
    block_writes_to_metaculus()
    shas = {m["sha"] for m in json.loads((ROOT / "trial" / "manifest.json").read_text())}
    bots = {sha: load_bot(sha) for sha in shas}
    # The bot logs research and reasoning at INFO, and prompts on some errors.
    logging.disable(logging.CRITICAL)
    cases, skipped = load_cases(bots)
    report_preparation(cases, skipped)
    if mode == "smoke":
        asyncio.run(smoke(bots, cases))
    elif mode == "run":
        ids = os.environ.get("TRIAL_BATCH_IDS", "").split()
        extra = os.environ.get("TRIAL_CONTROL_TYPES", "").split()
        for case in cases:
            case["control"] = case["control"] or case["json"]["type"] in extra
        answers = run_batches(cases, cap, ids)
        new = asyncio.run(score_model(bots, cases, answers, NEW_MODEL))
        old = asyncio.run(
            score_model(bots, [c for c in cases if c["control"]], answers, OLD_MODEL)
        )
        report(new, old)


if __name__ == "__main__":
    main()
