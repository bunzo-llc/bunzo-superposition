"""
Dry run for the numeric-question fixes. Branch only: delete before merging to main.

Nothing here posts to Metaculus. Every Metaculus call is a read, and the client
below raises if anything tries to post a prediction or a comment.

Three parts:
  A. Replay: the research the bot actually posted for each question is fed to the
     forecaster, once with the old prompts (main_before.py = main.py on origin/main)
     and once with the new ones. "Today" is set to the day of the original run, so
     no information from after that day reaches the forecaster.
  B. Re-research: the researcher runs today with the old and the new prompt, to see
     whether it writes the LATEST VALUE line and goes to the publisher's page.
     The questions have resolved, so the research may contain the answer: no
     forecasts are made from it.
  C. Back-test on every resolved numeric/discrete question the bot forecast: the
     tail settings are applied to the forecast that was actually posted, and the
     log score at the resolved value is compared. No LLM calls.

Output: dry_run_report.md (also printed) and dry_run_details.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import re
import sys
from datetime import datetime, timezone

import numpy as np

import main as after
import main_before as before
from forecasting_tools import (
    ApiFilter,
    MetaculusClient,
    NumericDistribution,
    NumericQuestion,
    Percentile,
)
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)
from forecasting_tools.data_models.numeric_report import NumericReport
from metaculus_bot_review.client import ReviewClient
from metaculus_bot_review.report_parsing import split_sections

logger = logging.getLogger("dry_run")

POST_IDS = [46142, 46139, 46405, 46424]
FORECASTS_PER_VERSION = 3

# Tail settings compared everywhere: (label, stretch, uniform_weight)
VARIANTS = [
    ("none", 1.0, 0.0),
    ("C mix 5%", 1.0, 0.05),
    ("C mix 10%", 1.0, 0.10),
    ("B stretch 1.3", 1.3, 0.0),
    ("B 1.3 + C 5%", 1.3, 0.05),
]


############################## no posting, ever ##############################


class ReadOnlyError(RuntimeError):
    pass


def _refuse(*args, **kwargs):
    raise ReadOnlyError("dry run: posting to Metaculus is disabled")


class ReadOnlyReviewClient(ReviewClient):
    post_question_comment = _refuse
    _post_question_prediction = _refuse
    post_binary_question_prediction = _refuse
    post_numeric_question_prediction = _refuse
    post_multiple_choice_question_prediction = _refuse
    post_question_link = _refuse


def block_metaculus_writes() -> None:
    """Second lock: any POST/PUT/PATCH/DELETE to metaculus.com raises before it is sent."""
    import requests

    def guard(method_name, original):
        def wrapper(*args, **kwargs):
            url = str(kwargs.get("url") or (args[0] if args else ""))
            if "metaculus.com" in url:
                raise ReadOnlyError(f"dry run: {method_name} to {url} is disabled")
            return original(*args, **kwargs)

        return wrapper

    for name in ("post", "put", "patch", "delete"):
        setattr(requests, name, guard(name, getattr(requests, name)))
    original_request = requests.Session.request

    def session_request(self, method, url, *args, **kwargs):
        if method.upper() != "GET" and "metaculus.com" in str(url):
            raise ReadOnlyError(f"dry run: {method} to {url} is disabled")
        return original_request(self, method, url, *args, **kwargs)

    requests.Session.request = session_request


def make_dry_bot(module, stretch: float | None = None, weight: float | None = None):
    bot = module.FallTemplateBot2026(
        metaculus_client=ReadOnlyReviewClient(),
        research_reports_per_question=1,
        predictions_per_research_report=FORECASTS_PER_VERSION,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        enable_summarize_research=False,
        extra_metadata_in_explanation=False,
        llms=module.make_anthropic_llms(),
    )
    if stretch is not None:
        bot._numeric_tail_stretch = stretch
    if weight is not None:
        bot._numeric_uniform_weight = weight
    return bot


############################## "today" override ##############################


def freeze_today(day: datetime | None) -> None:
    """Make datetime.now() in both bot modules return `day` (None = real time)."""

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            if day is None:
                return datetime.now(tz)
            return day if tz is None else day.astimezone(tz)

    for module in (after, before):
        module.datetime = Frozen if day is not None else datetime


############################## reading a forecast ##############################


def question_json(question) -> dict:
    api = question.api_json
    if api.get("question") and api["question"].get("id") == question.id_of_question:
        return api["question"]
    for sub in (api.get("group_of_questions") or {}).get("questions", []):
        if sub.get("id") == question.id_of_question:
            return sub
    return api.get("question") or {}


def location_of(question, value: float) -> float:
    lo, hi, zp = question.lower_bound, question.upper_bound, question.zero_point
    if zp is not None:
        ratio = (hi - zp) / (lo - zp)
        return math.log((value - lo) * (ratio - 1) + (hi - lo)) / math.log(ratio) - (
            math.log(hi - lo) / math.log(ratio)
        )
    return (value - lo) / (hi - lo)


def value_at(question, location: float) -> float:
    lo, hi, zp = question.lower_bound, question.upper_bound, question.zero_point
    if zp is not None:
        ratio = (hi - zp) / (lo - zp)
        return lo + (hi - lo) * (ratio**location - 1) / (ratio - 1)
    return lo + (hi - lo) * location


def resolution_location(question, resolution: str | None) -> float | None:
    if resolution is None:
        return None
    if resolution == "below_lower_bound":
        return -1.0
    if resolution == "above_upper_bound":
        return 2.0
    try:
        return location_of(question, float(resolution))
    except ValueError:
        return None


def summarize(cdf: list[float], question, resolution_loc: float | None) -> dict:
    """Median, 25-75 and 10-90 ranges, where the answer fell, and its log score."""
    n = len(cdf)
    locs = np.linspace(0, 1, n)
    heights = np.array(cdf)

    def quantile(q: float) -> float:
        return value_at(question, float(np.interp(q, heights, locs)))

    out = {
        "median": quantile(0.5),
        "p25": quantile(0.25),
        "p75": quantile(0.75),
        "p10": quantile(0.10),
        "p90": quantile(0.90),
    }
    if resolution_loc is not None:
        pmf = np.diff(np.concatenate([[0.0], heights, [1.0]]))
        if resolution_loc < 0:
            bucket, position = 0, 0.0
        elif resolution_loc > 1:
            bucket, position = n, 1.0
        else:
            bucket = min(n - 1, int(resolution_loc * (n - 1)) + 1)
            position = float(np.interp(resolution_loc, locs, heights))
        out["answer_position"] = position
        # ln of the probability on the answer's bucket, relative to a flat forecast
        out["log_score"] = float(math.log(max(pmf[bucket], 1e-12) * (n - 1)))
    return out


def posted_cdf(qjson: dict) -> list[float] | None:
    latest = (qjson.get("my_forecasts") or {}).get("latest") or {}
    return latest.get("forecast_values")


def cdf_of(distribution: NumericDistribution) -> list[float]:
    return [p.percentile for p in distribution.get_cdf()]


def variant_from_posted(cdf: list[float], question, stretch: float, weight: float):
    """Apply a tail setting to an already-posted CDF (part C)."""
    n = len(cdf)
    points = [
        Percentile(value=value_at(question, i / (n - 1)), percentile=h)
        for i, h in enumerate(cdf)
    ]
    if stretch == 1.0:
        # Exact: mix straight into the posted CDF.
        dist = NumericDistribution.from_question(points, question)
        return after.widen_numeric_forecast(
            [Percentile(value=p.value, percentile=p.percentile) for p in dist.get_cdf()],
            question,
            1.0,
            weight,
        )
    # Stretch needs stated percentiles: read 10/20/40/60/80/90 off the posted CDF.
    dist = NumericDistribution.from_question(points, question)
    six = dist.get_percentiles_at_target_heights()
    return after.widen_numeric_forecast(six, question, stretch, weight)


############################## part A: replay ##############################


def posted_research(client: ReviewClient, question, scoring_time) -> tuple[str, datetime]:
    user_id = client.get_current_user_id()
    comments = [
        c
        for private in (True, False)
        for c in client.get_own_comments(
            post_id=question.id_of_post, is_private=private, user_id=user_id
        )
    ]
    if not comments:
        raise RuntimeError(f"no bot comment on post {question.id_of_post}")
    if scoring_time is not None:
        standing = [c for c in comments if c.created_at <= scoring_time]
        comments = standing or comments
    comment = max(comments, key=lambda c: c.created_at)
    text = client.get_comment(comment.id).text if comment.is_text_archived else comment.text
    research = split_sections(text).get("research", "")
    research = re.sub(r"^#+ *Research\s*\n", "", research, count=1)
    return research, comment.created_at


async def forecasts(bot, question, research: str) -> list:
    results = await asyncio.gather(
        *[
            bot._run_forecast_on_numeric(question, research)
            for _ in range(FORECASTS_PER_VERSION)
        ],
        return_exceptions=True,
    )
    good = [r for r in results if not isinstance(r, BaseException)]
    for r in results:
        if isinstance(r, BaseException):
            logger.warning(f"forecast failed: {type(r).__name__}: {r}")
    return good


async def aggregate(dists: list[NumericDistribution], question) -> NumericDistribution:
    return await NumericReport.aggregate_predictions(dists, question)


async def part_a(client: ReviewClient, questions: list) -> list[dict]:
    old_bot = make_dry_bot(before)
    new_bot = make_dry_bot(after, stretch=1.0, weight=0.0)  # raw; variants applied below
    rows = []
    for question in questions:
        qjson = question_json(question)
        scoring_time = qjson.get("spot_scoring_time")
        if isinstance(scoring_time, str):
            scoring_time = datetime.fromisoformat(scoring_time.replace("Z", "+00:00"))
        research, run_time = posted_research(client, question, scoring_time)
        res_loc = resolution_location(question, qjson.get("resolution"))
        row = {
            "post_id": question.id_of_post,
            "title": question.question_text,
            "type": qjson.get("type"),
            "resolution": qjson.get("resolution"),
            "original_run": run_time.isoformat(),
            "research_has_latest_value_line": "LATEST VALUE" in research,
            "results": {},
        }
        posted = posted_cdf(qjson)
        if posted:
            row["results"]["posted"] = summarize(posted, question, res_loc)

        freeze_today(run_time)
        try:
            old = await forecasts(old_bot, question, research)
            new = await forecasts(new_bot, question, research)
        finally:
            freeze_today(None)

        for version, results in (("old", old), ("new", new)):
            for r in results:
                print(
                    "RAW_FORECAST "
                    + json.dumps(
                        {
                            "post_id": question.id_of_post,
                            "version": version,
                            "percentiles": [
                                [p.percentile, p.value]
                                for p in r.prediction_value.declared_percentiles
                            ],
                        }
                    ),
                    flush=True,
                )
        if old:
            agg = await aggregate([r.prediction_value for r in old], question)
            row["results"]["old prompt"] = summarize(cdf_of(agg), question, res_loc)
        for label, stretch, weight in VARIANTS:
            if not new:
                break
            dists = [
                after.widen_numeric_forecast(
                    r.prediction_value.declared_percentiles, question, stretch, weight
                )
                for r in new
            ]
            agg = await aggregate(dists, question)
            row["results"][f"new prompt, {label}"] = summarize(
                cdf_of(agg), question, res_loc
            )
        row["new_prompt_mentions_stale"] = [
            bool(re.search(r"stale|out-of-date|NOT FOUND|widen", r.reasoning, re.I))
            for r in new
        ]
        rows.append(row)
    return rows


############################## part B: re-research ##############################


async def part_b(questions: list) -> list[dict]:
    old_bot = make_dry_bot(before)
    new_bot = make_dry_bot(after)
    rows = []
    for question in questions:
        old_text, new_text = await asyncio.gather(
            old_bot.run_research(question), new_bot.run_research(question)
        )

        def urls(text: str) -> list[str]:
            return sorted(set(re.findall(r"https?://([^/\s)\]>]+)", text)))

        resolution = question_json(question).get("resolution")
        rows.append(
            {
                "post_id": question.id_of_post,
                "resolution": resolution,
                "old_first_line": first_line(old_text),
                "new_first_line": first_line(new_text),
                "new_latest_value_line": latest_value_line(new_text),
                "old_domains": urls(old_text),
                "new_domains": urls(new_text),
                "old_official": [d for d in urls(old_text) if is_official(d)],
                "new_official": [d for d in urls(new_text) if is_official(d)],
                "new_latest_value_source_official": any(
                    is_official(d)
                    for d in re.findall(
                        r"https?://([^/\s)\]>]+)", latest_value_line(new_text)
                    )
                ),
                "old_answer_seen": answer_appears(old_text, resolution),
                "new_answer_seen": answer_appears(new_text, resolution),
                "old_text": old_text,
                "new_text": new_text,
            }
        )
    return rows


def first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else ""


def latest_value_line(text: str) -> str:
    for line in text.splitlines():
        if "LATEST VALUE" in line:
            return line.strip()
    return ""


OFFICIAL_SUFFIXES = (
    ".gov", ".mil", ".int", ".europa.eu", ".go.jp", ".gc.ca", ".gov.uk",
    ".gov.au", ".gouv.fr", ".bund.de", ".gob.mx", ".gov.cn", ".gov.in",
    ".gov.br", ".federalreserve.gov", ".bankofengland.co.uk", ".boj.or.jp",
    ".ecb.europa.eu", ".imf.org", ".worldbank.org", ".oecd.org", ".un.org",
    ".who.int", ".destatis.de", ".insee.fr", ".ons.gov.uk", ".stat.go.jp",
)


def is_official(domain: str) -> bool:
    """Rough check for a government, central-bank or international-agency site."""
    host = "." + domain.lower().split(":")[0]
    return any(host.endswith(suffix) for suffix in OFFICIAL_SUFFIXES) or bool(
        re.search(r"\.govt?\.[a-z]{2}$", host)
    )


def answer_appears(text: str, resolution: str | None) -> bool:
    """Whether the resolved value shows up in the text (hindsight leak)."""
    try:
        value = float(resolution)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    candidates = {f"{value:g}", f"{value:,.0f}", f"{value:.0f}", f"{value:,.1f}",
                  f"{value:.1f}", f"{value:,.2f}", f"{value:.2f}"}
    if value >= 1e6:
        candidates |= {f"{value / 1e6:.1f} million", f"{value / 1e6:.2f} million"}
    if value >= 1e9:
        candidates |= {f"{value / 1e9:.1f} billion", f"{value / 1e9:.2f} billion"}
    normalized = text.replace(" ", "")
    return any(
        re.search(r"(?<![\d.,])" + re.escape(c) + r"(?![\d])", normalized)
        for c in candidates
    )


############################## part C: back-test ##############################


async def part_c(client: ReviewClient) -> dict:
    api_filter = ApiFilter(
        allowed_statuses=["resolved"],
        allowed_types=["numeric", "discrete"],
        is_previously_forecasted_by_user=True,
        group_question_mode="unpack_subquestions",
    )
    listed = await client.get_questions_matching_filter(
        api_filter, num_questions=1000, error_if_question_target_missed=False
    )
    per_question = []
    fallbacks: list[dict] = []

    class FallbackRecorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            message = record.getMessage()
            if message.startswith("Could not widen"):
                fallbacks.append({"variant": current_variant[0], "message": message[:300]})

    current_variant = [""]
    recorder = FallbackRecorder()
    after.logger.addHandler(recorder)
    for listed_q in listed:
        try:
            fetched = client.get_question_by_post_id(
                listed_q.id_of_post, group_question_mode="unpack_subquestions"
            )
            candidates = fetched if isinstance(fetched, list) else [fetched]
            question = next(
                q for q in candidates if q.id_of_question == listed_q.id_of_question
            )
            if not isinstance(question, NumericQuestion):
                continue
            qjson = question_json(question)
            cdf = posted_cdf(qjson)
            res_loc = resolution_location(question, qjson.get("resolution"))
            if not cdf or res_loc is None:
                continue
            scores = {}
            six_ref = None
            for label, stretch, weight in VARIANTS:
                current_variant[0] = f"{question.id_of_post}: {label}"
                dist = variant_from_posted(cdf, question, stretch, weight)
                scores[label] = summarize(cdf_of(dist), question, res_loc)["log_score"]
            # Reference for the stretch variants: the same 6-point reading, unstretched.
            six = NumericDistribution.from_question(
                [
                    Percentile(value=value_at(question, i / (len(cdf) - 1)), percentile=h)
                    for i, h in enumerate(cdf)
                ],
                question,
            ).get_percentiles_at_target_heights()
            six_ref = summarize(
                cdf_of(after.widen_numeric_forecast(six, question, 1.0, 0.0)),
                question,
                res_loc,
            )["log_score"]
            resolution = qjson.get("resolution")
            per_question.append(
                {
                    "post_id": question.id_of_post,
                    "question_id": question.id_of_question,
                    "title": question.question_text,
                    "resolution": resolution,
                    "outside_range": res_loc < 0 or res_loc > 1,
                    "bounds": f"{'(' if question.open_lower_bound else '['}"
                    f"{question.lower_bound:g}, {question.upper_bound:g}"
                    f"{')' if question.open_upper_bound else ']'}",
                    "project": ((question.api_json.get("projects") or {}).get("default_project") or {}).get("slug"),
                    "answer_position": summarize(cdf, question, res_loc)["answer_position"],
                    "posted": summarize(cdf, question, res_loc)["log_score"],
                    "six_point_reference": six_ref,
                    **scores,
                }
            )
        except Exception as e:  # one bad question must not stop the back-test
            logger.warning(f"back-test skipped post {listed_q.id_of_post}: {e}")
    after.logger.removeHandler(recorder)
    return {"questions": per_question, "fallbacks": fallbacks}


############################## report ##############################


def fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def report(a_rows, b_rows, c, cost) -> str:
    lines = ["# Dry run: numeric-question fixes", ""]
    lines.append(f"Run at {datetime.now(timezone.utc).isoformat()} (UTC). Nothing was posted.")
    lines.append(f"LLM cost counted by litellm: ${cost:.2f} (models without a price table count as $0)")
    lines.append("")
    lines.append("## A. Replay on the posted research (no hindsight)")
    lines.append("")
    lines.append(
        "answer pos. = where the resolved value fell in the forecast (0.5 = median; "
        "under 0.25 or over 0.75 = outside the middle half). log score = ln of the "
        "probability on the answer, relative to a flat forecast (higher is better)."
    )
    for row in a_rows:
        lines += [
            "",
            f"### {row['post_id']}: {row['title']}",
            f"type {row['type']}, resolved {row['resolution']}, original run {row['original_run']}",
            "",
            "| version | median | 25%-75% | 10%-90% | answer pos. | log score |",
            "|---|---|---|---|---|---|",
        ]
        for name, s in row["results"].items():
            lines.append(
                f"| {name} | {fmt(s['median'])} | {fmt(s['p25'])} - {fmt(s['p75'])} | "
                f"{fmt(s['p10'])} - {fmt(s['p90'])} | {fmt(s.get('answer_position'))} | "
                f"{fmt(s.get('log_score'))} |"
            )
        lines.append("")
        lines.append(
            f"New-prompt rationales mentioning stale data / widening: {row['new_prompt_mentions_stale']}"
        )
    lines += [
        "",
        "## B. Re-research today: behaviour only, no scores",
        "",
        "The questions have resolved, so searches can find the answer. "
        "ANSWER SEEN marks research where the resolved value appears in the text. "
        "Official = government / central bank / international agency domain (rough check).",
        "",
        "| post | answer seen (old / new) | (a) new LATEST VALUE line | (b) official sources old | (b) official sources new | LATEST VALUE cites official |",
        "|---|---|---|---|---|---|",
    ]
    for row in b_rows:
        seen = (
            f"{'ANSWER SEEN' if row['old_answer_seen'] else 'no'} / "
            f"{'ANSWER SEEN' if row['new_answer_seen'] else 'no'}"
        )
        lines.append(
            f"| {row['post_id']} | {seen} | `{(row['new_latest_value_line'] or '(missing)')[:160]}` | "
            f"{', '.join(row['old_official']) or '-'} | {', '.join(row['new_official']) or '-'} | "
            f"{'yes' if row['new_latest_value_source_official'] else 'no'} |"
        )
    lines.append("")
    for row in b_rows:
        lines += [
            f"- {row['post_id']} all sources, old: {', '.join(row['old_domains']) or '-'}",
            f"- {row['post_id']} all sources, new: {', '.join(row['new_domains']) or '-'}",
        ]
    qs = c["questions"]
    lines += [
        "",
        "## C. Back-test on every resolved numeric/discrete question (posted forecasts)",
        "",
        f"{len(qs)} questions. Change in log score per question (positive = better). "
        "Hit = the answer fell inside the posted forecast's range; miss = outside. "
        "Shown for two ranges: 25-75 and 10-90.",
    ]
    for low, high in ((0.25, 0.75), (0.10, 0.90)):
        hits = [q for q in qs if low <= q["answer_position"] <= high]
        misses = [q for q in qs if not (low <= q["answer_position"] <= high)]
        lines += [
            "",
            f"### Range {low:.0%}-{high:.0%}: {len(hits)} hits, {len(misses)} misses",
            "",
            "| setting | hits: total change | hits: mean | misses: total change | misses: mean | all: total | all: mean |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, stretch, _ in VARIANTS[1:]:
            ref = "six_point_reference" if stretch != 1.0 else "none"
            h = [q[label] - q[ref] for q in hits]
            m = [q[label] - q[ref] for q in misses]
            a = h + m
            if not a:
                continue

            def tot(x):
                return f"{sum(x):+.3f}" if x else "-"

            def avg(x):
                return f"{np.mean(x):+.4f}" if x else "-"

            lines.append(
                f"| {label} | {tot(h)} | {avg(h)} | {tot(m)} | {avg(m)} | {tot(a)} | {avg(a)} |"
            )
    lines += [
        "",
        "### Per question",
        "",
        "| post | project | bounds | resolved | outside range | answer pos. | "
        + " | ".join(label for label, _, _ in VARIANTS[1:])
        + " |",
        "|---|---|---|---|---|---|" + "---|" * (len(VARIANTS) - 1),
    ]
    for q in sorted(qs, key=lambda q: q["answer_position"]):
        deltas = []
        for label, stretch, _ in VARIANTS[1:]:
            ref = "six_point_reference" if stretch != 1.0 else "none"
            deltas.append(f"{q[label] - q[ref]:+.3f}")
        lines.append(
            f"| {q['post_id']} | {q['project']} | {q['bounds']} | {q['resolution']} | "
            f"{'yes' if q['outside_range'] else 'no'} | {q['answer_position']:.3f} | "
            + " | ".join(deltas)
            + " |"
        )
    lines += [
        "",
        "B variants are compared with the same forecast read at 10/20/40/60/80/90 and "
        "rebuilt without stretching; C variants with the posted forecast rebuilt without mixing.",
    ]
    fallbacks = c.get("fallbacks", [])
    fallback_posts = sorted({f["variant"].split(":")[0] for f in fallbacks})
    lines += [
        "",
        f"Widening failed validation and fell back to the unwidened forecast: "
        f"{len(fallback_posts)} of {len(qs)} questions"
        + (f" ({', '.join(fallback_posts)})" if fallback_posts else "")
        + ".",
    ]
    for f in fallbacks:
        lines.append(f"- {f['variant']}")
    positions = [q["answer_position"] for q in qs]
    if positions:
        outside_mid = sum(p < 0.25 or p > 0.75 for p in positions)
        outside_80 = sum(p < 0.10 or p > 0.90 for p in positions)
        outside_90 = sum(p < 0.05 or p > 0.95 for p in positions)
        lines += [
            "",
            "Where the answers fell in the posted forecasts (a well-calibrated bot would have "
            "about 50% outside the middle half, 20% outside 10-90, 10% outside 5-95):",
            f"- outside 25-75: {outside_mid}/{len(positions)}",
            f"- outside 10-90: {outside_80}/{len(positions)}",
            f"- outside 5-95: {outside_90}/{len(positions)}",
        ]
    return "\n".join(lines) + "\n"


async def run(args) -> None:
    block_metaculus_writes()
    client = ReadOnlyReviewClient()
    questions = []
    for post_id in args.posts:
        fetched = client.get_question_by_post_id(
            post_id, group_question_mode="unpack_subquestions"
        )
        for q in fetched if isinstance(fetched, list) else [fetched]:
            if isinstance(q, NumericQuestion):
                questions.append(q)
            else:
                logger.warning(f"post {post_id} is not numeric/discrete: {type(q).__name__}")
    with MonetaryCostManager() as cost:
        a_rows = await part_a(client, questions) if "A" in args.parts else []
        b_rows = await part_b(questions) if "B" in args.parts else []
        spent = cost.current_usage
    c = await part_c(client) if "C" in args.parts else {"questions": []}
    text = report(a_rows, b_rows, c, spent)
    with open("dry_run_report.md", "w") as f:
        f.write(text)
    with open("dry_run_details.json", "w") as f:
        json.dump({"A": a_rows, "B": b_rows, "C": c}, f, indent=2, default=str)
    print(text)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--posts", type=int, nargs="*", default=POST_IDS)
    parser.add_argument("--parts", default="ABC")
    run_args = parser.parse_args()
    asyncio.run(run(run_args))
    sys.exit(0)
