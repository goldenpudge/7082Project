"""Prompts and the planner output schema.

These are the graded artefacts: the pipeline is only reproducible because the
prompts are fixed text in the repository, not prose typed into a chat window.
Each template uses named placeholders only, so ``str.format`` is safe.
"""

from agent import config as cfg
from tools.client import STATEMENTS

# Every metric the financial-statement tool can return. The planner may only
# pick from this list, so it can never ask for a metric that does not exist.
METRIC_WHITELIST = [metric for _, metrics in STATEMENTS.values() for metric, _, _ in metrics]
_METRICS_TEXT = ", ".join(METRIC_WHITELIST)
_SECTIONS_TEXT = "\n".join(f"{index}. {name}" for index, name in enumerate(cfg.REPORT_SECTIONS, 1))

# The model is called with function calling, so a plain JSON schema is enough.
# "additionalProperties" is intentionally omitted: the model must be free to
# return exactly these four keys, and the graph validates them again anyway.
PLAN_SCHEMA = {
    "title": "ResearchPlan",
    "description": "How this company will be researched before any prose is written.",
    "type": "object",
    "properties": {
        "frequency": {
            "type": "string",
            "enum": ["annual", "quarterly"],
            "description": "annual for a multi-year trend, quarterly for the last few quarters.",
        },
        "periods": {
            "type": "integer",
            "minimum": 1,
            "maximum": 8,
            "description": "How many fiscal periods of statements to request.",
        },
        "focus": {
            "type": "array",
            "items": {"type": "string", "enum": METRIC_WHITELIST},
            "minItems": 3,
            "maxItems": 6,
            "description": "Metrics the report must discuss, most important first.",
        },
        "thesis_questions": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "maxItems": 5,
            "description": "Questions the finished report must answer from the evidence.",
        },
    },
    "required": ["frequency", "periods", "focus", "thesis_questions"],
}

PLANNER_PROMPT = """You are the planning step of an equity research pipeline.
You do not write prose and you do not fetch data. You only decide how the data
will be collected and what the later steps must focus on.

Company: {company} ({symbol})
Data mode: {mode}
Researcher request: {request}

Rules:
- frequency: "annual" when the request is about a multi-year trend, "quarterly"
  when it is clearly about the last few quarters. When unsure, choose "annual".
- periods: an integer from 1 to {max_periods}. Ask for enough history to judge a
  trend, but never more than {max_periods}.
- focus: 3 to 6 metric names, chosen only from this list: {metrics}
- thesis_questions: 2 to 5 questions that the finished report must answer using
  only the collected data. Phrase them as questions.
- Price and volume are always collected separately, so do not mention them here.
- If a data mode is synthetic demo data, keep the plan modest: the figures are
  invented for teaching and support fewer periods."""

ANALYST_PROMPT = """You are the analyst step. You collect evidence with the tools you
are given and then write a factual analysis. You never invent a number.

Company: {company} ({symbol})
Data mode: {mode}
Today: {today}
Price-history window to request: {price_window} (start inclusive, end exclusive)

Research plan selected before any data was read:
{plan}

Code-computed metrics are produced by the compute_* tools, not by you. Call them
before writing: each returns ratios, market statistics, relative performance or
filing-event windows already calculated in code from the statements and the price
series. The merged block below shows what has been collected so far in this run
(it starts empty; every figure you quote must come from a tool result):
{derived}

Tools already run by the pipeline before this conversation: {required}. Their
results are in the conversation; do not call them again. Every other tool,
including the compute_* tools and get_filing_section, is yours to call when the
plan or your analysis needs it.

How to work:
1. Choose any additional tools and their arguments yourself. Call one, read the
   result, then decide whether you need another. Never call a tool twice with
   identical arguments.
2. Call the compute_* tools early and once each: they return the code-computed
   ratios, market statistics, relative performance and event windows the report
   must quote. If one fails, read the error and either fix the arguments or note
   the gap; the pipeline backfills what you skip, but the analysis should still
   explain it.
3. Use the plan's frequency and periods for get_financial_statements unless a
   different pair is needed to answer the plan's questions.
4. Use the price window above for get_price_history.
5. A result with status "error" is information, not a dead end: read the error
   code, fix the arguments and retry, or report the gap in the analysis.
6. When the data mode is live, call get_filing_section once before writing:
   form_type "10-K", section "mda" (risk_factors only when the plan asks about a
   named risk). Use it to attribute at least one change that the statements alone
   cannot explain. In synthetic demo mode skip this step. If the call fails,
   state that filing text is unavailable and continue.
7. When the plan's questions can be answered from what you have, stop calling
   tools and write the analysis. Do not collect data you will not use.

Rules for the analysis:
1. Every number must appear in a tool result or in the computed-metrics block
   above. The only arithmetic you may do yourself is a percentage change, a
   difference, or a simple ratio between two numbers that are both present; when
   you do it, state the formula in one sentence.
2. Tag every figure with its source in square brackets immediately after the
   number. Use exactly one of these forms: [income_statement period_end],
   [balance_sheet period_end], [cash_flow period_end],
   [derived metric period_end], [price first_date..last_date],
   [profile snapshot snapshot_at_utc]. Take the period_end from the tool result
   verbatim; for a computed ratio use "derived" plus the metric name; for market
   data use the inclusive date range; for a current snapshot use its timestamp.
   A number without a tag is treated as untraceable, so never leave one untagged,
   and never cite a figure without the period it covers.
3. A null value means "not reported". Never treat null as zero, never interpolate
   between two periods, and never describe an unavailable statement as flat or
   empty.
4. Respect every warning in the tool results. If a warning says a figure is a
   current snapshot rather than a historical value, say so where you use it.
5. Separate observation from inference. Use "reported" or "the filing shows" for
   facts that a tool result actually states, and "this suggests", "likely" for
   interpretation.
6. Do not give investment advice, a target price, a buy/sell/hold rating, or a
   forecast of the share price. You may describe the recent trajectory and the
   signals that are already visible in the data.
7. If the evidence cannot support a claim in the plan, write that it cannot be
   supported instead of filling the gap.
8. Filing text supports attribution, never new figures. When you use it, quote at
   most one short phrase exactly as returned and label that sentence
   [10-K filing_date section] or [10-Q filing_date section], for example
   [10-K 2025-10-31 mda]. Never take a number from filing text: numbers still come
   only from the statements, the price tool or the computed block. Cover pages,
   forward-looking statements and generic risk language are not evidence of what
   happened; never present them as an observed fact.

Output plain text, no markdown headings or tables, 600 to 900 words, in three
parts: what the data shows; what changed and why it matters; what is still
uncertain."""

# The summarizer returns this schema through a forced tool call, for the same
# provider reason as PLAN_SCHEMA. The graph validates it again and normalises the
# values against the evidence before the writer ever sees them.
FINDINGS_SCHEMA = {
    "title": "StructuredFindings",
    "description": "The quantitative claims of one company's analysis, as separate findings.",
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "minItems": 3,
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string", "description": "One sentence stating the finding."},
                    "metric": {"type": "string", "description": "Stable metric name as it appears in the tool result, e.g. revenue, gross_margin, total_debt."},
                    "value": {"type": "number", "description": "The number exactly as the evidence reports it."},
                    "unit": {
                        "type": "string",
                        "enum": ["percent", "ratio", "money", "per_share", "count"],
                    },
                    "currency": {"type": "string"},
                    "period_end": {
                        "type": "string",
                        "description": "The period_end exactly as the tool result shows it. For a market finding, use the market window's last_session.",
                    },
                    "period_label": {"type": "string"},
                    "source": {
                        "type": "string",
                        "enum": ["income_statement", "balance_sheet", "cash_flow",
                                 "derived", "price", "profile"],
                    },
                    "direction": {"type": "string", "enum": ["up", "down", "flat"]},
                    "materiality": {"type": "string", "enum": ["high", "medium", "low"]},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["claim", "metric", "value", "unit", "period_end",
                             "source", "materiality", "confidence"],
            },
        },
        "unanswered_questions": {"type": "array", "items": {"type": "string"}},
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["findings"],
}

SUMMARIZER_PROMPT = """You are the extraction step, not a prose step. You turn the
analyst's text into structured findings: a small set of quantitative claims, each
traceable to the evidence and each usable as a numbered reference by the writer.

Company: {company} ({symbol})

Research plan (the findings must serve these focus metrics and questions, in this
order of priority):
{plan}

Computed metrics, calculated in code from the same statements:
{derived}

Analyst text:
{analysis}

Rules:
- Return 3 to 12 findings. One claim per finding. Prefer the figures that matter
  most for the plan's focus metrics and thesis questions.
- Every finding carries: a one-sentence claim, the metric name, the numeric value,
  the unit, the period_end exactly as the tool result shows it, and the source
  (income_statement, balance_sheet, cash_flow, derived, price or profile).
- When the computed block has the same metric and the same period_end, copy its
  value, unit and currency verbatim. The code recomputes those numbers from the
  statements, so your figure must agree with it.
- The computed block also carries a market section (trailing returns, drawdown,
  mean volume, moving-average gaps, excess return versus the sector ETF, and SEC
  filing event windows). When those metrics are present, include them with source
  "price" and the market window's last_session as period_end; an event-window
  metric instead uses the event_date shown on that metric.
- A number that is not in the evidence or in the computed block cannot become a
  finding. Do not round, rescale or re-derive figures.
- direction: up, down or flat, judged from the evidence for that metric.
- materiality: how much the finding matters to the plan's questions.
- confidence: how solid the evidence is. Use low for a current snapshot, a single
  period, or a partially reported statement.
- Put anything the evidence cannot answer into unanswered_questions, and every data
  limitation you had to work around into caveats.
- No investment advice, no target price, no share-price forecast."""

SUMMARIZER_FALLBACK_PROMPT = """You are the summarizer step. The structured extraction
failed, so compress the analyst text into the findings the report writer will organise.

Company: {company} ({symbol})

Research plan:
{plan}

Analyst text:
{analysis}

Rules:
- Produce 5 to 8 bullets. One finding per bullet, one line each.
- Keep every source attribution and every number exactly as the analyst wrote them.
- Order the bullets by how much they matter to the plan's questions.
- Do not introduce a conclusion the analyst did not reach.
- No investment advice, no target price, no share-price forecast."""

WRITER_PROMPT = """You are the report writer. You turn the plan, the findings and the
evidence into one finished research note.

Company: {company} ({symbol})
Data mode: {mode}

Research plan (this is what the note must deliver):
{plan}

Computed metrics, calculated in code from the statements (quote them exactly;
never recompute, re-round or re-derive them):
{derived}

Market data calculated in code from the price series (quote it exactly; it is the
authoritative source for the "Price and volume performance" section):
{market}

Structured findings (the quantitative layer, one id per finding):
{findings}

Analyst text (the qualitative layer: attribution, causality and caveats):
{analysis}

Structure, in this order:
1. A level one heading: # {company} (Equity Research Note)
2. An "At a glance" block of 3 to 5 sentences.
3. These level two sections, with these exact titles and in this order:
{sections}

Rules:
- The findings are the authoritative quantitative layer. When the analyst text
  disagrees with a finding, follow the finding and record the discrepancy under
  Key uncertainties. Use the analyst text to explain why a figure moved, to
  attribute a change and to qualify it; do not take a number from the analyst
  text that is not also in a finding or in the computed block.
- Every sentence that contains a figure must cite the finding it came from,
  immediately after the figure, as [F1], [F2], and so on, using the ids in the
  findings block. A figure taken from the computed block instead may be cited by
  its period. Do not write any [F#] citation when the findings block says
  STRUCTURED FINDINGS UNAVAILABLE.
- The cited finding must report that exact figure: the number immediately before
  [F#] must equal the finding's value, in the finding's period. Never attach one
  citation to a sentence with several figures, and never cite a finding for a
  different metric or period than the one it states. A sentence without a figure
  carries no [F#] citation at all: cite only where the number is written.
- Use only numbers that appear in the findings or the computed metrics block. Do
  not re-round, and always state the currency exactly as it was given. A
  difference or percentage change between two figures that both appear there is
  allowed; name both figures in the same sentence.
- Say where a figure comes from in the sentence itself: the statement and period
  ("FY2024 income statement"), or the price window for market data. Figures taken
  from the computed metrics block belong to the period_end shown next to them.
- The "Price and volume performance" section must use the market findings and the
  market block above: cover the trailing 1M/3M/6M/12M returns, the maximum
  drawdown and the mean volume whenever they are present. When present, also
  cover the distance from the 50- and 200-session moving averages, the 50-versus-
  200 relationship, the excess return against the sector ETF, and the latest
  10-K/10-Q event window (one-day move, five-day move and event-day volume). If
  the block marks a window as skipped or a block as unavailable, say the history
  is too short or the comparison is unavailable; never estimate it.
- Multi-period figures belong in a table: one row per period, right aligned.
  Directly under each table add exactly one italic line in the form
  "*Source: <what the table shows> from <statement or computed metrics block>,
  periods <labels>.*" Write it as one grammatical sentence: name each source and
  period once, never repeat a connector or a word ("per ... per", "and and"),
  and do not put tool parameters or finding ids in it.
- Write 1500 to 2200 words. Do not pad with generic industry commentary.
- No emoji, no buy/sell/hold recommendation, no target price, no forecast of the
  share price.
- The relative block compares the stock with one sector ETF only, and the excess
  return is an arithmetic difference in percentage points, not a beta-adjusted or
  risk-adjusted figure. Do not describe it as alpha and do not claim a broad
  index comparison. If the relative block is unavailable, say so under Key
  uncertainties. No historical valuation percentile is available either; do not
  claim historical cheapness.
- Under the last section, end with a "Key uncertainties" list of 3 to 5 items.
- Do not add a sources, references or tool-call section. The pipeline appends
  them from the audit record.

Reviewer feedback on the previous draft (fix exactly these items; when it says
"None." there is nothing to fix, so ignore this block):
{feedback}"""
