"""Generate the sample office-lease corpus deterministically.

Running this regenerates `data/raw/` from templates. Committed files are the
output of this script, so `make demo` works without running it. Running it is
idempotent.

We deliberately OMIT the March 2024 monthly report. This is the temporal gap
the `gap_detect` node must flag on the demo query.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "raw"


MONTHLY_DATA = {
    # month_key: (month_name, year, avg_rate_psf, vacancy_pct, deals, narrative)
    "2024-01": (
        "January", 2024, 52.00, 18.5, 320,
        "New year saw cautious optimism as major tech tenants re-evaluated footprints. "
        "Financial district absorption held positive but Class B inventory grew.",
    ),
    "2024-02": (
        "February", 2024, 51.00, 19.1, 305,
        "Softening sublease availability pressured asking rents. Flight-to-quality "
        "continued — trophy assets held rate while Class B concessions grew to 14 months free.",
    ),
    # 2024-03 deliberately omitted — this is the gap the agent must detect.
    "2024-04": (
        "April", 2024, 49.50, 20.2, 340,
        "Vacancy crossed 20% for the first time this cycle. Deal volume picked up on "
        "smaller footprints (sub-10k sqft) as startups returned to market.",
    ),
    "2024-05": (
        "May", 2024, 48.80, 20.5, 310,
        "Rate declines accelerated in the CBD; suburban markets showed first signs of "
        "stabilization. Landlord concessions averaged 15 months free on 10-year deals.",
    ),
    "2024-06": (
        "June", 2024, 48.00, 20.8, 295,
        "Half-year wrap: asking rents down 7.7% since January; vacancy up 230 bps. "
        "Tenant leverage at a cycle high. Sublease overhang flat QoQ at 14.2M sqft.",
    ),
}


MONTHLY_TEMPLATE = """\
# Office Lease Market Report — {month_name} {year}

**Report ID**: OLM-{month_key}
**Published**: {year}-{month_num}-28
**Region**: National (US primary markets)

## Headline metrics

| Metric | Value |
|---|---|
| Average asking rent (Class A) | ${rate:.2f}/sqft/year |
| Vacancy rate | {vacancy:.1f}% |
| Recorded deals | {deals} |

## Narrative

{narrative}

## Submarket detail

- **CBD**: average ${cbd_rate:.2f}/sqft; vacancy {cbd_vac:.1f}%.
- **Suburban**: average ${sub_rate:.2f}/sqft; vacancy {sub_vac:.1f}%.
- **Class B discount**: ~{classb_disc:.0f}% below Class A asking.

## Notable deals

- Tech tenant renewed {tech_sqft:,} sqft at trophy tower, rate undisclosed.
- Financial services firm signed new {fin_sqft:,} sqft lease, reported ${fin_rate:.0f}/sqft.

## Outlook

Next month we expect rent trajectory to continue its current pattern absent a
macro shock. Watch sublease additions and Fed policy signals.
"""


ANNUAL_OUTLOOK = """\
# 2024 Annual Office Market Outlook

**Report ID**: ANN-2024-01
**Published**: 2024-01-15

## Executive summary

We expect 2024 to be a structurally bifurcated year for US office. Class A
trophy assets will hold rate and compress incentives in H2. Class B and older
Class A with near-term rollover face continued pressure. Net absorption is
projected to remain negative through Q3 before flipping modestly positive in Q4.

## Forecast ranges

| Metric | 2024 low | 2024 high |
|---|---|---|
| National Class A asking | $46.50 | $53.00 |
| National vacancy | 19.0% | 21.5% |
| Annual deal volume | 3,400 | 4,100 |

## Key themes

1. **Flight to quality**: Only top-decile buildings hold asking rate.
2. **Tenant leverage at cycle peak**: Concessions average 14-16 months free.
3. **Sublease overhang**: 14M+ sqft nationally; overhang clears slowly.
4. **Return-to-office slope**: 3.5 days/week on average, plateauing.

## Strategic recommendations

- Acquire Class A with >5 year WALT at >15% discount to peak pricing.
- Avoid Class B repositioning plays without verified tenant demand.
- Negotiate for 18-month free rent on any new 10-year commitment.
"""


COMMERCIAL_TRENDS = """\
# Commercial Real Estate Trends — 2024

**Report ID**: CRE-2024-TRENDS

## Cross-sector view

Office remains the weakest major property type. Industrial is normalizing from
2022 highs but still growing rent 3-5% YoY. Multifamily vacancy is rising on
supply overhang. Retail (neighborhood strip) is the quiet outperformer.

## Office-specific observations

- **Capital markets**: transaction volume down 62% YoY; price discovery limited.
- **Debt**: regional bank pullback pushing refinancings toward CMBS and debt funds.
- **Valuation**: appraised NOI cap rates widened 150-200 bps from 2022 peak.
- **Sublease**: national overhang steady at ~14M sqft; slow burn-off as tenants
  absorb own space first.

## Secular forces

1. Hybrid work is now an accepted steady state, not a transient.
2. Densification (usable sqft per employee) continues to decline from 220 to 180.
3. Amenity race has shifted from gyms to food-hall partnerships and wellness.
4. ESG retrofits becoming table-stakes for institutional tenants.
"""


COMPETITOR_MEMO = """\
# Acme Realty Strategic Outlook — Internal Memo

**Classification**: Internal / Competitive Intelligence
**Prepared**: 2024-05-01

## Their stated strategy (per Q1 earnings call transcript)

Acme Realty is rotating aggressively out of Class B office into industrial and
data-center development. Management guided to a 20% reduction in office NOI
exposure by end of 2025. They plan to:

1. Sell 3-4 Class B office assets in Q3/Q4 2024.
2. Convert 2 underperforming buildings to multifamily.
3. Hold and reposition 1 trophy Class A tower with amenity capex.

## Implications for us

- Expect distressed Class B supply on market in H2 2024 — wait for it.
- Acme will not be a buyer on new office product; one fewer bidder.
- Their trophy repositioning raises the bar on amenity spend in that submarket.

## Recommended response

Hold our Class A acquisitions pipeline but extend diligence timelines into Q4
when Acme's Class B sales create comparable-price evidence. For our own Class B
exposure, accelerate disposition before Acme floods the market.
"""


def month_num(key: str) -> str:
    return key.split("-", 1)[1]


def write_monthly(out_dir: Path, key: str, data: tuple) -> Path:
    name, year, rate, vac, deals, narrative = data
    cbd_rate = rate * 1.06
    cbd_vac = vac + 1.8
    sub_rate = rate * 0.82
    sub_vac = vac - 1.2
    body = MONTHLY_TEMPLATE.format(
        month_name=name,
        year=year,
        month_key=key,
        month_num=month_num(key),
        rate=rate,
        vacancy=vac,
        deals=deals,
        narrative=narrative,
        cbd_rate=cbd_rate,
        cbd_vac=cbd_vac,
        sub_rate=sub_rate,
        sub_vac=sub_vac,
        classb_disc=26,
        tech_sqft=int(85_000 + deals * 50),
        fin_sqft=int(22_000 + deals * 30),
        fin_rate=rate - 3,
    )
    path = out_dir / f"office-lease-market-{key}.md"
    path.write_text(body)
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for key, data in MONTHLY_DATA.items():
        written.append(write_monthly(OUT_DIR, key, data))

    annual_path = OUT_DIR / "2024-annual-office-outlook.md"
    annual_path.write_text(ANNUAL_OUTLOOK)
    written.append(annual_path)

    trends_path = OUT_DIR / "commercial-real-estate-trends-2024.md"
    trends_path.write_text(COMMERCIAL_TRENDS)
    written.append(trends_path)

    memo_path = OUT_DIR / "acme-realty-strategic-memo.md"
    memo_path.write_text(COMPETITOR_MEMO)
    written.append(memo_path)

    print(dedent(f"""
        Wrote {len(written)} files to {OUT_DIR}:
        {chr(10).join('  - ' + p.name for p in written)}

        Note: 2024-03 (March) is intentionally omitted. The agentic pipeline
        must detect this gap and fall back to websearch.
    """).strip())


if __name__ == "__main__":
    main()
