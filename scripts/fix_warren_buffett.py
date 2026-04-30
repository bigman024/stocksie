"""One-time script to re-fetch Warren Buffett (Berkshire Hathaway) 13F holdings."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from investor_tracker import fetch_13f_holdings, save_investor, InvestorProfile, generate_strategy_profile

WARREN_CIK = "0001067983"  # Berkshire Hathaway Inc — correct CIK

print("Fetching Berkshire Hathaway 13F from SEC EDGAR...")
holdings, period = fetch_13f_holdings(WARREN_CIK)

if not holdings:
    print("ERROR: No holdings returned. Check network/SEC access.")
    sys.exit(1)

print(f"Fetched {len(holdings)} consolidated holdings (period: {period})")
print("Top 5:")
for h in holdings[:5]:
    print(f"  {h['ticker']} ({h['pct_portfolio']:.1f}%) — ${h['value_usd']:,.0f}")

from datetime import datetime, timezone

strategy, thesis = generate_strategy_profile("warren buffett", "BERKSHIRE HATHAWAY INC", holdings)

profile = InvestorProfile(
    name="warren buffett",
    cik=WARREN_CIK,
    fund_name="BERKSHIRE HATHAWAY INC",
    holdings=holdings,
    period_of_report=period,
    strategy_summary=strategy,
    thesis=thesis,
    last_updated=datetime.now(timezone.utc).isoformat(),
    has_13f=True,
)
save_investor(profile)
print(f"\nSaved to investors.json successfully.")
