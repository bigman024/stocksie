const e="TSLA",a="Tesla, Inc.",l=389.66,E=29.92,m=1657.9,r="SIGNIFICANTLY OVERVALUED",n="HIGH",v=7,t={name:"P/E Ratio",fair_value:22,current_price:389.66,premium_pct:1671.2,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"Current P/E: 354.2x vs sector avg 20.0x. At the sector P/E, fair value = $22.00. Stock is 1671.2% above that level."},i={name:"PEG Ratio",fair_value:9.13,current_price:389.66,premium_pct:4167.9,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"PEG ratio: 42.68x (fair = 1.0, overvalued > 1.5). EPS growth est: 8.3%/yr. At PEG=1.0, fair value = $9.13."},o={name:"Price/Book",fair_value:65.69,current_price:389.66,premium_pct:493.2,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"P/B ratio: 17.8x vs sector avg 3.0x. Book value/share: $21.90. Sector-normal fair value = $65.69."},s={name:"DCF (Simplified)",fair_value:20.37,current_price:389.66,premium_pct:1812.5,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"10-yr DCF at 14.4% discount rate (CAPM-adjusted). FCF/share (TTM): $1.40. Growth assumption: 15.8% → 3.0%. DCF fair value: $20.37."},c={name:"Graham Number",fair_value:23.28,current_price:389.66,premium_pct:1573.8,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $1.10 × $21.90) = $23.28. Stock is 1573.8% above Graham's max fair price."},u=`=================================================================
  VALUATION ANALYSIS — TSLA
  Tesla, Inc.  |  Sector: Consumer Cyclical
=================================================================

  VERDICT:  SIGNIFICANTLY OVERVALUED
  Premium vs fair value:  +1657.9%
  Current price:  $389.66
  Composite fair value:   $29.92
  Potential upside/downside to fair value: -92.3%
  Confidence: HIGH  (7/7 methods available)

  Piotroski Quality:  Mixed (4/8) — several weaknesses
  Altman Z-Score:     56.45  (Safe)  ✓ Low distress risk

─────────────────────────────────────────────────────────────────
  KEY FUNDAMENTALS
─────────────────────────────────────────────────────────────────
  EPS (TTM)                  $1.10
  P/E Ratio                  354.2x
  PEG Ratio                  5.40x
  Price/Book                 17.80x
  EV/EBITDA                  130.3x
  Price/FCF                  278.6x
  Book Value/Share           $21.90
  EBITDA                     $11,093,999,616
  Free Cash Flow             $5,251,999,744
  EPS Growth Est             8.3%/yr
  Revenue Growth             15.8%/yr
  Debt/Equity                18.74
  Return on Equity           4.9%

─────────────────────────────────────────────────────────────────
  METHOD BREAKDOWN (seven-method composite)
  Weights: DCF 25% | EV/EBITDA 20% | PE 15% | PEG 12% | P/FCF 10% | PB 10% | Graham 8%
─────────────────────────────────────────────────────────────────

  DCF Analysis        (25%): SIGNIFICANTLY OVERVALUED  (+1812.5%)  →  Fair value: $20.37
    10-yr DCF at 14.4% discount rate (CAPM-adjusted). FCF/share (TTM): $1.40. Growth assumption: 15.8% → 3.0%. DCF fair value: $20.37.

  EV/EBITDA Analysis  (20%): SIGNIFICANTLY OVERVALUED  (+747.0%)  →  Fair value: $46.00
    EV/EBITDA: 130.3x vs sector avg 14.0x. Fair EV at sector multiple = $155.32B → fair value/share = $46.00.

  P/E Ratio Analysis  (15%): SIGNIFICANTLY OVERVALUED  (+1671.2%)  →  Fair value: $22.00
    Current P/E: 354.2x vs sector avg 20.0x. At the sector P/E, fair value = $22.00. Stock is 1671.2% above that level.

  PEG Ratio Analysis  (12%): SIGNIFICANTLY OVERVALUED  (+4167.9%)  →  Fair value: $9.13
    PEG ratio: 42.68x (fair = 1.0, overvalued > 1.5). EPS growth est: 8.3%/yr. At PEG=1.0, fair value = $9.13.

  Price/FCF Analysis  (10%): SIGNIFICANTLY OVERVALUED  (+1293.2%)  →  Fair value: $27.97
    P/FCF: 278.6x vs sector avg 20.0x. FCF/share (TTM): $1.40. At sector P/FCF, fair value = $27.97.

  Price/Book Analysis (10%): SIGNIFICANTLY OVERVALUED  (+493.2%)  →  Fair value: $65.69
    P/B ratio: 17.8x vs sector avg 3.0x. Book value/share: $21.90. Sector-normal fair value = $65.69.

  Graham Number        (8%): SIGNIFICANTLY OVERVALUED  (+1573.8%)  →  Fair value: $23.28
    Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $1.10 × $21.90) = $23.28. Stock is 1573.8% above Graham's max fair price.

─────────────────────────────────────────────────────────────────
  HOW TO INTERPRET THIS
─────────────────────────────────────────────────────────────────

  Premium %  =  how much MORE you are paying vs estimated fair value.
  Negative % =  the stock is CHEAPER than estimated fair value.

  SIGNIFICANTLY OVERVALUED  >  +40%  premium to fair value
  OVERVALUED                >  +15%  premium to fair value
  SLIGHTLY OVERVALUED       >   +5%  premium to fair value
  FAIRLY VALUED             -5% to +5%  of fair value
  SLIGHTLY UNDERVALUED      < -5%  below fair value
  UNDERVALUED               < -15% below fair value
  SIGNIFICANTLY UNDERVALUED < -35% below fair value

  Composite weights:  P/E 25% + DCF 25% + PEG 20% + P/B 15% + Graham 15%

  ⚠  Valuation models are estimates based on available data.
     Growth assumptions are key drivers of DCF and PEG results.
     Use as ONE input — not the only input — in investment decisions.
=================================================================`,p={ticker:e,company_name:a,current_price:389.66,composite_fair_value:29.92,composite_premium_pct:1657.9,composite_verdict:r,composite_confidence:n,methods_used:7,pe_analysis:t,peg_analysis:i,pb_analysis:o,dcf_analysis:s,graham_analysis:c,report_text:u};export{a as company_name,n as composite_confidence,E as composite_fair_value,m as composite_premium_pct,r as composite_verdict,l as current_price,s as dcf_analysis,p as default,c as graham_analysis,v as methods_used,o as pb_analysis,t as pe_analysis,i as peg_analysis,u as report_text,e as ticker};
