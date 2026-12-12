const e="AAPL",a="Apple Inc.",l=284.18,E=178.46,m=134.5,n="SIGNIFICANTLY OVERVALUED",r="HIGH",v=7,t={name:"P/E Ratio",fair_value:272.25,current_price:284.18,premium_pct:4.4,verdict:"FAIRLY VALUED",explanation:"Current P/E: 34.4x vs sector avg 33.0x. At the sector P/E, fair value = $272.25. Stock is 4.4% above that level."},i={name:"PEG Ratio",fair_value:179.85,current_price:284.18,premium_pct:58,verdict:"SLIGHTLY OVERVALUED",explanation:"PEG ratio: 1.58x (fair = 1.0, overvalued > 1.5). EPS growth est: 21.8%/yr. At PEG=1.0, fair value = $179.85."},o={name:"Price/Book",fair_value:56.98,current_price:284.18,premium_pct:398.7,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"P/B ratio: 47.4x vs sector avg 9.5x. Book value/share: $6.00. Sector-normal fair value = $56.98."},s={name:"DCF (Simplified)",fair_value:165.63,current_price:284.18,premium_pct:71.6,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"10-yr DCF at 10.4% discount rate (CAPM-adjusted). FCF/share (TTM): $6.88. Growth assumption: 16.6% → 3.0%. DCF fair value: $165.63."},c={name:"Graham Number",fair_value:33.37,current_price:284.18,premium_pct:751.7,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $8.25 × $6.00) = $33.37. Stock is 751.7% above Graham's max fair price."},u=`=================================================================
  VALUATION ANALYSIS — AAPL
  Apple Inc.  |  Sector: Technology
=================================================================

  VERDICT:  SIGNIFICANTLY OVERVALUED
  Premium vs fair value:  +134.5%
  Current price:  $284.18
  Composite fair value:   $178.46
  Potential upside/downside to fair value: -37.2%
  Confidence: HIGH  (7/7 methods available)

  Piotroski Quality:  Moderate (5/8) — decent fundamentals
  Altman Z-Score:     23.09  (Safe)  ✓ Low distress risk

─────────────────────────────────────────────────────────────────
  KEY FUNDAMENTALS
─────────────────────────────────────────────────────────────────
  EPS (TTM)                  $8.25
  P/E Ratio                  34.4x
  PEG Ratio                  2.49x
  Price/Book                 47.38x
  EV/EBITDA                  25.5x
  Price/FCF                  41.3x
  Book Value/Share           $6.00
  EBITDA                     $159,975,997,440
  Free Cash Flow             $101,090,746,368
  EPS Growth Est             21.8%/yr
  Revenue Growth             16.6%/yr
  Dividend Yield             0.38%
  Debt/Equity                79.55
  Return on Equity           141.5%

─────────────────────────────────────────────────────────────────
  METHOD BREAKDOWN (seven-method composite)
  Weights: DCF 25% | EV/EBITDA 20% | PE 15% | PEG 12% | P/FCF 10% | PB 10% | Graham 8%
─────────────────────────────────────────────────────────────────

  DCF Analysis        (25%): SIGNIFICANTLY OVERVALUED  (+71.6%)  →  Fair value: $165.63
    10-yr DCF at 10.4% discount rate (CAPM-adjusted). FCF/share (TTM): $6.88. Growth assumption: 16.6% → 3.0%. DCF fair value: $165.63.

  EV/EBITDA Analysis  (20%): OVERVALUED  (+20.9%)  →  Fair value: $234.98
    EV/EBITDA: 25.5x vs sector avg 21.0x. Fair EV at sector multiple = $3359.50B → fair value/share = $234.98.

  P/E Ratio Analysis  (15%): FAIRLY VALUED  (+4.4%)  →  Fair value: $272.25
    Current P/E: 34.4x vs sector avg 33.0x. At the sector P/E, fair value = $272.25. Stock is 4.4% above that level.

  PEG Ratio Analysis  (12%): SLIGHTLY OVERVALUED  (+58.0%)  →  Fair value: $179.85
    PEG ratio: 1.58x (fair = 1.0, overvalued > 1.5). EPS growth est: 21.8%/yr. At PEG=1.0, fair value = $179.85.

  Price/FCF Analysis  (10%): SIGNIFICANTLY OVERVALUED  (+47.5%)  →  Fair value: $192.72
    P/FCF: 41.3x vs sector avg 28.0x. FCF/share (TTM): $6.88. At sector P/FCF, fair value = $192.72.

  Price/Book Analysis (10%): SIGNIFICANTLY OVERVALUED  (+398.7%)  →  Fair value: $56.98
    P/B ratio: 47.4x vs sector avg 9.5x. Book value/share: $6.00. Sector-normal fair value = $56.98.

  Graham Number        (8%): SIGNIFICANTLY OVERVALUED  (+751.7%)  →  Fair value: $33.37
    Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $8.25 × $6.00) = $33.37. Stock is 751.7% above Graham's max fair price.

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
=================================================================`,p={ticker:e,company_name:a,current_price:284.18,composite_fair_value:178.46,composite_premium_pct:134.5,composite_verdict:n,composite_confidence:r,methods_used:7,pe_analysis:t,peg_analysis:i,pb_analysis:o,dcf_analysis:s,graham_analysis:c,report_text:u};export{a as company_name,r as composite_confidence,E as composite_fair_value,m as composite_premium_pct,n as composite_verdict,l as current_price,s as dcf_analysis,p as default,c as graham_analysis,v as methods_used,o as pb_analysis,t as pe_analysis,i as peg_analysis,u as report_text,e as ticker};
