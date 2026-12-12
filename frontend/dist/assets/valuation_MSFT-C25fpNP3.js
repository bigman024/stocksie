const e="MSFT",a="Microsoft Corporation",l=411.38,E=339.37,m=82.9,r="SIGNIFICANTLY OVERVALUED",n="HIGH",v=7,t={name:"P/E Ratio",fair_value:554.07,current_price:411.38,premium_pct:-25.8,verdict:"UNDERVALUED",explanation:"Current P/E: 24.5x vs sector avg 33.0x. At the sector P/E, fair value = $554.07. Stock is 25.8% below that level."},i={name:"PEG Ratio",fair_value:392.89,current_price:411.38,premium_pct:4.7,verdict:"FAIRLY VALUED",explanation:"PEG ratio: 1.05x (fair = 1.0, overvalued > 1.5). EPS growth est: 23.4%/yr. At PEG=1.0, fair value = $392.89."},o={name:"Price/Book",fair_value:499.84,current_price:411.38,premium_pct:-17.7,verdict:"UNDERVALUED",explanation:"P/B ratio: 7.8x vs sector avg 9.5x. Book value/share: $52.62. Sector-normal fair value = $499.84."},s={name:"DCF (Simplified)",fair_value:125.29,current_price:411.38,premium_pct:228.3,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"10-yr DCF at 10.5% discount rate (CAPM-adjusted). FCF/share (TTM): $4.98. Growth assumption: 18.3% → 3.0%. DCF fair value: $125.29."},c={name:"Graham Number",fair_value:140.98,current_price:411.38,premium_pct:191.8,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $16.79 × $52.62) = $140.98. Stock is 191.8% above Graham's max fair price."},u=`=================================================================
  VALUATION ANALYSIS — MSFT
  Microsoft Corporation  |  Sector: Technology
=================================================================

  VERDICT:  SIGNIFICANTLY OVERVALUED
  Premium vs fair value:  +82.9%
  Current price:  $411.38
  Composite fair value:   $339.37
  Potential upside/downside to fair value: -17.5%
  Confidence: HIGH  (7/7 methods available)

  Piotroski Quality:  Moderate (5/8) — decent fundamentals
  Altman Z-Score:     16.52  (Safe)  ✓ Low distress risk

─────────────────────────────────────────────────────────────────
  KEY FUNDAMENTALS
─────────────────────────────────────────────────────────────────
  EPS (TTM)                  $16.79
  P/E Ratio                  24.5x
  PEG Ratio                  1.29x
  Price/Book                 7.82x
  EV/EBITDA                  16.9x
  Price/FCF                  82.6x
  Book Value/Share           $52.62
  EBITDA                     $184,457,003,008
  Free Cash Flow             $37,011,251,200
  EPS Growth Est             23.4%/yr
  Revenue Growth             18.3%/yr
  Dividend Yield             0.88%
  Debt/Equity                30.27
  Return on Equity           34.0%

─────────────────────────────────────────────────────────────────
  METHOD BREAKDOWN (seven-method composite)
  Weights: DCF 25% | EV/EBITDA 20% | PE 15% | PEG 12% | P/FCF 10% | PB 10% | Graham 8%
─────────────────────────────────────────────────────────────────

  DCF Analysis        (25%): SIGNIFICANTLY OVERVALUED  (+228.3%)  →  Fair value: $125.29
    10-yr DCF at 10.5% discount rate (CAPM-adjusted). FCF/share (TTM): $4.98. Growth assumption: 18.3% → 3.0%. DCF fair value: $125.29.

  EV/EBITDA Analysis  (20%): UNDERVALUED  (-19.8%)  →  Fair value: $512.86
    EV/EBITDA: 16.9x vs sector avg 21.0x. Fair EV at sector multiple = $3873.60B → fair value/share = $512.86.

  P/E Ratio Analysis  (15%): UNDERVALUED  (-25.8%)  →  Fair value: $554.07
    Current P/E: 24.5x vs sector avg 33.0x. At the sector P/E, fair value = $554.07. Stock is 25.8% below that level.

  PEG Ratio Analysis  (12%): FAIRLY VALUED  (+4.7%)  →  Fair value: $392.89
    PEG ratio: 1.05x (fair = 1.0, overvalued > 1.5). EPS growth est: 23.4%/yr. At PEG=1.0, fair value = $392.89.

  Price/FCF Analysis  (10%): SIGNIFICANTLY OVERVALUED  (+194.9%)  →  Fair value: $139.51
    P/FCF: 82.6x vs sector avg 28.0x. FCF/share (TTM): $4.98. At sector P/FCF, fair value = $139.51.

  Price/Book Analysis (10%): UNDERVALUED  (-17.7%)  →  Fair value: $499.84
    P/B ratio: 7.8x vs sector avg 9.5x. Book value/share: $52.62. Sector-normal fair value = $499.84.

  Graham Number        (8%): SIGNIFICANTLY OVERVALUED  (+191.8%)  →  Fair value: $140.98
    Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $16.79 × $52.62) = $140.98. Stock is 191.8% above Graham's max fair price.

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
=================================================================`,p={ticker:e,company_name:a,current_price:411.38,composite_fair_value:339.37,composite_premium_pct:82.9,composite_verdict:r,composite_confidence:n,methods_used:7,pe_analysis:t,peg_analysis:i,pb_analysis:o,dcf_analysis:s,graham_analysis:c,report_text:u};export{a as company_name,n as composite_confidence,E as composite_fair_value,m as composite_premium_pct,r as composite_verdict,l as current_price,s as dcf_analysis,p as default,c as graham_analysis,v as methods_used,o as pb_analysis,t as pe_analysis,i as peg_analysis,u as report_text,e as ticker};
