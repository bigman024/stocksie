const e="AMZN",a="Amazon.com, Inc.",l=273.55,E=138.53,m=574.4,n="SIGNIFICANTLY OVERVALUED",r="HIGH",v=7,t={name:"P/E Ratio",fair_value:167,current_price:273.55,premium_pct:63.8,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"Current P/E: 32.8x vs sector avg 20.0x. At the sector P/E, fair value = $167.00. Stock is 63.8% above that level."},i={name:"PEG Ratio",fair_value:417.5,current_price:273.55,premium_pct:-34.5,verdict:"SLIGHTLY UNDERVALUED",explanation:"PEG ratio: 0.66x (fair = 1.0, overvalued > 1.5). EPS growth est: 50.0%/yr. At PEG=1.0, fair value = $417.50."},o={name:"Price/Book",fair_value:114.92,current_price:273.55,premium_pct:138,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"P/B ratio: 7.1x vs sector avg 3.0x. Book value/share: $38.31. Sector-normal fair value = $114.92."},s={name:"DCF (Simplified)",fair_value:16.5,current_price:273.55,premium_pct:1557.5,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"10-yr DCF at 12.6% discount rate (CAPM-adjusted). FCF/share (TTM): $0.91. Growth assumption: 16.6% → 3.0%. DCF fair value: $16.50."},c={name:"Graham Number",fair_value:84.83,current_price:273.55,premium_pct:222.5,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $8.35 × $38.31) = $84.83. Stock is 222.5% above Graham's max fair price."},u=`=================================================================
  VALUATION ANALYSIS — AMZN
  Amazon.com, Inc.  |  Sector: Consumer Cyclical
=================================================================

  VERDICT:  SIGNIFICANTLY OVERVALUED
  Premium vs fair value:  +574.4%
  Current price:  $273.55
  Composite fair value:   $138.53
  Potential upside/downside to fair value: -49.4%
  Confidence: HIGH  (7/7 methods available)

  Piotroski Quality:  Moderate (5/8) — decent fundamentals
  Altman Z-Score:     9.34  (Safe)  ✓ Low distress risk

─────────────────────────────────────────────────────────────────
  KEY FUNDAMENTALS
─────────────────────────────────────────────────────────────────
  EPS (TTM)                  $8.35
  P/E Ratio                  32.8x
  PEG Ratio                  1.91x
  Price/Book                 7.14x
  EV/EBITDA                  19.4x
  Price/FCF                  300.1x
  Book Value/Share           $38.31
  EBITDA                     $155,860,992,000
  Free Cash Flow             $9,806,624,768
  EPS Growth Est             74.8%/yr
  Revenue Growth             16.6%/yr
  Debt/Equity                53.30
  Return on Equity           24.3%

─────────────────────────────────────────────────────────────────
  METHOD BREAKDOWN (seven-method composite)
  Weights: DCF 25% | EV/EBITDA 20% | PE 15% | PEG 12% | P/FCF 10% | PB 10% | Graham 8%
─────────────────────────────────────────────────────────────────

  DCF Analysis        (25%): SIGNIFICANTLY OVERVALUED  (+1557.5%)  →  Fair value: $16.50
    10-yr DCF at 12.6% discount rate (CAPM-adjusted). FCF/share (TTM): $0.91. Growth assumption: 16.6% → 3.0%. DCF fair value: $16.50.

  EV/EBITDA Analysis  (20%): OVERVALUED  (+39.7%)  →  Fair value: $195.75
    EV/EBITDA: 19.4x vs sector avg 14.0x. Fair EV at sector multiple = $2182.05B → fair value/share = $195.75.

  P/E Ratio Analysis  (15%): SIGNIFICANTLY OVERVALUED  (+63.8%)  →  Fair value: $167.00
    Current P/E: 32.8x vs sector avg 20.0x. At the sector P/E, fair value = $167.00. Stock is 63.8% above that level.

  PEG Ratio Analysis  (12%): SLIGHTLY UNDERVALUED  (-34.5%)  →  Fair value: $417.50
    PEG ratio: 0.66x (fair = 1.0, overvalued > 1.5). EPS growth est: 50.0%/yr. At PEG=1.0, fair value = $417.50.

  Price/FCF Analysis  (10%): SIGNIFICANTLY OVERVALUED  (+1400.3%)  →  Fair value: $18.23
    P/FCF: 300.1x vs sector avg 20.0x. FCF/share (TTM): $0.91. At sector P/FCF, fair value = $18.23.

  Price/Book Analysis (10%): SIGNIFICANTLY OVERVALUED  (+138.0%)  →  Fair value: $114.92
    P/B ratio: 7.1x vs sector avg 3.0x. Book value/share: $38.31. Sector-normal fair value = $114.92.

  Graham Number        (8%): SIGNIFICANTLY OVERVALUED  (+222.5%)  →  Fair value: $84.83
    Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $8.35 × $38.31) = $84.83. Stock is 222.5% above Graham's max fair price.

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
=================================================================`,p={ticker:e,company_name:a,current_price:273.55,composite_fair_value:138.53,composite_premium_pct:574.4,composite_verdict:n,composite_confidence:r,methods_used:7,pe_analysis:t,peg_analysis:i,pb_analysis:o,dcf_analysis:s,graham_analysis:c,report_text:u};export{a as company_name,r as composite_confidence,E as composite_fair_value,m as composite_premium_pct,n as composite_verdict,l as current_price,s as dcf_analysis,p as default,c as graham_analysis,v as methods_used,o as pb_analysis,t as pe_analysis,i as peg_analysis,u as report_text,e as ticker};
