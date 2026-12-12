const e="NVDA",a="NVIDIA Corporation",l=196.5,E=109.44,m=151.3,r="SIGNIFICANTLY OVERVALUED",n="HIGH",v=7,i={name:"P/E Ratio",fair_value:161.7,current_price:196.5,premium_pct:21.5,verdict:"OVERVALUED",explanation:"Current P/E: 40.1x vs sector avg 33.0x. At the sector P/E, fair value = $161.70. Stock is 21.5% above that level."},t={name:"PEG Ratio",fair_value:245,current_price:196.5,premium_pct:-19.8,verdict:"FAIRLY VALUED",explanation:"PEG ratio: 0.80x (fair = 1.0, overvalued > 1.5). EPS growth est: 50.0%/yr. At PEG=1.0, fair value = $245.00."},o={name:"Price/Book",fair_value:61.48,current_price:196.5,premium_pct:219.6,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"P/B ratio: 30.4x vs sector avg 9.5x. Book value/share: $6.47. Sector-normal fair value = $61.48."},s={name:"DCF (Simplified)",fair_value:70.99,current_price:196.5,premium_pct:176.8,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"10-yr DCF at 16.8% discount rate (CAPM-adjusted). FCF/share (TTM): $2.39. Growth assumption: 73.2% → 3.0%. DCF fair value: $70.99."},c={name:"Graham Number",fair_value:26.71,current_price:196.5,premium_pct:635.6,verdict:"SIGNIFICANTLY OVERVALUED",explanation:"Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $4.90 × $6.47) = $26.71. Stock is 635.6% above Graham's max fair price."},u=`=================================================================
  VALUATION ANALYSIS — NVDA
  NVIDIA Corporation  |  Sector: Technology
=================================================================

  VERDICT:  SIGNIFICANTLY OVERVALUED
  Premium vs fair value:  +151.3%
  Current price:  $196.50
  Composite fair value:   $109.44
  Potential upside/downside to fair value: -44.3%
  Confidence: HIGH  (7/7 methods available)

  Piotroski Quality:  Mixed (4/8) — several weaknesses
  Altman Z-Score:     256.07  (Safe)  ✓ Low distress risk

─────────────────────────────────────────────────────────────────
  KEY FUNDAMENTALS
─────────────────────────────────────────────────────────────────
  EPS (TTM)                  $4.90
  P/E Ratio                  40.1x
  PEG Ratio                  0.63x
  Price/Book                 30.36x
  EV/EBITDA                  35.8x
  Price/FCF                  82.1x
  Book Value/Share           $6.47
  EBITDA                     $133,230,002,176
  Free Cash Flow             $58,128,998,400
  EPS Growth Est             95.6%/yr
  Revenue Growth             73.2%/yr
  Dividend Yield             0.02%
  Debt/Equity                7.25
  Return on Equity           101.5%

─────────────────────────────────────────────────────────────────
  METHOD BREAKDOWN (seven-method composite)
  Weights: DCF 25% | EV/EBITDA 20% | PE 15% | PEG 12% | P/FCF 10% | PB 10% | Graham 8%
─────────────────────────────────────────────────────────────────

  DCF Analysis        (25%): SIGNIFICANTLY OVERVALUED  (+176.8%)  →  Fair value: $70.99
    10-yr DCF at 16.8% discount rate (CAPM-adjusted). FCF/share (TTM): $2.39. Growth assumption: 73.2% → 3.0%. DCF fair value: $70.99.

  EV/EBITDA Analysis  (20%): SIGNIFICANTLY OVERVALUED  (+70.5%)  →  Fair value: $115.26
    EV/EBITDA: 35.8x vs sector avg 21.0x. Fair EV at sector multiple = $2797.83B → fair value/share = $115.26.

  P/E Ratio Analysis  (15%): OVERVALUED  (+21.5%)  →  Fair value: $161.70
    Current P/E: 40.1x vs sector avg 33.0x. At the sector P/E, fair value = $161.70. Stock is 21.5% above that level.

  PEG Ratio Analysis  (12%): FAIRLY VALUED  (-19.8%)  →  Fair value: $245.00
    PEG ratio: 0.80x (fair = 1.0, overvalued > 1.5). EPS growth est: 50.0%/yr. At PEG=1.0, fair value = $245.00.

  Price/FCF Analysis  (10%): SIGNIFICANTLY OVERVALUED  (+193.4%)  →  Fair value: $66.98
    P/FCF: 82.1x vs sector avg 28.0x. FCF/share (TTM): $2.39. At sector P/FCF, fair value = $66.98.

  Price/Book Analysis (10%): SIGNIFICANTLY OVERVALUED  (+219.6%)  →  Fair value: $61.48
    P/B ratio: 30.4x vs sector avg 9.5x. Book value/share: $6.47. Sector-normal fair value = $61.48.

  Graham Number        (8%): SIGNIFICANTLY OVERVALUED  (+635.6%)  →  Fair value: $26.71
    Graham Number = √(22.5 × EPS × Book/Share) = √(22.5 × $4.90 × $6.47) = $26.71. Stock is 635.6% above Graham's max fair price.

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
=================================================================`,p={ticker:e,company_name:a,current_price:196.5,composite_fair_value:109.44,composite_premium_pct:151.3,composite_verdict:r,composite_confidence:n,methods_used:7,pe_analysis:i,peg_analysis:t,pb_analysis:o,dcf_analysis:s,graham_analysis:c,report_text:u};export{a as company_name,n as composite_confidence,E as composite_fair_value,m as composite_premium_pct,r as composite_verdict,l as current_price,s as dcf_analysis,p as default,c as graham_analysis,v as methods_used,o as pb_analysis,i as pe_analysis,t as peg_analysis,u as report_text,e as ticker};
