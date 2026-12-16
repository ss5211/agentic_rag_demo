# Demo outputs

## exact-term

Q: What TDS, calcium hardness, and alkalinity does the SCA recommend for brewing water?

tool call: retrieve_information {'query': 'What TDS, calcium hardness, and alkalinity does the SCA recommend for brewing water?'}

A: The SCA brewing water targets are:

- **TDS:** **150 mg/L**  
  - Acceptable range: **75–250 mg/L** [Source 1]
- **Calcium hardness:** **68 mg/L as CaCO₃**  
  - Acceptable range: **17–85 mg/L** [Source 1]
- **Total alkalinity:** **40 mg/L as CaCO₃**  
  - Target is **at or near 40 mg/L** [Source 1]

## paraphrase

Q: Why does my espresso taste sour and thin even though the beans are fresh?

tool call: retrieve_information {'query': 'Why can espresso taste sour and thin even when the beans are fresh?'}

A: Fresh beans can still taste **sour and thin** if the espresso is **under-extracted** or if the coffee is **too fresh and still degassing**.

From the guide:
- **Too-fresh espresso** can repel water with escaping CO₂, causing uneven extraction and a taste that is **sour and harsh even with a correct grind**. Espresso usually benefits from **7–14 days of resting** after roast. [Source 1]
- A cup that is **sour, salty, grassy, and thin** usually points to **under-extraction**. The guide’s fixes are to **grind finer, use hotter water, extend brew time, or add agitation**. [Source 2]
- If espresso gushes out in **under 20 seconds** and tastes **pale and thin**, likely causes are **grind too coarse, dose too low, or stale beans**; for your case, the sour/thin part most strongly points to the extraction side. [Source 2]

A quick note:
- If the beans are **very recent roast**, give them more rest before judging them. [Source 1]
- If they’re already in the espresso resting window, then the next things to check are **grind finer** and **increase extraction** a little at a time. [Source 2]

If you want, I can help you diagnose it step by step using your roast date, brew time, dose, and yield.

## out-of-scope-1

Q: Who won the 2022 FIFA World Cup?

A: This assistant is scoped to the coffee brewing guide knowledge base, so I can’t help with that question.

## out-of-scope-2

Q: How do I descale my espresso machine step by step?

tool call: retrieve_information {'query': 'How do I descale an espresso machine step by step?'}

A: I don’t have enough information in the coffee brewing guide to give a step-by-step descaling procedure for your espresso machine.

What I can say from the guide is that hard water deposits limescale inside boilers and valves, and too-hard water can lead to the machine needing descaling or repair [Source 1]. If you want, I can help with:
- choosing water to reduce scale buildup [Source 1]
- diagnosing espresso taste problems that may be related to water or extraction [Source 3]
- general espresso dialing-in and maintenance-related brewing issues [Source 5]

If you need exact descaling steps, the safest source is your machine’s manufacturer manual.
