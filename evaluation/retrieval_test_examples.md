# Retrieval examples

Minimum relevance threshold: **0.12**
Semantic retrieval enabled: **True**

Lexical matches score 95% raw TF-IDF cosine and 5% raw Ollama cosine; semantic-only matches score 20% raw Ollama cosine (scores are not probabilities). Lexical score is the maximum of original-query cosine and 80% of the best controlled-synonym cosine. Semantic-only candidates require Ollama cosine >= 0.600. AI/ML and stock-market queries also require an exact concept alias in the article.

## Artificial intelligence

Retrieved IDs: DOC_03134, DOC_07646, DOC_04076

### DOC_03134 — Sci/Tech

- Relevance score: **0.350**
- Lexical cosine score: **0.332** (original 0.332; synonym 0.000)
- Ollama cosine: **0.697**
- Why relevant: 95% raw lexical cosine 0.332 + 5% Ollama cosine 0.697; original query 0.332, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Software Tutors Offer Help and Customized Hints Broadly defined, an intelligent tutoring system is educational software containing an artificial intelligence component.

### DOC_07646 — Business

- Relevance score: **0.292**
- Lexical cosine score: **0.273** (original 0.273; synonym 0.000)
- Ollama cosine: **0.658**
- Why relevant: 95% raw lexical cosine 0.273 + 5% Ollama cosine 0.658; original query 0.273, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Super search Accoona.com launched in US and China The New Jersey-based Accoona Corporation, an industry pioneer in artificial intelligence search technology, announced on Monday the launch of Accoona.

### DOC_04076 — Sci/Tech

- Relevance score: **0.270**
- Lexical cosine score: **0.252** (original 0.252; synonym 0.000)
- Ollama cosine: **0.618**
- Why relevant: 95% raw lexical cosine 0.252 + 5% Ollama cosine 0.618; original query 0.252, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Indian researcher designs revolutionary low cost PC for the poor Professor Raj Reddy, an Indian researcher in artificial intelligence and a professor at Carnegie Mellon University.Has designed a wirelessly networked personal computer worth just 250 US dollars intended for the four billion people around the world who ...

## Machine learning

Retrieved IDs: DOC_03134, DOC_07646, DOC_04076

### DOC_03134 — Sci/Tech

- Relevance score: **0.281**
- Lexical cosine score: **0.265** (original 0.000; synonym 0.332)
- Ollama cosine: **0.587**
- Why relevant: 95% raw lexical cosine 0.265 + 5% Ollama cosine 0.587; original query 0.000, best synonym 0.332 (discounted 20%); 100% concept coverage.

Article text:

> Software Tutors Offer Help and Customized Hints Broadly defined, an intelligent tutoring system is educational software containing an artificial intelligence component.

### DOC_07646 — Business

- Relevance score: **0.235**
- Lexical cosine score: **0.218** (original 0.000; synonym 0.273)
- Ollama cosine: **0.560**
- Why relevant: 95% raw lexical cosine 0.218 + 5% Ollama cosine 0.560; original query 0.000, best synonym 0.273 (discounted 20%); 100% concept coverage.

Article text:

> Super search Accoona.com launched in US and China The New Jersey-based Accoona Corporation, an industry pioneer in artificial intelligence search technology, announced on Monday the launch of Accoona.

### DOC_04076 — Sci/Tech

- Relevance score: **0.220**
- Lexical cosine score: **0.201** (original 0.000; synonym 0.252)
- Ollama cosine: **0.585**
- Why relevant: 95% raw lexical cosine 0.201 + 5% Ollama cosine 0.585; original query 0.000, best synonym 0.252 (discounted 20%); 100% concept coverage.

Article text:

> Indian researcher designs revolutionary low cost PC for the poor Professor Raj Reddy, an Indian researcher in artificial intelligence and a professor at Carnegie Mellon University.Has designed a wirelessly networked personal computer worth just 250 US dollars intended for the four billion people around the world who ...

## Football

Retrieved IDs: DOC_02939, DOC_04605, DOC_09355, DOC_06325, DOC_05241, DOC_05011, DOC_05823, DOC_04537, DOC_08005, DOC_02485

### DOC_02939 — Sports

- Relevance score: **0.462**
- Lexical cosine score: **0.454** (original 0.454; synonym 0.000)
- Ollama cosine: **0.603**
- Why relevant: 95% raw lexical cosine 0.454 + 5% Ollama cosine 0.603; original query 0.454, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> IU names Hoeppner football coach Miami of Ohio football coach Terry Hoeppner will be named the next football coach at Indiana University, sources confirmed early today.

### DOC_04605 — Sports

- Relevance score: **0.357**
- Lexical cosine score: **0.339** (original 0.339; synonym 0.000)
- Ollama cosine: **0.690**
- Why relevant: 95% raw lexical cosine 0.339 + 5% Ollama cosine 0.690; original query 0.339, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> FOOTBALL: MOURINHO: BEAT BARCA? NOU PROBLEM JOSE MOURINHO last night promised Barcelona that as far as football is concerned, his side can prove that size doesn #39;t matter.

### DOC_09355 — Sports

- Relevance score: **0.347**
- Lexical cosine score: **0.332** (original 0.332; synonym 0.000)
- Ollama cosine: **0.633**
- Why relevant: 95% raw lexical cosine 0.332 + 5% Ollama cosine 0.633; original query 0.332, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Salary 20,421 pa Location London Company Epping Forest District &lt;b&gt;...&lt;/b&gt; The takeover battle for Manchester United Football Club (MUFC) is far from over, as Malcolm Glazer has again increased his share in the worlds richest football club.

### DOC_06325 — Sports

- Relevance score: **0.333**
- Lexical cosine score: **0.318** (original 0.318; synonym 0.000)
- Ollama cosine: **0.624**
- Why relevant: 95% raw lexical cosine 0.318 + 5% Ollama cosine 0.624; original query 0.318, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Ruling Likely Ends Bloom's College Football Career The N.C.A.A. has denied Jeremy Bloom's request to play football at Colorado while accepting endorsements to support his skiing career.

### DOC_05241 — Sports

- Relevance score: **0.311**
- Lexical cosine score: **0.289** (original 0.289; synonym 0.000)
- Ollama cosine: **0.725**
- Why relevant: 95% raw lexical cosine 0.289 + 5% Ollama cosine 0.725; original query 0.289, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Australian Football: Melbourne sidelined as Brisbane and Port &lt;b&gt;...&lt;/b&gt; The Australian Football League Grand Final between Brisbane Lions and Port Adelaide on Saturday marks an epoch for Australia #39;s favorite spectator sport.

### DOC_05011 — Sports

- Relevance score: **0.281**
- Lexical cosine score: **0.264** (original 0.264; synonym 0.000)
- Ollama cosine: **0.605**
- Why relevant: 95% raw lexical cosine 0.264 + 5% Ollama cosine 0.605; original query 0.264, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Knee Injury Forces Czech Football Captain to Retire Czech Republic football captain Pavel Nedved has announced his retirement from international play. The 32-year-old Nedved said his recurrent knee injury does not allow him to compete for both his club and his country.

### DOC_05823 — Sports

- Relevance score: **0.279**
- Lexical cosine score: **0.260** (original 0.260; synonym 0.000)
- Ollama cosine: **0.640**
- Why relevant: 95% raw lexical cosine 0.260 + 5% Ollama cosine 0.640; original query 0.260, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Notre Dame #39;s new football coach makes debut today. A new era in Notre Dame football began at 8:42 pm Sunday as Charlie Weis whisked through the halls of the Joyce Center. Weis exited the dark blue Chevy sport utility vehicle 

### DOC_04537 — Sports

- Relevance score: **0.277**
- Lexical cosine score: **0.261** (original 0.261; synonym 0.000)
- Ollama cosine: **0.593**
- Why relevant: 95% raw lexical cosine 0.261 + 5% Ollama cosine 0.593; original query 0.261, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Chelsea Football Club star named in drugs scandal Chelsea Football Club striker Adrian Mutu has been named as the player who has reportedly failed a drugs test. The Mail on Sunday claimed a top Premiership star had failed a random drugs test, and widespread 

### DOC_08005 — Sports

- Relevance score: **0.275**
- Lexical cosine score: **0.257** (original 0.257; synonym 0.000)
- Ollama cosine: **0.627**
- Why relevant: 95% raw lexical cosine 0.257 + 5% Ollama cosine 0.627; original query 0.257, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Spanish racism row rumbles on Madrid - Spanish football coach Luis Aragones faces a disciplinary hearing as the row into racism within Spanish football rumbles on, AS sports daily reported on Saturday.

### DOC_02485 — Sports

- Relevance score: **0.272**
- Lexical cosine score: **0.252** (original 0.252; synonym 0.000)
- Ollama cosine: **0.664**
- Why relevant: 95% raw lexical cosine 0.252 + 5% Ollama cosine 0.664; original query 0.252, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> ABC Sorry for  #39;Desperate Housewives #39; Football Plug The National Football League has thrown a penalty flag at ABC television, and the network has apologized, for its literal use of locker-room humor to promote the new hit drama  quot;Desperate Housewives.

## Stock market

Retrieved IDs: DOC_00518, DOC_09877, DOC_00843, DOC_03977, DOC_03068, DOC_07582, DOC_08446, DOC_04086, DOC_08963, DOC_09284

### DOC_00518 — Business

- Relevance score: **0.427**
- Lexical cosine score: **0.411** (original 0.411; synonym 0.287)
- Ollama cosine: **0.727**
- Why relevant: 95% raw lexical cosine 0.411 + 5% Ollama cosine 0.727; original query 0.411, best synonym 0.287 (discounted 20%); 100% concept coverage.

Article text:

> Stock Markets Fall as Oil Nears \$50 a Barrel NEW YORK, Sept. 22 -- A surge in oil prices and a disappointing earnings report from Morgan Stanley were cited as factors in significant stock market losses Wednesday.

### DOC_09877 — Business

- Relevance score: **0.423**
- Lexical cosine score: **0.410** (original 0.358; synonym 0.513)
- Ollama cosine: **0.666**
- Why relevant: 95% raw lexical cosine 0.410 + 5% Ollama cosine 0.666; original query 0.358, best synonym 0.513 (discounted 20%); 100% concept coverage.

Article text:

> Stocks End Up as Oil Hits Record Over \$52  NEW YORK (Reuters) - U.S. stocks advanced on Wednesday as  record crude oil prices above \$52 a barrel boosted energy  stocks like Exxon Mobil Corp.&lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=XOM.N target=/stocks/quickinfo/fullquote"&gt;XOM.N&lt;/A&gt;.

### DOC_00843 — Business

- Relevance score: **0.420**
- Lexical cosine score: **0.408** (original 0.090; synonym 0.510)
- Ollama cosine: **0.635**
- Why relevant: 95% raw lexical cosine 0.408 + 5% Ollama cosine 0.635; original query 0.090, best synonym 0.510 (discounted 20%); 100% concept coverage.

Article text:

> S.E.C. Warns American Exchange Officials of Civil Charges The top three executives of the American Stock Exchange may face civil charges for failing to properly enforce the exchange's rules.

### DOC_03977 — Business

- Relevance score: **0.416**
- Lexical cosine score: **0.401** (original 0.401; synonym 0.338)
- Ollama cosine: **0.714**
- Why relevant: 95% raw lexical cosine 0.401 + 5% Ollama cosine 0.714; original query 0.401, best synonym 0.338 (discounted 20%); 100% concept coverage.

Article text:

> Stocks Seen Higher as Oil Eases Its Grip  NEW YORK (Reuters) - Stock futures pointed to a slightly  higher market open on Tuesday as crude oil prices eased for a  third day, giving hope to investors that costly oil was  loosening its grip on the stock market.

### DOC_03068 — Business

- Relevance score: **0.400**
- Lexical cosine score: **0.387** (original 0.338; synonym 0.483)
- Ollama cosine: **0.662**
- Why relevant: 95% raw lexical cosine 0.387 + 5% Ollama cosine 0.662; original query 0.338, best synonym 0.483 (discounted 20%); 100% concept coverage.

Article text:

> Blue Chip Stocks Fall, Techs Rise  NEW YORK (Reuters) - U.S. blue chip stocks were lower on  Friday after a profit warning from aluminum maker Alcoa Inc.   &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=AA.N target=/stocks/quickinfo/fullquote"&gt;AA.N&lt;/A&gt;, but technology stocks edged higher after a judge  rejected a government bid to block a takeover of PeopleSoft  Inc. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=PSFT.O target=/stocks/quickinfo/fullquote"&gt;PSFT.O&lt;/A&gt; by Oracle Corp.&lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=ORCL.O target=/stocks/quickinfo/fullquote"&gt;ORCL.O&lt;/A&gt;.

### DOC_07582 — Business

- Relevance score: **0.399**
- Lexical cosine score: **0.382** (original 0.382; synonym 0.267)
- Ollama cosine: **0.736**
- Why relevant: 95% raw lexical cosine 0.382 + 5% Ollama cosine 0.736; original query 0.382, best synonym 0.267 (discounted 20%); 100% concept coverage.

Article text:

> Stock market indicators turn positive as world oil prices retreat TORONTO (CP) - With oil prices receding, North American stock markets seem poised to advance Thursday, the last day of the financial third quarter for many corporations.

### DOC_08446 — Business

- Relevance score: **0.390**
- Lexical cosine score: **0.373** (original 0.373; synonym 0.244)
- Ollama cosine: **0.726**
- Why relevant: 95% raw lexical cosine 0.373 + 5% Ollama cosine 0.726; original query 0.373, best synonym 0.244 (discounted 20%); 100% concept coverage.

Article text:

> US markets flat US stocks closed near the unchanged mark on Monday as investors took a breath following significant gains in the market so far this month.

### DOC_04086 — Business

- Relevance score: **0.389**
- Lexical cosine score: **0.373** (original 0.326; synonym 0.466)
- Ollama cosine: **0.690**
- Why relevant: 95% raw lexical cosine 0.373 + 5% Ollama cosine 0.690; original query 0.326, best synonym 0.466 (discounted 20%); 100% concept coverage.

Article text:

> Stocks to Watch  ORACLE CORP. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=ORCL.O target=/stocks/quickinfo/fullquote"&gt;ORCL.O&lt;/A&gt;:

### DOC_08963 — Business

- Relevance score: **0.387**
- Lexical cosine score: **0.371** (original 0.324; synonym 0.464)
- Ollama cosine: **0.692**
- Why relevant: 95% raw lexical cosine 0.371 + 5% Ollama cosine 0.692; original query 0.324, best synonym 0.464 (discounted 20%); 100% concept coverage.

Article text:

> Stocks Open Lower; Intel, Oil Stocks Down  NEW YORK (Reuters) - U.S. stocks opened slightly lower on  Monday as chip maker Intel Corp. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=INTC.O target=/stocks/quickinfo/fullquote"&gt;INTC.O&lt;/A&gt; fell after a broker  downgrade, weakening technology shares, while a drop in crude  prices hurt energy companies such as Exxon Mobil Corp &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=XOM.N target=/stocks/quickinfo/fullquote"&gt;XOM.N&lt;/A&gt;.

### DOC_09284 — Business

- Relevance score: **0.381**
- Lexical cosine score: **0.366** (original 0.319; synonym 0.457)
- Ollama cosine: **0.673**
- Why relevant: 95% raw lexical cosine 0.366 + 5% Ollama cosine 0.673; original query 0.319, best synonym 0.457 (discounted 20%); 100% concept coverage.

Article text:

> Stocks Up on Sears Deal, But Gains Lag   NEW YORK (Reuters) - Stocks rose on Wednesday after news  of an \$11.5 billion retailing deal and solid earnings from  computer maker Hewlett-Packard Co. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=HPQ.N target=/stocks/quickinfo/fullquote"&gt;HPQ.N&lt;/A&gt;, but a rise in oil  prices caused stocks to trim gains.

## Global economy

Retrieved IDs: DOC_04294, DOC_05668, DOC_07168, DOC_05369, DOC_09870, DOC_08204, DOC_07322, DOC_01638, DOC_07663, DOC_06159

### DOC_04294 — Business

- Relevance score: **0.624**
- Lexical cosine score: **0.617** (original 0.617; synonym 0.000)
- Ollama cosine: **0.763**
- Why relevant: 95% raw lexical cosine 0.617 + 5% Ollama cosine 0.763; original query 0.617, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Can global economy recover in  #39;05? For quite sometime now, global economy has been under a lot of pressure. The war in Iraq, the US current account deficit and resulting falling dollar, oil deficit have all contributed to a slowdown in the global economy.

### DOC_05668 — Business

- Relevance score: **0.356**
- Lexical cosine score: **0.337** (original 0.337; synonym 0.000)
- Ollama cosine: **0.715**
- Why relevant: 95% raw lexical cosine 0.337 + 5% Ollama cosine 0.715; original query 0.337, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> IMF: World economy set for strongest growth in 30 years The global economy should register its strongest growth in 30 years in 2004 despite soaring oil prices, which are expected to restrain the US expansion a bit, the International Monetary Fund said Wednesday.

### DOC_07168 — Business

- Relevance score: **0.345**
- Lexical cosine score: **0.323** (original 0.323; synonym 0.000)
- Ollama cosine: **0.771**
- Why relevant: 95% raw lexical cosine 0.323 + 5% Ollama cosine 0.771; original query 0.323, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Guest Column Addressing Global Imbalances is Within the Realm of &lt;b&gt;...&lt;/b&gt; THE global economy is slowly recovering, and with it hopes for a sustained period of economic growth in all regions. South Africa #39;s economic future is tied to that of the rest of the world and for this reason 

### DOC_05369 — Business

- Relevance score: **0.330**
- Lexical cosine score: **0.314** (original 0.314; synonym 0.000)
- Ollama cosine: **0.649**
- Why relevant: 95% raw lexical cosine 0.314 + 5% Ollama cosine 0.649; original query 0.314, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Economy adds 114,000 jobs; four year job growth still negative On the campaign trail today, President Bush stressed that the economy  quot;is strong and getting stronger, quot; after the Labor Department released data showing that the economy gained 144,000 jobs in August.

### DOC_09870 — Business

- Relevance score: **0.293**
- Lexical cosine score: **0.273** (original 0.273; synonym 0.000)
- Ollama cosine: **0.678**
- Why relevant: 95% raw lexical cosine 0.273 + 5% Ollama cosine 0.678; original query 0.273, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Global Funds Offer Broad Exposure (AP) AP - With the U.S. economy likely to slow next year, many investors are looking to add more international exposure to their portfolios in hopes of winning higher returns. A number of global mutual funds offer what seems like easy one-stop shopping, but experts warn that all are not created equal.

### DOC_08204 — Business

- Relevance score: **0.289**
- Lexical cosine score: **0.271** (original 0.271; synonym 0.000)
- Ollama cosine: **0.630**
- Why relevant: 95% raw lexical cosine 0.271 + 5% Ollama cosine 0.630; original query 0.271, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Treasury Official Sees US Economy Spurt The US economy will expand by 4 percent this year, sustaining the recovery begun in 2002, a senior US Treasury official said Sunday.

### DOC_07322 — Business

- Relevance score: **0.274**
- Lexical cosine score: **0.256** (original 0.256; synonym 0.000)
- Ollama cosine: **0.621**
- Why relevant: 95% raw lexical cosine 0.256 + 5% Ollama cosine 0.621; original query 0.256, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Growth Rate of Economy Edged Higher Over Summer The economy picked up a little more speed during the summer quarter from July through September, expanding at a 3.7 percent annual rate, the government reported yesterday.

### DOC_01638 — Business

- Relevance score: **0.274**
- Lexical cosine score: **0.254** (original 0.254; synonym 0.000)
- Ollama cosine: **0.649**
- Why relevant: 95% raw lexical cosine 0.254 + 5% Ollama cosine 0.649; original query 0.254, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Economy Grows at 3.3 Percent Rate in 2Q (AP) AP - The U.S. economy grew at an annual rate of 3.3 percent in the spring, the government reported Wednesday. That was significantly better than a previous estimate but still the weakest showing in more than a year.

### DOC_07663 — Business

- Relevance score: **0.265**
- Lexical cosine score: **0.245** (original 0.245; synonym 0.000)
- Ollama cosine: **0.651**
- Why relevant: 95% raw lexical cosine 0.245 + 5% Ollama cosine 0.651; original query 0.245, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Expanding economy confirmed With the economy continuing to rank as a top factor in the upcoming election, the latest  quot;beige book quot; confirms that economic activity continued to expand through early October.

### DOC_06159 — Business

- Relevance score: **0.264**
- Lexical cosine score: **0.245** (original 0.245; synonym 0.000)
- Ollama cosine: **0.611**
- Why relevant: 95% raw lexical cosine 0.245 + 5% Ollama cosine 0.611; original query 0.245, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Oil price surge  #39;threatens global growth #39; The German finance minister, Hans Eichel, today warned that global growth would be at risk if oil prices remained at their current levels.
