# Retrieval examples

Minimum relevance threshold: **0.12**
Semantic retrieval enabled: **True**

Lexical matches score 95% raw TF-IDF cosine and 5% raw Ollama cosine; semantic-only matches score 20% raw Ollama cosine (scores are not probabilities). Lexical score is the maximum of original-query cosine and 80% of the best controlled-synonym cosine. Semantic-only candidates require Ollama cosine >= 0.600. AI/ML and stock-market queries also require an exact concept alias in the article.

## Artificial intelligence

Retrieved IDs: None

No sufficiently relevant articles found in the dataset.

## Machine learning

Retrieved IDs: None

No sufficiently relevant articles found in the dataset.

## Football

Retrieved IDs: DOC_158, DOC_043, DOC_055, DOC_114, DOC_067

### DOC_158 — Sports

- Relevance score: **0.205**
- Lexical cosine score: **0.184** (original 0.184; synonym 0.000)
- Ollama cosine: **0.612**
- Why relevant: 95% raw lexical cosine 0.184 + 5% Ollama cosine 0.612; original query 0.184, best synonym 0.000 (discounted 20%); 100% concept coverage.

Article text:

> Gloucester slows down Winthrop A sense of history is valuable, even in a football game. Gloucester has watched Winthrop's Anthony Fucillo walk all over the Northeastern Conference this season. Through eight games, Fucillo had thrown 11 touchdown passes and scored 87 points.

### DOC_043 — Sports

- Relevance score: **0.125**
- Lexical cosine score: **0.000** (original 0.000; synonym 0.000)
- Ollama cosine: **0.626**
- Why relevant: Ollama cosine 0.626; semantic-only candidates require cosine >= 0.600; 0% literal query-term coverage.

Article text:

> Fragile Arsenal need to shake off fallout from Old Trafford EIGHT days after the Game of the Decade gave way to the Battle of the Buffet before turning into a war of words between Arsenal and Manchester United 

### DOC_055 — Sports

- Relevance score: **0.122**
- Lexical cosine score: **0.000** (original 0.000; synonym 0.000)
- Ollama cosine: **0.609**
- Why relevant: Ollama cosine 0.609; semantic-only candidates require cosine >= 0.600; 0% literal query-term coverage.

Article text:

> Chelsea lay down the law on drugs as Mutu is shown door CHELSEA enforced a zero tolerance policy against drugs yesterday when they dismissed Adrian Mutu, the Romania striker, for gross misconduct after his positive test for cocaine.

### DOC_114 — Sports

- Relevance score: **0.121**
- Lexical cosine score: **0.000** (original 0.000; synonym 0.000)
- Ollama cosine: **0.606**
- Why relevant: Ollama cosine 0.606; semantic-only candidates require cosine >= 0.600; 0% literal query-term coverage.

Article text:

> United ends Arsenal #39;s streak Manchester United emerged triumphantly from an uncompromising Battle of the Titans to end Arsenal #39;s 49-match unbeaten English Premier League run with a 2-0 victory at Old Trafford on Sunday.

### DOC_067 — Sports

- Relevance score: **0.120**
- Lexical cosine score: **0.000** (original 0.000; synonym 0.000)
- Ollama cosine: **0.602**
- Why relevant: Ollama cosine 0.602; semantic-only candidates require cosine >= 0.600; 0% literal query-term coverage.

Article text:

> New England #39;s win streak hits 19 In a part of the country that is steeped in history, New England #39;s NFL-record, 19-game winning streak might not be recognized with the same reverence as Paul Revere #39;s midnight 

## Stock market

Retrieved IDs: DOC_099, DOC_035, DOC_101, DOC_185, DOC_070, DOC_182, DOC_150, DOC_015, DOC_045, DOC_075

### DOC_099 — Business

- Relevance score: **0.330**
- Lexical cosine score: **0.312** (original 0.250; synonym 0.390)
- Ollama cosine: **0.685**
- Why relevant: 95% raw lexical cosine 0.312 + 5% Ollama cosine 0.685; original query 0.250, best synonym 0.390 (discounted 20%); 100% concept coverage.

Article text:

> U.S. Stocks, Dollar and Bonds Fall  NEW YORK (Reuters) - U.S. stocks and bonds fell on Tuesday  as the dollar hit a record low against the euro.

### DOC_035 — Business

- Relevance score: **0.280**
- Lexical cosine score: **0.257** (original 0.257; synonym 0.165)
- Ollama cosine: **0.700**
- Why relevant: 95% raw lexical cosine 0.257 + 5% Ollama cosine 0.700; original query 0.257, best synonym 0.165 (discounted 20%); 100% concept coverage.

Article text:

> Company: Ameritrade Hldg Corp New With presidential election-related uncertainty safely in the past, retail investors have returned to the US stock market with gusto, and they #39;re likely to stay engaged, several trading companies said Friday.

### DOC_101 — Business

- Relevance score: **0.236**
- Lexical cosine score: **0.214** (original 0.171; synonym 0.268)
- Ollama cosine: **0.655**
- Why relevant: 95% raw lexical cosine 0.214 + 5% Ollama cosine 0.655; original query 0.171, best synonym 0.268 (discounted 20%); 100% concept coverage.

Article text:

> Stocks creep higher in New York NEW YORKUS blue-chip stocks ended barely higher yesterday as a spike in oil prices to record closing levels pared earlier gains and renewed concerns about the effect of high energy prices on consumer spending and corporate profits.

### DOC_185 — Business

- Relevance score: **0.185**
- Lexical cosine score: **0.164** (original 0.000; synonym 0.205)
- Ollama cosine: **0.574**
- Why relevant: 95% raw lexical cosine 0.164 + 5% Ollama cosine 0.574; original query 0.000, best synonym 0.205 (discounted 20%); 100% concept coverage.

Article text:

> Bond yields near 7-month lows NEW YORK (CNN/Money) - US Treasuries rallied early Monday, sending yields to their lowest levels in nearly seven months, as record high crude oil prices pressured equities.

### DOC_070 — Business

- Relevance score: **0.180**
- Lexical cosine score: **0.157** (original 0.126; synonym 0.196)
- Ollama cosine: **0.618**
- Why relevant: 95% raw lexical cosine 0.157 + 5% Ollama cosine 0.618; original query 0.126, best synonym 0.196 (discounted 20%); 100% concept coverage.

Article text:

> Trucking Firm Takes a Tumble Trucking stocks offer extremely attractive long-term valuations. What about SCS Transportation?

### DOC_182 — Business

- Relevance score: **0.175**
- Lexical cosine score: **0.155** (original 0.000; synonym 0.193)
- Ollama cosine: **0.560**
- Why relevant: 95% raw lexical cosine 0.155 + 5% Ollama cosine 0.560; original query 0.000, best synonym 0.193 (discounted 20%); 100% concept coverage.

Article text:

> Rejecting Rite Aid Shares of drugstore chain Rite Aid (NYSE: RAD) needed some bandages and maybe a smear of soothing ointment this morning as they were scraped by investors for a 13 drop.

### DOC_150 — Business

- Relevance score: **0.159**
- Lexical cosine score: **0.136** (original 0.000; synonym 0.169)
- Ollama cosine: **0.602**
- Why relevant: 95% raw lexical cosine 0.136 + 5% Ollama cosine 0.602; original query 0.000, best synonym 0.169 (discounted 20%); 100% concept coverage.

Article text:

> China Resources To Issue 57.97M Shrs For Supermarket Buys HONG KONG (Dow Jones)--China Resources Enterprise Ltd. (0291.HK) said it will issue 57.97 million new shares to its parent China Resources (Holdings) Co.

### DOC_015 — Business

- Relevance score: **0.150**
- Lexical cosine score: **0.122** (original 0.098; synonym 0.153)
- Ollama cosine: **0.683**
- Why relevant: 95% raw lexical cosine 0.122 + 5% Ollama cosine 0.683; original query 0.098, best synonym 0.153 (discounted 20%); 100% concept coverage.

Article text:

> Oracle acquisition of PeopleSoft leads flurry of deals NEW YORK (CBS.MW) -- US stocks closed higher Monday, with the Dow Jones Industrial Average ending at its best level in more than nine months amid better-than-expected economic data and merger-related optimism.

### DOC_045 — Business

- Relevance score: **0.149**
- Lexical cosine score: **0.125** (original 0.100; synonym 0.156)
- Ollama cosine: **0.618**
- Why relevant: 95% raw lexical cosine 0.125 + 5% Ollama cosine 0.618; original query 0.100, best synonym 0.156 (discounted 20%); 100% concept coverage.

Article text:

> Online bidding firms seek bounce from insurance industry scandal Customers in search of a cheap airfare, antiques or a stock trade can scan the Web for good deals. But when it comes time for companies to buy group insurance policies, they #39;ve largely 

### DOC_075 — Business

- Relevance score: **0.149**
- Lexical cosine score: **0.127** (original 0.102; synonym 0.159)
- Ollama cosine: **0.569**
- Why relevant: 95% raw lexical cosine 0.127 + 5% Ollama cosine 0.569; original query 0.102, best synonym 0.159 (discounted 20%); 100% concept coverage.

Article text:

> Sprint Near Deal to Buy Nextel -Sources (Reuters) Reuters - Sprint Corp. is close to\an agreement to buy Nextel Communications Inc. for about  #36;35\billion in a mostly stock deal that would combine the No. 3 and

## Global economy

Retrieved IDs: DOC_010, DOC_162, DOC_128, DOC_058

### DOC_010 — Business

- Relevance score: **0.253**
- Lexical cosine score: **0.235** (original 0.235; synonym 0.000)
- Ollama cosine: **0.588**
- Why relevant: 95% raw lexical cosine 0.235 + 5% Ollama cosine 0.588; original query 0.235, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Economy builds steam in KC Fed district The economy continued to strengthen in September and early October in the Great Plains and Rocky Mountain regions covered by the Tenth Federal Reserve District, the Federal Reserve Bank of Kansas City said Wednesday.

### DOC_162 — Business

- Relevance score: **0.149**
- Lexical cosine score: **0.129** (original 0.129; synonym 0.000)
- Ollama cosine: **0.523**
- Why relevant: 95% raw lexical cosine 0.129 + 5% Ollama cosine 0.523; original query 0.129, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> Lehman Brothers Names Christopher M. O #39;Meara Chief Financial &lt;b&gt;...&lt;/b&gt; NEW YORK, Nov. 29 /PRNewswire-FirstCall/ -- Lehman Brothers, the global investment bank, today announced that Christopher M. O #39;Meara, 43, has been named Chief Financial Officer.

### DOC_128 — Business

- Relevance score: **0.140**
- Lexical cosine score: **0.117** (original 0.117; synonym 0.000)
- Ollama cosine: **0.579**
- Why relevant: 95% raw lexical cosine 0.117 + 5% Ollama cosine 0.579; original query 0.117, best synonym 0.000 (discounted 20%); 50% concept coverage.

Article text:

> US manufacturing activity picks up, construction surges to record &lt;b&gt;...&lt;/b&gt; US manufacturing activity remained strong in September and construction spending surged to a record high in August, according to a pair of reports issued Friday that provided an optimistic look at the sturdiness of the economy.

### DOC_058 — Business

- Relevance score: **0.124**
- Lexical cosine score: **0.000** (original 0.000; synonym 0.000)
- Ollama cosine: **0.618**
- Why relevant: Ollama cosine 0.618; semantic-only candidates require cosine >= 0.600; 0% literal query-term coverage.

Article text:

> Weak industrial output weighs on British growth (AFP) AFP - Britain's industrial sector appears to have been a bigger drag on overall economic growth in the third quarter than was first assumed.
