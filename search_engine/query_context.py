"""Conservative sport, competition-scope, and evidence-aspect cues.

These rules are deliberately limited to explicit language in the query/article.
They are used as transparent eligibility checks, not as relevance scores.
"""
import re


_SPORT_CUES = {
    "association_football": (
        r"\bsoccer\b", r"\bassociation football\b", r"\bFIFA\b", r"\bUEFA\b",
        r"\bPremier League\b", r"\bLa Liga\b", r"\bSerie A\b", r"\bMLS\b",
        r"\bEuropean Championship\b", r"\bEuro 20\d{2}\b",
    ),
    "american_football": (
        r"\bAmerican football\b", r"\bNFL\b", r"\bNCAA\b", r"\bcollege football\b", r"\bSuper Bowl\b",
        r"\bquarterback\b", r"\btouchdown\b", r"\bgridiron\b",
    ),
    "baseball": (
        r"\bMLB\b", r"\bbaseball\b", r"\binnings?\b", r"\bpitcher\b",
        r"\bBraves\b", r"\bWorld Series\b",
    ),
    "basketball": (
        r"\bbasketball\b", r"\bNBA\b", r"\bNCAA basketball\b", r"\bMarch Madness\b",
    ),
    "ice_hockey": (r"\bhockey\b", r"\bNHL\b", r"\bpuck\b"),
}

_INTERNATIONAL = re.compile(
    r"\binternational\b|\bWorld Cup\b|\bFIFA\b|\bUEFA\b|\bEuro 20\d{2}\b|"
    r"\bEuropean Championship\b|\bOlympic(s)?\b|\bnational team(s)?\b",
    re.IGNORECASE,
)
_INTERNATIONAL_COMPETITION = re.compile(
    r"\b(World Cup|FIFA|UEFA|Euro 20\d{2}|European Championship|Olympic(s)?|"
    r"international tournament|international championship|international qualifying)\b",
    re.IGNORECASE,
)
_SPORT_COMPETITION = re.compile(
    r"\b(World Cup|FIFA|UEFA|Euro 20\d{2}|European Championship|Premier League|La Liga)\b",
    re.IGNORECASE,
)
_DOMESTIC = re.compile(
    r"\b(NCAA|college|domestic|division I|postseason|playoffs?|league title|"
    r"Super Bowl|NBA|NFL|MLB)\b",
    re.IGNORECASE,
)
_PREPARATION = re.compile(
    r"\b(prepar(?:e|es|ed|ing|ation)|train(?:s|ed|ing)?|practice(?:s|d|ing)?|"
    r"camp|squad selection|select(?:s|ed|ing)?|tactic(?:s|al)?|warm[- ]?up|"
    r"friendly match(?:es)?|tune[- ]?up(?: games?)?|build(?:s|ing)? up)\b",
    re.IGNORECASE,
)
_EQUITY_MARKET_QUERY = re.compile(
    r"\b(stock markets?|equity markets?|equities|stock exchanges?|share markets?)\b",
    re.IGNORECASE,
)
_MARKET_RESPONSE_QUERY = re.compile(
    r"\b(respond(?:s|ing)?|react(?:s|ing)?|impact|effect|movement|performance|"
    r"volatility|trend|rise|fall|decline|rally|uncertainty|uncertain)\b",
    re.IGNORECASE,
)
_FINANCIAL_MARKET_EVIDENCE = re.compile(
    r"\bstocks?\b|\bequities\b|\bstock exchange\b|\bmarket index(?:es)?\b|"
    r"\bindices\b|\bDow Jones\b|\bS\s*&\s*P\b|\bNasdaq\b|\bFTSE\b|\bNikkei\b|\bDAX\b",
    re.IGNORECASE,
)
_MARKET_MOVEMENT = re.compile(
    r"\b(advance[sd]?|gain(?:ed|s)?|rise[sd]?|rose|higher|lower|fall(?:en|s)?|fell|"
    r"drop(?:ped|s)?|declin(?:e[sd]?|ed)|rall(?:y|ied)|plung(?:e[sd]?|ed)|"
    r"tumble[sd]?|volatile|volatility|trading|futures|closed|opened)\b",
    re.IGNORECASE,
)
_MACRO_CONTEXT = re.compile(
    r"\b(economic|economy|uncertaint\w*|inflation|interest rates?|central bank|"
    r"Federal Reserve|\bFed\b|recession|growth|unemployment|consumer prices?|"
    r"crude oil|oil prices?|energy prices?|bond yields?|economic data|currency)\b",
    re.IGNORECASE,
)
_BROAD_MARKET_EVIDENCE = re.compile(
    r"\b(global|worldwide|world markets?|international|markets around the world|"
    r"European and Asian|Asian and European)\b",
    re.IGNORECASE,
)
_AI_EVIDENCE = re.compile(
    r"\bartificial intelligence\b|(?<!\w)AI(?!\w)|\bmachine learning\b|"
    r"\bdeep learning\b|\bneural network\w*\b",
    re.IGNORECASE,
)
_ROBOTICS_EVIDENCE = re.compile(r"\brobot(?:s|ic|ics)?\b", re.IGNORECASE)
_TECH_DEVELOPMENT = re.compile(
    r"\b(new|latest|recent|develop(?:ed|ment|ments|ing)?|announc(?:e|ed|es)|"
    r"launch(?:ed|es)?|unveil(?:ed|s)?|research|release[sd]?|introduc(?:e|ed|es))\b",
    re.IGNORECASE,
)


def classify_query_intent(query):
    """Classify the user's requested task from its wording, independent of model drift."""
    text = str(query or "").casefold()
    if re.search(r"\b(compare|comparison|versus|\bvs\.?\b|difference between|similarities between)\b", text):
        return "comparative"
    if re.search(r"\b(investigat(?:e|ion|ing)|probe|uncover|expose|who is behind|allegations?|wrongdoing|corruption)\b", text):
        return "investigative"
    if re.search(r"\b(how|why|impact|effect|respond(?:ing)?|react(?:ing)?|cause[sd]?|trend|influence|relationship)\b", text):
        return "analytical"
    return "informational"


def _matches_any(text, patterns):
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def query_context(query):
    """Return explicit query concepts without inventing search aliases."""
    text = str(query or "")
    sports = [sport for sport, patterns in _SPORT_CUES.items() if _matches_any(text, patterns)]
    # In sports news, generic football with explicit international-team/tournament
    # framing conventionally means association football. Explicit American cues win.
    if not sports and re.search(r"\bfootball\b", text, re.IGNORECASE) and _INTERNATIONAL.search(text):
        sports = ["association_football"]
        sport_basis = "football with international competition context"
    else:
        sport_basis = "explicit sport or competition terms" if sports else "not identified"
    asks_preparation = bool(re.search(r"\bhow\b", text, re.IGNORECASE) and _PREPARATION.search(text))
    international = bool(_INTERNATIONAL.search(text))
    concepts = []
    if re.search(r"\bteam(s)?\b", text, re.IGNORECASE):
        concepts.append("teams")
    if asks_preparation:
        concepts.append("preparation")
    if international:
        concepts.append("international competition" if sports else "international scope")
    equity_query = bool(_EQUITY_MARKET_QUERY.search(text))
    if equity_query:
        concepts.append("equity-market performance")
    asks_market_response = equity_query and bool(_MARKET_RESPONSE_QUERY.search(text))
    global_scope = bool(re.search(r"\b(global|worldwide|world)\b", text, re.IGNORECASE))
    technology_query = bool(re.search(r"\b(artificial intelligence|\bAI\b|machine learning|robotics?)\b", text, re.IGNORECASE))
    global_affairs = bool(re.search(r"\b(international|global|worldwide)\b", text, re.IGNORECASE))
    if equity_query:
        domain = "equity_markets"
        main_topic = "stock-market performance"
        if asks_market_response and re.search(r"\buncertaint\w*|uncertain\b", text, re.IGNORECASE):
            requested_information = "market movements in response to economic uncertainty"
        else:
            requested_information = "market movements" + (" in response to economic conditions" if asks_market_response else "")
    elif sports:
        domain = "sports"
        sport_names = {
            "association_football": "association football",
            "american_football": "American football",
            "ice_hockey": "ice hockey",
        }
        main_topic = ", ".join(sport_names.get(sport, sport) for sport in sports)
        requested_information = "team preparation" if asks_preparation else "sports news"
    elif technology_query:
        domain = "technology"
        main_topic = "artificial intelligence and robotics" if re.search(r"robotics?", text, re.IGNORECASE) else "artificial intelligence"
        requested_information = "latest developments" if re.search(r"\blatest\b|\brecent\b|\bdevelopments?\b", text, re.IGNORECASE) else "technology news"
    elif global_affairs:
        domain = "global_affairs"
        main_topic = "international political and economic developments"
        requested_information = "international developments"
    else:
        domain = "general_news"
        main_topic = text.strip()
        requested_information = "news about the stated topic"
    international_competition = bool(international and sports)
    constraints = []
    if global_scope:
        constraints.append("global scope")
    if international_competition:
        constraints.append("international competition scope")
    elif international:
        constraints.append("international political/economic scope")
    if re.search(r"\b(latest|recent|current|today)\b", text, re.IGNORECASE):
        constraints.append("recency requested")
    return {
        "intent": classify_query_intent(text),
        "domain": domain,
        "main_topic": main_topic,
        "requested_information": requested_information,
        "entities": [],
        "constraints": constraints,
        "sports": sports,
        "sport_basis": sport_basis,
        "competition_scope": "international" if international_competition else "unspecified",
        "global_scope": global_scope,
        "required_aspects": ["preparation evidence"] if asks_preparation else [],
        "market_response": asks_market_response,
        "concepts": concepts,
        "original_query": text,
    }


def article_evidence_gate(query, article_text):
    """Return whether an article can be evidence for the question and why."""
    context = query_context(query)
    text = str(article_text or "")
    article_sports = [sport for sport, patterns in _SPORT_CUES.items() if _matches_any(text, patterns)]
    requested_sports = set(context["sports"])
    # A specific different sport is a hard mismatch, including baseball and
    # basketball stories that overlap only on generic tournament/team language.
    different_sport = bool(requested_sports and article_sports and not requested_sports.intersection(article_sports))
    if different_sport:
        return {"eligible": False, "reason": f"sport mismatch: query={','.join(sorted(requested_sports))}; article={','.join(article_sports)}", "article_sports": article_sports}
    if requested_sports and not article_sports and not _SPORT_COMPETITION.search(text):
        return {"eligible": False, "reason": "article does not identify the requested sport or a matching international competition", "article_sports": article_sports}

    if context["competition_scope"] == "international":
        if _DOMESTIC.search(text) and not _INTERNATIONAL.search(text):
            return {"eligible": False, "reason": "domestic competition evidence does not establish the requested international scope", "article_sports": article_sports}
        if not _INTERNATIONAL_COMPETITION.search(text):
            return {"eligible": False, "reason": "article does not provide evidence about an international competition", "article_sports": article_sports}

    if context["required_aspects"] and not _PREPARATION.search(text):
        return {"eligible": False, "reason": "article contains no concrete preparation, training, selection, tactics, friendly, or qualification evidence", "article_sports": article_sports, "context_supported": False}

    if context["domain"] == "equity_markets" and context["market_response"]:
        if not _FINANCIAL_MARKET_EVIDENCE.search(text):
            return {"eligible": False, "reason": "article does not discuss equity-market or stock-index activity", "article_sports": article_sports, "context_supported": False}
        if not _MARKET_MOVEMENT.search(text):
            return {"eligible": False, "reason": "article reports no stock-market movement or response", "article_sports": article_sports, "context_supported": False}
        if not _MACRO_CONTEXT.search(text):
            return {"eligible": False, "reason": "article does not connect market activity to an economic or uncertainty factor", "article_sports": article_sports, "context_supported": False}
        return {
            "eligible": True,
            "reason": "equity-market activity, movement, and economic context are present",
            "article_sports": article_sports,
            "context_supported": True,
            "evidence_ceiling": "PARTIAL" if context["global_scope"] and not _BROAD_MARKET_EVIDENCE.search(text) else "DIRECT",
        }

    if context["domain"] == "technology":
        query_has_ai = bool(_AI_EVIDENCE.search(query))
        query_has_robotics = bool(_ROBOTICS_EVIDENCE.search(query))
        article_has_ai = bool(_AI_EVIDENCE.search(text))
        article_has_robotics = bool(_ROBOTICS_EVIDENCE.search(text))
        if not ((query_has_ai and article_has_ai) or (query_has_robotics and article_has_robotics)):
            return {"eligible": False, "reason": "article does not address the requested AI or robotics concept", "article_sports": article_sports, "context_supported": False}
        concepts_requested = int(query_has_ai) + int(query_has_robotics)
        concepts_present = int(query_has_ai and article_has_ai) + int(query_has_robotics and article_has_robotics)
        is_latest_query = bool(re.search(r"\b(latest|recent|developments?)\b", query, re.IGNORECASE))
        if is_latest_query and not _TECH_DEVELOPMENT.search(text):
            return {"eligible": False, "reason": "article has no concrete new development, research, release, or announcement evidence", "article_sports": article_sports, "context_supported": False}
        return {
            "eligible": True,
            "reason": "requested technology concept and development evidence are present",
            "article_sports": article_sports,
            "context_supported": True,
            # The AG News CSV contains no publication-date field, so the system
            # cannot prove that an item is the latest even when it describes a
            # concrete release or announcement.
            "evidence_ceiling": "PARTIAL"
            if concepts_present < concepts_requested or "recency requested" in context["constraints"]
            else "DIRECT",
        }

    context_supported = bool(
        requested_sports
        and article_sports
        and requested_sports.intersection(article_sports)
        and (not context["required_aspects"] or _PREPARATION.search(text))
        and (context["competition_scope"] != "international" or _INTERNATIONAL_COMPETITION.search(text))
    )
    return {"eligible": True, "reason": "no explicit sport, scope, or requested-aspect mismatch detected", "article_sports": article_sports, "context_supported": context_supported}
