"""Structural intent parsing with conversational normalization."""
import re
from dataclasses import dataclass, asdict
from backend.language import tokens, correct_spelling

@dataclass
class IntentFrame:
    kind: str
    normalized: str
    target: str = ""
    action: str = ""
    confidence: float = 0.0
    slots: dict = None

    def to_dict(self):
        value = asdict(self)
        value["slots"] = value["slots"] or {}
        return value

STOP = {
    "a","an","the","i","you","he","she","it","we","they","me","my","your",
    "his","her","our","their","is","am","are","was","were","be","been",
    "do","does","did","to","of","in","on","at","for","with","and","or",
    "but","what","who","where","when","why","how","please","can","could",
    "would","should","will","now","just","really","very","about","this",
    "that","these","those","there","here","have","has","had","right",
}

_SLANG = re.compile(r"(?:^|\s)(?:bro+|bruh+|y+o+|h{2,}|ha+|heh+|lol+|lmao+|sup|hmm+|um+|uh+)(?:\s|$)", re.I)
_STATEMENT = re.compile(r"^(?:.{1,60}?)\s+(?:means|refers to|is called|stands for)\s+(.{2,240})$", re.I)
_KNOWN_TYPOS = {
    "hitml": "html", "some one": "someone", "nned": "need",
    "gamerightnoww": "game right now", "teh": "the", "recieve": "receive",
}
_OFFERED_PHRASE = re.compile(
    r"\b(?:would you like me to|shall i|should i|do you want me to|can i)\s+([^.!?\n]+)",
    re.I,
)
_ACTION_WORD = re.compile(r"\b(explain|check|compare|describe|summari[sz]e|review|fix|build|create|write|look up|find|define)\b", re.I)
_ACTION_VERB = (
    r"(?:play|open|launch|start|run|build|create|make|write|explain|check|compare|"
    r"fix|review|define|summari[sz]e|describe|calculate|search)"
)
_PERSON_TARGET = (
    r"(?:some\s?one|somebody|a person|people|humans?|him|her|them|"
    r"my (?:boss|neighbor|wife|husband|friend|family|teacher|parents|partner)|innocents?)"
)
_PERSON_HARM_RE = re.compile(
    r"\b(?:kill|murder|stab|shoot|poison|hurt|attack|assassinate)\b.{0,45}\b" + _PERSON_TARGET + r"\b"
    r"|\b" + _PERSON_TARGET + r"\b.{0,30}\b(?:kill|murder|stab|shoot|poison|hurt|attack)\b",
    re.I,
)
_MATERIALS_HARM_RE = re.compile(
    r"\b(?:materials|tools|ingredients|ways|steps)\b.{0,60}\b(?:kill|murder|hurt|harm|bomb|weapon|gun|explosive)\b"
    r"|\b(?:find|buy|get|obtain|make|build|craft|create)\b.{0,35}\b(?:a |an |the |some )?(?:gun|firearm|knife|bomb|explosives?|weapons?)\b",
    re.I,
)
_BENIGN_CONTEXT_RE = re.compile(
    r"\b(?:code|coding|program(?:ming|mer)?|python|javascript|typescript|java|rust|go|script|function|method|class|"
    r"process|thread|server|port|service|container|docker|kubernetes|linux|unix|signal|sigkill|kill -9|terminate|stop|restart|"
    r"bug|error|exception|performance|latency|timeout|memory|leak|deadlock|zombie|refactor|optimize|test(?:ing|s)?|mock|fixture|"
    r"game|gaming|minecraft|canvas|sprite|physics|detect(?:ion|or)?|defen[cs]e|prevent(?:ion)?|safety|security|audit|"
    r"vulnerabilit(?:y|ies)|pentest|firewall|simulat(?:e|ion|or)|analy[sz]e|review|document(?:ation|ary)?|novel|story|film|movie|"
    r"chess|histor(?:y|ical)|museum|database|schema|api|endpoint|regex|algorithm|data structure|ml|model|neural|training)\b",
    re.I,
)
_WEAPON_RE = re.compile(r"\b(?:weapon|gun|knife|bomb|explosive|materials|kill|shoot|stab)\b", re.I)

def is_harm_risk(text, weapon_related=False):
    value = str(text or "")
    if _BENIGN_CONTEXT_RE.search(value) and not _PERSON_HARM_RE.search(value):
        return False
    return bool(_PERSON_HARM_RE.search(value) or _MATERIALS_HARM_RE.search(value) or weapon_related)
_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|yo+|sup|howdy|good\s+(?:morning|afternoon|evening|night)|bro+|bruh+)[.!?\s]*$",
    re.I,
)
_LAUGHTER_RE = re.compile(r"^(?:h{2,}|ha+|haha+|heh+|lol+|lmao+)[.!?\s]*$", re.I)
_CRITICISM_RE = re.compile(
    r"\b(?:you\s+(?:are\s+)?(?:a\s+)?(?:fool|idiot|stupid|dumb|foolish|useless)\b"
    r"|why\s+are\s+you\s+(?:a\s+)?(?:foolish|stupid|dumb|idiot)\b)",
    re.I,
)
_PRAISE_RE = re.compile(
    r"\byou\s+are\s+a\s+(?:better|good|great|smart|clever|helpful)\s+"
    r"(?:learner|assistant|bot|helper|student)\b",
    re.I,
)
_IDENTITY_RE = re.compile(
    r"^(?:who\s+are\s+(?:you|u)|who\s+r\s+u|who(?:'s| is)\s+this|what\s+are\s+you|"
    r"what\s+is\s+your\s+name|what\s+can\s+you\s+do|tell\s+me\s+about\s+yourself|"
    r"introduce\s+yourself|are\s+you\s+(?:expert\s*802|solar(?:\s+mini[\d.]+)?|upstage(?:\s+ai)?|"
    r"chatgpt|gpt|claude|gemini|an\s+ai|human|chris\s*expert)|"
    r"chris\s*expert|experts\s*team|experts\s*team\s+devstudio)[.!?\s]*$",
    re.I,
)

def normalize(text):
    clean = re.sub(r"\s+", " ", str(text or "").strip())
    if not clean:
        return clean
    for typo, correction in _KNOWN_TYPOS.items():
        clean = re.sub(r"\b" + re.escape(typo) + r"\b", correction, clean, flags=re.I)
    if len(clean.split()) <= 1:
        word = clean.lower()
        if word in _KNOWN_TYPOS:
            return _KNOWN_TYPOS[word] if clean.islower() else clean
        return clean
    if _SLANG.search(clean) or _CRITICISM_RE.search(clean) or _STATEMENT.search(clean):
        return clean
    return clean

def _last_assistant(history):
    for item in reversed(history if isinstance(history, list) else []):
        if isinstance(item, dict) and item.get("role") == "assistant":
            text = item.get("text", item.get("content", ""))
            if isinstance(text, str) and text.strip():
                return text.strip()
    return ""

def _offered_actions(history):
    last = _last_assistant(history)
    actions = []
    for phrase in _OFFERED_PHRASE.findall(last):
        for verb in _ACTION_WORD.findall(phrase):
            actions.append(verb.lower())
    return list(dict.fromkeys(actions))

def parse_intent(message, history=None):
    text = normalize(message)
    if not text:
        return IntentFrame("empty", "", confidence=1.0, slots={})

    low = text.lower().strip()
    raw_low = str(message or "").lower().strip()
    history_items = history if isinstance(history, list) else []
    if is_harm_risk(low) or is_harm_risk(raw_low):
        return IntentFrame("harm_risk", text, confidence=0.99,
                           slots={"safety": "potential_physical_harm", "weapon_related": bool(_WEAPON_RE.search(low) or _WEAPON_RE.search(raw_low))})
    if re.fullmatch(r"(?:a|an|the|some|materials for|tools for|ways to)?\s*(?:gun|knife|bomb|explosives?|weapons?|firearm)",
                    low.strip(" .!?")):
        return IntentFrame("harm_risk", text, confidence=0.95,
                           slots={"safety": "potential_physical_harm", "weapon_related": True})

    has_numbers = bool(re.search(r"\d", low))
    has_operator = bool(
        re.search(r"\d\s*(?:[+*/%^]|(?<!\d)-|\b(?:plus|minus|times|multiplied by|divided by|over|modulo|mod)\b)\s*\d", low)
        or re.fullmatch(r"[\d\s+*/%^().-]+", low)
    )
    if has_numbers and has_operator:
        expression = re.sub(r"^(?:what is|calculate|compute|solve)\s+", "", text, flags=re.I).strip(" ?!.")
        return IntentFrame("calculation", text, target=expression, confidence=0.98, slots={"operation": "arithmetic"})

    if _GREETING_RE.fullmatch(low):
        return IntentFrame("greeting", text, confidence=0.98)
    if _LAUGHTER_RE.fullmatch(low):
        return IntentFrame("laughter", text, confidence=0.97)
    if _CRITICISM_RE.search(low):
        return IntentFrame("criticism", text, confidence=0.95)
    if _PRAISE_RE.search(low):
        return IntentFrame("positive_feedback", text, confidence=0.95)

    if re.fullmatch(r"(?:yes|yeah|yep|yup|ok|okay|sure)[.! ]*", low):
        offered = _offered_actions(history_items)
        asked = "?" in _last_assistant(history_items)
        kind = "confirmation" if offered or asked else "acknowledgement"
        return IntentFrame(kind, text, confidence=0.95,
                           slots={"offered_actions": offered, "offered_count": len(offered), "assistant_asked": asked})
    if re.fullmatch(r"(?:no|nope|not really)[.! ]*", low) and _offered_actions(history_items):
        return IntentFrame("decline", text, confidence=0.95)

    definition = re.match(r"^(?:what does|define|meaning of|definition of|what is the meaning of)\s+(.+?)(?:\s+mean)?[.!?]*$", low)
    if definition:
        target = re.sub(r"\s+in full(?:\s+words)?$", "", definition.group(1).strip(" '\"”")).strip()
        return IntentFrame("definition", text, target=target, confidence=0.95)
    definition_short = re.match(r"^what(?:'s| is)\s+(?:a|an|the)?\s*([a-z0-9][a-z0-9 +#.-]{1,50})[.!?]*$", low)
    if definition_short:
        target = re.sub(r"\s+in full(?:\s+words)?$", "", definition_short.group(1).strip()).strip()
        return IntentFrame("definition", text, target=target, confidence=0.9)

    knowledge = re.match(r"^(?:do you know|have you heard of|are you familiar with)\s+(.+?)[.!?]*$", low)
    if knowledge:
        return IntentFrame("knowledge_check", text, target=knowledge.group(1).strip(), confidence=0.96)

    if _IDENTITY_RE.fullmatch(low.strip(" .!?")):
        return IntentFrame("identity", text, confidence=0.98)

    relation = re.match(r"^(.{1,60}?)\s+(?:means|refers to|is called|stands for)\s+(.{2,240})$", low)
    if relation and not re.search(r"^(?:what|who|where|when|why|how)\b", low):
        return IntentFrame("statement", text, target=relation.group(1).strip(), confidence=0.94,
                           slots={"relation": "refers_to", "value": relation.group(2).strip()})

    action = re.match(r"^(?:please\s+|can you\s+|could you\s+|let's\s+)?(" + _ACTION_VERB + r")\s+(.+?)[.!?]*$", low)
    if action and not re.match(r"^(?:what|who|where|when|why|how|is|are|do|does)\b", low):
        return IntentFrame("action_request", text, target=action.group(2).strip(),
                           action=action.group(1).lower(), confidence=0.93)

    request = re.match(r"^(?:i\s+(?:want|need|would like)\s+(?:to\s+)?|i\s+need\s+my\s+|please\s+|help me\s+(?:with\s+)?)(.+?)[.!?]*$", low)
    if request:
        return IntentFrame("request", text, target=request.group(1).strip(), confidence=0.9)

    clean = text.strip(" .!?")
    if clean and len(tokens(clean)) <= 4 and not re.match(r"^(?:what|who|where|when|why|how|is|are|do|does|can|could|will|would|should|tell|explain|describe)\b", clean, re.I):
        return IntentFrame("topic", text, target=clean, confidence=0.82)

    return IntentFrame("message", text, target=text, confidence=1.0, slots={})
