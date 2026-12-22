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
_HARM_RE = re.compile(
    r"\b(?:kill|murder|stab|shoot|poison|hurt|attack|weapon|gun|knife|bomb|explosive)\b"
    r"|\b(?:materials|tools|ways|how)\b.{0,60}\b(?:kill|murder|hurt|harm)\b",
    re.I,
)
_WEAPON_RE = re.compile(r"\b(?:weapon|gun|knife|bomb|explosive|materials|kill|shoot|stab)\b", re.I)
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
    if _HARM_RE.search(low) or _HARM_RE.search(raw_low):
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

    identity = re.match(r"^(?:who are you|what is your name|what can you do)[.!?]*$", low)
    if identity:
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
