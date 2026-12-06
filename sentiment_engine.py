"""
Customer Sentiment Analyzer — Core NLP Sentiment Engine.

Provides lexicon + rule-based sentiment classification (Positive, Negative, Neutral)
with negation handling, intensifier/diminisher scaling, contrast-clause weighting,
emoji/emphasis signals, aspect-based sentiment extraction, and token-level highlights.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from typing import Any


# Curated sentiment lexicon: word/phrase -> polarity (-4.0 to +4.0)
POSITIVE_WORDS: dict[str, float] = {
    # Strong positive
    "amazing": 3.2, "awesome": 3.1, "outstanding": 3.4, "exceptional": 3.4,
    "phenomenal": 3.5, "fantastic": 3.2, "wonderful": 3.0, "brilliant": 3.1,
    "excellent": 3.2, "superb": 3.3, "perfect": 3.4, "perfection": 3.4,
    "flawless": 3.4, "incredible": 3.2, "marvelous": 3.1, "extraordinary": 3.3,
    "delightful": 2.9, "spectacular": 3.2, "best": 3.0, "favorite": 2.7,
    "favourite": 2.7, "love": 2.9, "loved": 2.9, "loves": 2.8, "loving": 2.6,
    "adore": 3.0, "thrilled": 3.1, "ecstatic": 3.3, "obsessed": 2.4,
    "masterpiece": 3.4, "lifesaver": 3.0, "gamechanger": 3.0, "unbeatable": 3.1,
    # Moderate positive
    "great": 2.5, "good": 1.9, "nice": 1.7, "solid": 1.9, "impressive": 2.4,
    "impressed": 2.4, "happy": 2.3, "pleased": 2.1, "satisfied": 2.0,
    "satisfying": 2.1, "enjoy": 2.1, "enjoyed": 2.2, "enjoyable": 2.1,
    "recommend": 2.3, "recommended": 2.4, "recommends": 2.2, "reliable": 2.2,
    "sturdy": 2.1, "durable": 2.2, "comfortable": 2.1, "comfy": 2.0,
    "smooth": 1.8, "smoothly": 1.9, "fast": 1.7, "quick": 1.6, "quickly": 1.6,
    "responsive": 1.9, "intuitive": 2.1, "easy": 1.7, "effortless": 2.3,
    "effortlessly": 2.3, "clean": 1.5, "sleek": 2.0, "stylish": 2.0,
    "beautiful": 2.6, "gorgeous": 2.7, "stunning": 2.8, "elegant": 2.3,
    "crisp": 1.8, "vibrant": 2.0, "bright": 1.5, "quiet": 1.6, "silent": 1.7,
    "helpful": 2.1, "friendly": 2.0, "polite": 1.9, "courteous": 2.0,
    "prompt": 1.9, "affordable": 1.9, "reasonable": 1.5, "worth": 1.8,
    "valuable": 2.0, "useful": 1.8, "handy": 1.7, "effective": 2.0,
    "efficient": 2.0, "accurate": 1.9, "precise": 2.0, "consistent": 1.8,
    "premium": 2.1, "authentic": 1.8, "genuine": 1.8, "fresh": 1.6,
    "refreshing": 1.9, "cozy": 1.9, "soft": 1.4, "lightweight": 1.5,
    "compact": 1.4, "convenient": 1.9, "practical": 1.6, "versatile": 1.9,
    "seamless": 2.3, "seamlessly": 2.3, "snappy": 1.9, "brighten": 1.7,
    "brightened": 1.8, "exceeded": 2.5, "wow": 2.5, "stellar": 2.9,
    "terrific": 2.8, "fabulous": 2.8, "pleasant": 1.9, "pleasantly": 2.0,
    "glad": 1.9, "grateful": 2.2, "thankful": 2.1, "thanks": 1.5,
    "thank": 1.4, "appreciate": 1.9, "appreciated": 2.0, "smart": 1.6,
    "clever": 1.8, "neat": 1.6, "cool": 1.6, "fine": 0.9, "decent": 1.1,
    "capable": 1.5, "improved": 1.7, "upgrade": 1.6, "upgraded": 1.7,
    "win": 2.0, "winner": 2.3, "gem": 2.5, "treasure": 2.4, "bliss": 2.6,
    "secure": 1.6, "safe": 1.5, "protected": 1.4, "well-built": 2.4,
    "well-made": 2.4, "user-friendly": 2.2, "top-notch": 3.0, "first-rate": 2.8,
    "rock-solid": 2.7, "super": 2.4, "ultra": 1.5, "ideal": 2.2,
    "commendable": 2.2, "bravo": 2.6, "yay": 2.2, "bonus": 1.5,
}

NEGATIVE_WORDS: dict[str, float] = {
    # Strong negative
    "terrible": -3.2, "horrible": -3.3, "awful": -3.2, "atrocious": -3.5,
    "abysmal": -3.5, "dreadful": -3.2, "appalling": -3.4, "unacceptable": -3.1,
    "pathetic": -3.1, "garbage": -3.3, "trash": -3.2, "junk": -3.1,
    "rubbish": -3.1, "useless": -3.1, "worthless": -3.3, "scam": -3.6,
    "fraud": -3.6, "rip-off": -3.4, "ripoff": -3.4, "hate": -3.0,
    "hated": -3.0, "hates": -2.9, "despise": -3.2, "loathe": -3.2,
    "disgusting": -3.2, "nightmare": -3.3, "disaster": -3.3, "catastrophe": -3.4,
    "defective": -3.0, "broken": -2.9, "broke": -2.7, "shattered": -2.9,
    "unusable": -3.2, "failed": -2.7, "fails": -2.6, "failure": -2.9,
    "worst": -3.4, "regret": -2.7, "regretted": -2.7, "furious": -3.2,
    "infuriating": -3.2, "outraged": -3.1, "horrendous": -3.4,
    "doomed": -2.9, "unbearable": -3.1, "crap": -3.0, "crappy": -3.0,
    # Moderate negative
    "bad": -2.2, "poor": -2.3, "poorly": -2.3, "disappointed": -2.5,
    "disappointing": -2.5, "disappointment": -2.6, "frustrating": -2.5,
    "frustrated": -2.4, "frustration": -2.4, "annoying": -2.2, "annoyed": -2.1,
    "irritating": -2.2, "cheap": -1.9, "cheaply": -2.2, "flimsy": -2.3,
    "fragile": -1.8, "weak": -1.9, "slow": -1.8, "sluggish": -2.1,
    "laggy": -2.3, "lag": -2.0, "lags": -2.1, "buggy": -2.5, "bug": -1.8,
    "bugs": -2.1, "glitch": -2.0, "glitches": -2.2, "glitchy": -2.3,
    "crash": -2.5, "crashes": -2.6, "crashed": -2.6, "crashing": -2.6,
    "freeze": -2.2, "freezes": -2.3, "froze": -2.3, "freezing": -2.2,
    "noisy": -1.8, "loud": -1.4, "overpriced": -2.4, "expensive": -1.4,
    "costly": -1.4, "damaged": -2.6, "damage": -2.3, "scratch": -1.7,
    "scratched": -2.0, "scratches": -1.9, "dent": -1.9, "dented": -2.1,
    "stain": -1.9, "stained": -2.1, "missing": -2.2, "incomplete": -2.2,
    "delayed": -1.9, "delay": -1.8, "late": -1.5, "unreliable": -2.6,
    "inconsistent": -1.9, "confusing": -1.9, "confused": -1.7, "clunky": -2.1,
    "awkward": -1.7, "uncomfortable": -2.2, "painful": -2.4, "stiff": -1.5,
    "loose": -1.7, "leaks": -2.4, "leaking": -2.5, "leak": -2.3,
    "overheats": -2.5, "overheating": -2.5, "hot": -0.8, "smell": -1.6,
    "smelly": -2.1, "stink": -2.4, "odor": -1.7, "ugly": -2.3, "boring": -1.8,
    "mediocre": -1.6, "underwhelming": -2.1, "lackluster": -2.1,
    "lacking": -1.8, "flaw": -1.8, "flaws": -2.0, "flawed": -2.2,
    "issue": -1.6, "issues": -1.8, "problem": -1.9, "problems": -2.1,
    "trouble": -1.9, "fault": -2.1, "faulty": -2.7, "error": -1.8,
    "errors": -2.0, "wrong": -2.0, "incompatible": -2.4, "rude": -2.6,
    "unhelpful": -2.5, "ignored": -2.3, "unresponsive": -2.5, "impossible": -2.2,
    "difficult": -1.5, "hard": -1.0, "complicated": -1.6, "mess": -2.2,
    "messy": -2.0, "wasted": -2.4, "waste": -2.5, "sad": -1.9, "sadly": -1.8,
    "unfortunately": -1.6, "sorry": -1.4, "return": -1.2, "returned": -1.6,
    "returning": -1.5, "refund": -1.7, "refunded": -1.4, "canceled": -1.7,
    "cancelled": -1.7, "stuck": -1.9, "dead": -2.6, "died": -2.6,
    "drained": -2.0, "drains": -2.0, "terribly": -3.0, "horribly": -3.1,
    "barely": -1.2, "inferior": -2.4, "subpar": -2.3, "meh": -1.3,
    "ugh": -2.1, "yuck": -2.4, "avoid": -2.5, "beware": -2.5, "warn": -2.0,
    "warning": -1.9, "misleading": -2.6, "deceptive": -2.8, "fake": -2.8,
    "knockoff": -2.7, "counterfeit": -3.1, "dissatisfied": -2.6,
    "unhappy": -2.4, "unsatisfied": -2.4, "headache": -2.3, "hateful": -2.8,
    "ill-fitting": -2.2, "overrated": -2.1, "bloated": -1.9, "spammy": -2.4,
}

# Multi-word idioms / phrases checked before single-token lookup
PHRASE_LEXICON: dict[str, float] = {
    "worth every penny": 3.3,
    "works like a charm": 3.1,
    "exceeded my expectations": 3.2,
    "exceeded expectations": 3.2,
    "beyond expectations": 3.1,
    "highly recommend": 3.1,
    "strongly recommend": 3.0,
    "can't live without": 3.0,
    "cant live without": 3.0,
    "zero complaints": 2.9,
    "no complaints": 2.4,
    "no issues": 2.1,
    "no problems": 2.1,
    "not bad": 1.4,
    "not terrible": 1.0,
    "can't complain": 1.6,
    "cant complain": 1.6,
    "spot on": 2.6,
    "well worth": 2.5,
    "top notch": 3.0,
    "five stars": 3.0,
    "5 stars": 3.0,
    "10/10": 3.1,
    "a breeze": 2.4,
    "piece of cake": 2.3,
    "value for money": 2.2,
    "bang for the buck": 2.5,
    "waste of money": -3.4,
    "waste of time": -3.2,
    "fell apart": -3.0,
    "falling apart": -3.0,
    "stopped working": -3.1,
    "does not work": -3.0,
    "doesn't work": -3.0,
    "didn't work": -2.9,
    "did not work": -2.9,
    "not worth": -2.8,
    "save your money": -3.1,
    "stay away": -3.2,
    "do not buy": -3.3,
    "don't buy": -3.3,
    "dont buy": -3.3,
    "never again": -3.1,
    "one star": -2.9,
    "1 star": -2.9,
    "zero stars": -3.3,
    "0 stars": -3.3,
    "could be better": -1.3,
    "nothing special": -1.0,
    "hit or miss": -0.7,
    "so so": -0.3,
    "so-so": -0.3,
    "not great": -2.0,
    "not good": -2.1,
    "not impressed": -2.2,
    "not happy": -2.4,
    "not satisfied": -2.3,
    "far from perfect": -1.8,
    "leaves a lot to be desired": -2.3,
    "let down": -2.3,
    "letdown": -2.3,
    "broken on arrival": -3.3,
    "arrived broken": -3.3,
    "arrived damaged": -3.1,
    "dead on arrival": -3.5,
}

NEGATIONS: set[str] = {
    "not", "no", "never", "neither", "nor", "none", "nobody", "nothing",
    "nowhere", "hardly", "scarcely", "barely", "without", "lack", "lacks",
    "lacking", "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt",
    "weren't", "werent", "haven't", "havent", "hasn't", "hasnt", "hadn't",
    "hadnt", "won't", "wont", "wouldn't", "wouldnt", "don't", "dont",
    "doesn't", "doesnt", "didn't", "didnt", "can't", "cant", "cannot",
    "couldn't", "couldnt", "shouldn't", "shouldnt",
}

INTENSIFIERS: dict[str, float] = {
    "absolutely": 0.45, "completely": 0.4, "totally": 0.35, "extremely": 0.45,
    "incredibly": 0.45, "remarkably": 0.35, "exceptionally": 0.45,
    "especially": 0.3, "particularly": 0.25, "really": 0.3, "very": 0.3,
    "so": 0.25, "super": 0.35, "truly": 0.3, "deeply": 0.35, "utterly": 0.45,
    "thoroughly": 0.35, "genuinely": 0.3, "highly": 0.35, "way": 0.25,
    "ridiculously": 0.4, "insanely": 0.4, "seriously": 0.3, "vastly": 0.35,
    "immensely": 0.4, "beyond": 0.3, "definitely": 0.25, "certainly": 0.2,
    # Diminishers
    "slightly": -0.35, "somewhat": -0.3, "kind": -0.2, "kinda": -0.25,
    "sorta": -0.25, "mildly": -0.3, "moderately": -0.25, "marginally": -0.35,
    "partly": -0.3, "partially": -0.3, "fairly": -0.15, "pretty": 0.12,
    "rather": 0.1, "quite": 0.15, "almost": -0.2, "nearly": -0.2,
    "occasionally": -0.2, "a bit": -0.25, "a little": -0.25,
}

CONTRAST_CONJUNCTIONS: set[str] = {
    "but", "however", "although", "though", "yet", "nevertheless",
    "nonetheless", "despite", "except", "unfortunately",
}

EMOJI_LEXICON: dict[str, float] = {
    "😍": 2.8, "🥰": 2.8, "🤩": 2.9, "😊": 2.1, "😁": 2.3, "😄": 2.3,
    "😃": 2.2, "👍": 2.2, "🔥": 2.4, "💯": 2.6, "⭐": 2.0, "🌟": 2.3,
    "❤️": 2.7, "❤": 2.7, "💖": 2.6, "🙌": 2.3, "👏": 2.2, "🎉": 2.4,
    "✨": 1.8, "👌": 2.1, "🥳": 2.6, "😌": 1.6,
    "😡": -2.9, "🤬": -3.2, "😠": -2.6, "👎": -2.4, "💔": -2.6, "😞": -2.2,
    "😔": -2.0, "😢": -2.2, "😭": -2.4, "😒": -1.8, "🙄": -1.7, "😤": -2.2,
    "🤮": -3.0, "🤢": -2.8, "💩": -3.0, "😫": -2.1, "😩": -2.1, "🙁": -1.8,
    "😐": 0.0, "😑": -0.6, "🤔": 0.0, "🤷": -0.2,
}

ASPECT_KEYWORDS: dict[str, set[str]] = {
    "Product Quality": {
        "quality", "material", "materials", "build", "built", "sturdy", "durable",
        "durability", "flimsy", "fragile", "finish", "craftsmanship", "stitching",
        "fabric", "plastic", "metal", "solid", "broken", "defective", "scratch",
        "scratched", "design", "look", "looks", "feel", "feels", "heavy", "cheap",
    },
    "Value & Price": {
        "price", "priced", "cost", "costly", "expensive", "overpriced", "cheap",
        "affordable", "budget", "value", "money", "penny", "worth", "deal",
        "discount", "bargain", "refund", "rip-off", "ripoff", "subscription",
    },
    "Shipping & Packaging": {
        "shipping", "shipped", "delivery", "delivered", "package", "packaging",
        "box", "arrived", "arrival", "late", "delay", "delayed", "fast", "quick",
        "damaged", "dent", "dented", "missing", "tracking", "courier", "wrapping",
    },
    "Performance & Reliability": {
        "performance", "speed", "fast", "slow", "sluggish", "lag", "laggy",
        "battery", "charge", "charging", "crash", "crashes", "crashed", "freeze",
        "freezes", "bug", "bugs", "buggy", "glitch", "glitches", "reliable",
        "unreliable", "works", "working", "stopped", "power", "smooth", "smoothly",
        "accuracy", "accurate", "noise", "noisy", "quiet", "overheating", "heat",
    },
    "Ease of Use": {
        "easy", "easier", "effortless", "intuitive", "simple", "setup", "install",
        "installation", "instructions", "manual", "confusing", "complicated",
        "clunky", "interface", "ui", "ux", "navigation", "ergonomic", "comfortable",
        "comfy", "user-friendly", "learning", "button", "buttons", "fit", "sizing",
    },
    "Customer Support": {
        "support", "service", "customer", "team", "agent", "rep", "representative",
        "staff", "helpful", "rude", "polite", "responsive", "unresponsive",
        "ignored", "reply", "response", "warranty", "replacement", "return",
        "communication", "resolve", "resolved",
    },
}


@dataclass
class TokenHighlight:
    text: str
    start: int
    end: int
    role: str  # "positive" | "negative" | "negator" | "intensifier" | "contrast"
    score: float


@dataclass
class AspectResult:
    aspect: str
    sentiment: str  # "Positive" | "Negative" | "Neutral"
    score: float
    mentions: list[str]


def _normalize_valence(score: float, alpha: float = 15.0) -> float:
    """Map unbounded valence sum to [-1.0, 1.0] smoothly (VADER-style normalization)."""
    if score == 0:
        return 0.0
    norm = score / math.sqrt(score * score + alpha)
    return max(-1.0, min(1.0, norm))


def _compute_probabilities(compound: float, pos_mass: float, neg_mass: float) -> dict[str, float]:
    """Produce calibrated probabilities for Positive, Neutral, Negative summing to 100.0."""
    # Use distance from compound + evidence density
    neutral_base = max(0.08, 1.0 - min(0.92, abs(compound) * 1.15))
    if pos_mass == 0 and neg_mass == 0:
        return {"positive": 8.0, "neutral": 84.0, "negative": 8.0}

    # Softmax-like split on remaining probability mass
    logit_pos = 2.4 * compound + 0.25 * math.log1p(pos_mass)
    logit_neg = -2.4 * compound + 0.25 * math.log1p(neg_mass)
    exp_pos = math.exp(max(-10.0, min(10.0, logit_pos)))
    exp_neg = math.exp(max(-10.0, min(10.0, logit_neg)))
    exp_neu = math.exp(0.9 * (1.0 - min(1.0, abs(compound) * 1.55)))

    # If mixed review (both strong pos and strong neg), boost neutral slightly
    if pos_mass > 1.5 and neg_mass > 1.5 and abs(compound) < 0.25:
        exp_neu *= 1.65

    total = exp_pos + exp_neg + exp_neu
    p_pos = round((exp_pos / total) * 100, 1)
    p_neg = round((exp_neg / total) * 100, 1)
    p_neu = round(max(0.0, 100.0 - p_pos - p_neg), 1)

    # Fix rounding drift to guarantee exact 100.0 sum
    drift = round(100.0 - (p_pos + p_neg + p_neu), 1)
    if drift != 0:
        if p_pos >= p_neg and p_pos >= p_neu:
            p_pos = round(p_pos + drift, 1)
        elif p_neg >= p_pos and p_neg >= p_neu:
            p_neg = round(p_neg + drift, 1)
        else:
            p_neu = round(p_neu + drift, 1)

    return {"positive": p_pos, "neutral": p_neu, "negative": p_neg}


def _classify_label(compound: float, pos_mass: float, neg_mass: float) -> str:
    if compound >= 0.16:
        return "Positive"
    if compound <= -0.16:
        return "Negative"
    # Edge check: balanced strong opinions or weak signals -> Neutral
    if abs(pos_mass - neg_mass) < 0.4 or (pos_mass == 0 and neg_mass == 0):
        return "Neutral"
    return "Neutral"


def _analyze_clause(
    clause_text: str, base_offset: int
) -> tuple[float, float, float, list[TokenHighlight], list[str], list[str]]:
    """
    Analyze a single clause (split by punctuation or contrast conjunctions).
    Returns: (valence_sum, pos_mass, neg_mass, highlights, pos_terms, neg_terms)
    """
    lowered = clause_text.lower()
    highlights: list[TokenHighlight] = []
    covered_spans: list[tuple[int, int]] = []
    pos_terms: list[str] = []
    neg_terms: list[str] = []
    pos_mass = 0.0
    neg_mass = 0.0
    valence_sum = 0.0

    def is_covered(start: int, end: int) -> bool:
        return any(not (end <= cs or start >= ce) for cs, ce in covered_spans)

    # 1. Multi-word phrase matching (longest first)
    for phrase in sorted(PHRASE_LEXICON.keys(), key=len, reverse=True):
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        for m in re.finditer(pattern, lowered):
            s, e = m.start(), m.end()
            if is_covered(s, e):
                continue
            val = PHRASE_LEXICON[phrase]
            covered_spans.append((s, e))
            valence_sum += val
            role = "positive" if val > 0 else "negative"
            if val > 0:
                pos_mass += val
                pos_terms.append(clause_text[s:e])
            else:
                neg_mass += abs(val)
                neg_terms.append(clause_text[s:e])
            highlights.append(
                TokenHighlight(
                    text=clause_text[s:e],
                    start=base_offset + s,
                    end=base_offset + e,
                    role=role,
                    score=round(val, 2),
                )
            )

    # 2. Emoji matching
    for emoji, val in EMOJI_LEXICON.items():
        start_idx = 0
        while True:
            idx = clause_text.find(emoji, start_idx)
            if idx == -1:
                break
            e = idx + len(emoji)
            if not is_covered(idx, e) and val != 0:
                covered_spans.append((idx, e))
                valence_sum += val
                if val > 0:
                    pos_mass += val
                    pos_terms.append(emoji)
                else:
                    neg_mass += abs(val)
                    neg_terms.append(emoji)
                highlights.append(
                    TokenHighlight(
                        text=emoji,
                        start=base_offset + idx,
                        end=base_offset + e,
                        role="positive" if val > 0 else "negative",
                        score=round(val, 2),
                    )
                )
            start_idx = e

    # 3. Tokenize remaining words (keeping hyphenated and apostrophe words)
    tokens = list(re.finditer(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", clause_text))

    for idx, tok_match in enumerate(tokens):
        s, e = tok_match.start(), tok_match.end()
        if is_covered(s, e):
            continue

        raw_word = tok_match.group(0)
        word = raw_word.lower().replace("’", "'")

        if word in CONTRAST_CONJUNCTIONS:
            highlights.append(
                TokenHighlight(
                    text=raw_word,
                    start=base_offset + s,
                    end=base_offset + e,
                    role="contrast",
                    score=0.0,
                )
            )
            continue

        if word in NEGATIONS:
            highlights.append(
                TokenHighlight(
                    text=raw_word,
                    start=base_offset + s,
                    end=base_offset + e,
                    role="negator",
                    score=0.0,
                )
            )
            continue

        if word in INTENSIFIERS:
            highlights.append(
                TokenHighlight(
                    text=raw_word,
                    start=base_offset + s,
                    end=base_offset + e,
                    role="intensifier",
                    score=0.0,
                )
            )
            continue

        base_val = POSITIVE_WORDS.get(word)
        if base_val is None:
            base_val = NEGATIVE_WORDS.get(word)
        if base_val is None:
            continue

        val = base_val

        # Check ALL CAPS emphasis (e.g. "TERRIBLE", "AMAZING") when length >= 3
        if len(raw_word) >= 3 and raw_word.isupper() and raw_word.isalpha():
            val *= 1.25

        # Look back up to 3 tokens for intensifiers and negators
        negated = False
        scalar_mult = 1.0
        lookback_start = max(0, idx - 3)
        for prev_i in range(lookback_start, idx):
            prev_match = tokens[prev_i]
            if is_covered(prev_match.start(), prev_match.end()):
                continue
            prev_w = prev_match.group(0).lower().replace("’", "'")
            if prev_w in NEGATIONS:
                negated = not negated
            elif prev_w in INTENSIFIERS:
                dist = idx - prev_i
                decay = 1.0 if dist == 1 else (0.75 if dist == 2 else 0.5)
                scalar_mult += INTENSIFIERS[prev_w] * decay

        scalar_mult = max(0.35, min(1.85, scalar_mult))
        val *= scalar_mult

        if negated:
            # Negating a strong positive softens it into mild/moderate negative;
            # negating a negative flips it softly toward mild positive.
            val = -val * 0.72

        valence_sum += val
        if val > 0:
            pos_mass += val
            pos_terms.append(raw_word)
            role = "positive"
        else:
            neg_mass += abs(val)
            neg_terms.append(raw_word)
            role = "negative"

        highlights.append(
            TokenHighlight(
                text=raw_word,
                start=base_offset + s,
                end=base_offset + e,
                role=role,
                score=round(val, 2),
            )
        )

    # Punctuation emphasis (exclamation marks amplify clause intensity)
    excl_count = min(4, clause_text.count("!"))
    if excl_count > 0 and valence_sum != 0:
        boost = 1.0 + 0.08 * excl_count
        valence_sum *= boost
        pos_mass *= boost
        neg_mass *= boost

    return valence_sum, pos_mass, neg_mass, highlights, pos_terms, neg_terms


def _extract_aspects(clause_records: list[tuple[str, float]]) -> list[AspectResult]:
    """Map analyzed clauses to product aspects and aggregate aspect-level sentiment."""
    aspect_buckets: dict[str, dict[str, Any]] = {}

    for clause_text, clause_valence in clause_records:
        words = set(re.findall(r"[a-z0-9-]+", clause_text.lower()))
        matched_aspects: list[tuple[str, list[str]]] = []

        for aspect_name, kw_set in ASPECT_KEYWORDS.items():
            overlap = sorted(words.intersection(kw_set))
            if overlap:
                matched_aspects.append((aspect_name, overlap))

        if not matched_aspects:
            continue

        norm_score = _normalize_valence(clause_valence, alpha=10.0)
        for aspect_name, overlap in matched_aspects:
            bucket = aspect_buckets.setdefault(
                aspect_name, {"scores": [], "mentions": set()}
            )
            bucket["scores"].append(norm_score)
            bucket["mentions"].update(overlap)

    results: list[AspectResult] = []
    for aspect_name, data in aspect_buckets.items():
        avg_score = sum(data["scores"]) / len(data["scores"])
        if avg_score >= 0.15:
            label = "Positive"
        elif avg_score <= -0.15:
            label = "Negative"
        else:
            label = "Neutral"
        results.append(
            AspectResult(
                aspect=aspect_name,
                sentiment=label,
                score=round(avg_score, 3),
                mentions=sorted(data["mentions"])[:5],
            )
        )

    results.sort(key=lambda a: abs(a.score), reverse=True)
    return results


def analyze_review(text: str, product: str | None = None, rating: int | None = None) -> dict[str, Any]:
    """
    Analyze a single product review and classify it as Positive, Negative, or Neutral.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        return {
            "text": "",
            "product": product or "General Product",
            "rating": rating,
            "sentiment": "Neutral",
            "compound": 0.0,
            "confidence": 50.0,
            "probabilities": {"positive": 0.0, "neutral": 100.0, "negative": 0.0},
            "highlights": [],
            "aspects": [],
            "positive_drivers": [],
            "negative_drivers": [],
            "word_count": 0,
            "summary": "No review text provided.",
        }

    # Split text into clauses on sentence boundaries or contrast words
    contrast_pattern = r"(?<=[.!?;\n])\s+|\b(?=" + "|".join(CONTRAST_CONJUNCTIONS) + r")\b"
    clauses: list[tuple[str, int]] = []
    last_idx = 0
    for m in re.finditer(contrast_pattern, clean_text, flags=re.IGNORECASE):
        part = clean_text[last_idx:m.start()]
        if part.strip():
            clauses.append((part, last_idx))
        last_idx = m.end() if m.group(0).strip() == "" else m.start()
    if last_idx < len(clean_text):
        tail = clean_text[last_idx:]
        if tail.strip():
            clauses.append((tail, last_idx))

    if not clauses:
        clauses = [(clean_text, 0)]

    total_valence = 0.0
    total_pos_mass = 0.0
    total_neg_mass = 0.0
    all_highlights: list[TokenHighlight] = []
    pos_drivers: list[str] = []
    neg_drivers: list[str] = []
    clause_records: list[tuple[str, float]] = []

    for idx, (clause_str, offset) in enumerate(clauses):
        v, pm, nm, hls, p_terms, n_terms = _analyze_clause(clause_str, offset)

        # Clauses introduced by a contrast conjunction ("but...", "however...") carry slightly higher weight
        first_word_match = re.match(r"\s*([A-Za-z]+)", clause_str)
        starts_with_contrast = (
            first_word_match is not None
            and first_word_match.group(1).lower() in CONTRAST_CONJUNCTIONS
        )
        weight = 1.35 if (idx > 0 and starts_with_contrast) else 1.0

        total_valence += v * weight
        total_pos_mass += pm * weight
        total_neg_mass += nm * weight
        all_highlights.extend(hls)
        pos_drivers.extend(p_terms)
        neg_drivers.extend(n_terms)
        clause_records.append((clause_str, v))

    # Deduplicate highlights preserving order
    all_highlights.sort(key=lambda h: h.start)

    compound = round(_normalize_valence(total_valence, alpha=14.0), 4)
    label = _classify_label(compound, total_pos_mass, total_neg_mass)
    probs = _compute_probabilities(compound, total_pos_mass, total_neg_mass)

    if label == "Positive":
        confidence = probs["positive"]
    elif label == "Negative":
        confidence = probs["negative"]
    else:
        confidence = probs["neutral"]

    aspects = _extract_aspects(clause_records)

    # Build a crisp natural-language explanation
    if label == "Positive":
        driver_str = ", ".join(dict.fromkeys(pos_drivers[:3]))
        summary = (
            f"Strongly favorable tone driven by {driver_str}."
            if driver_str
            else "Overall positive customer sentiment detected."
        )
    elif label == "Negative":
        driver_str = ", ".join(dict.fromkeys(neg_drivers[:3]))
        summary = (
            f"Dissatisfaction signals detected around {driver_str}."
            if driver_str
            else "Overall negative customer sentiment detected."
        )
    else:
        if pos_drivers and neg_drivers:
            summary = "Mixed or balanced feedback containing both praise and criticism."
        else:
            summary = "Measured, factual, or neutral tone without strong polarity."

    word_count = len(re.findall(r"\b\w+\b", clean_text))

    return {
        "text": clean_text,
        "product": product or "General Product",
        "rating": rating,
        "sentiment": label,
        "compound": compound,
        "confidence": round(confidence, 1),
        "probabilities": probs,
        "highlights": [asdict(h) for h in all_highlights],
        "aspects": [asdict(a) for a in aspects],
        "positive_drivers": list(dict.fromkeys(t.lower() for t in pos_drivers))[:6],
        "negative_drivers": list(dict.fromkeys(t.lower() for t in neg_drivers))[:6],
        "word_count": word_count,
        "summary": summary,
    }


def analyze_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Analyze a list of review dicts: [{"text": ..., "product": ..., "rating": ...}, ...]
    and return individual results + aggregate analytics.
    """
    results: list[dict[str, Any]] = []
    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    aspect_stats: dict[str, dict[str, Any]] = {}
    pos_keyword_freq: dict[str, int] = {}
    neg_keyword_freq: dict[str, int] = {}
    score_sum = 0.0

    for idx, item in enumerate(items):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        product = item.get("product") or "General Product"
        rating_raw = item.get("rating")
        rating = None
        if rating_raw not in (None, ""):
            try:
                rating = int(float(rating_raw))
            except (TypeError, ValueError):
                rating = None

        res = analyze_review(text=text, product=str(product), rating=rating)
        res["id"] = item.get("id", idx + 1)
        results.append(res)

        counts[res["sentiment"]] += 1
        score_sum += res["compound"]

        for kw in res["positive_drivers"]:
            pos_keyword_freq[kw] = pos_keyword_freq.get(kw, 0) + 1
        for kw in res["negative_drivers"]:
            neg_keyword_freq[kw] = neg_keyword_freq.get(kw, 0) + 1

        for asp in res["aspects"]:
            name = asp["aspect"]
            entry = aspect_stats.setdefault(
                name, {"aspect": name, "Positive": 0, "Neutral": 0, "Negative": 0, "scores": []}
            )
            entry[asp["sentiment"]] += 1
            entry["scores"].append(asp["score"])

    total = len(results)
    avg_compound = round(score_sum / total, 4) if total else 0.0

    aspect_summary = []
    for name, data in aspect_stats.items():
        n = len(data["scores"])
        aspect_summary.append({
            "aspect": name,
            "total": n,
            "positive": data["Positive"],
            "neutral": data["Neutral"],
            "negative": data["Negative"],
            "avg_score": round(sum(data["scores"]) / n, 3) if n else 0.0,
        })
    aspect_summary.sort(key=lambda a: a["total"], reverse=True)

    # Histogram buckets: [-1.0,-0.6], (-0.6,-0.2], (-0.2,0.2), [0.2,0.6), [0.6,1.0]
    bins = [
        {"label": "Very Neg", "range": "-1.0 to -0.6", "count": 0, "tone": "negative"},
        {"label": "Negative", "range": "-0.6 to -0.2", "count": 0, "tone": "negative"},
        {"label": "Neutral", "range": "-0.2 to +0.2", "count": 0, "tone": "neutral"},
        {"label": "Positive", "range": "+0.2 to +0.6", "count": 0, "tone": "positive"},
        {"label": "Very Pos", "range": "+0.6 to +1.0", "count": 0, "tone": "positive"},
    ]
    for r in results:
        c = r["compound"]
        if c < -0.6:
            bins[0]["count"] += 1
        elif c <= -0.16:
            bins[1]["count"] += 1
        elif c < 0.16:
            bins[2]["count"] += 1
        elif c < 0.6:
            bins[3]["count"] += 1
        else:
            bins[4]["count"] += 1

    top_positive = sorted(pos_keyword_freq.items(), key=lambda x: x[1], reverse=True)[:8]
    top_negative = sorted(neg_keyword_freq.items(), key=lambda x: x[1], reverse=True)[:8]

    return {
        "results": results,
        "summary": {
            "total": total,
            "counts": counts,
            "percentages": {
                "Positive": round((counts["Positive"] / total) * 100, 1) if total else 0.0,
                "Neutral": round((counts["Neutral"] / total) * 100, 1) if total else 0.0,
                "Negative": round((counts["Negative"] / total) * 100, 1) if total else 0.0,
            },
            "avg_compound": avg_compound,
            "aspects": aspect_summary,
            "distribution": bins,
            "top_positive_keywords": [{"word": w, "count": c} for w, c in top_positive],
            "top_negative_keywords": [{"word": w, "count": c} for w, c in top_negative],
        },
    }
