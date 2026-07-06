import re
import statistics

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import textstat

SENSORY_WORDS = {
    "see", "hear", "feel", "smell", "taste", "look", "sound", "touch",
    "watch", "listen", "grab", "hold", "push", "pull", "warm", "cold",
    "bright", "dark", "loud", "quiet", "soft", "hard", "sharp", "rough",
    "smooth", "bitter", "sweet", "sour", "fragrant", "sticky", "wet",
    "glimpse", "whisper", "shout", "crack", "shatter", "murmur",
    "blazing", "glimmer", "sting", "chill", "pulse", "vibrate",
}

TRANSITION_WORDS = {
    "however", "therefore", "meanwhile", "furthermore", "moreover",
    "nevertheless", "nonetheless", "consequently", "accordingly",
    "besides", "likewise", "similarly", "conversely", "instead",
    "otherwise", "indeed", "thus", "hence", "notably", "specifically",
    "in addition", "on the other hand", "as a result", "for example",
    "for instance", "in contrast", "in particular", "after all",
}

CONTRAST_WORDS = {
    "but", "however", "yet", "although", "though", "while",
    "whereas", "nevertheless", "nonetheless", "despite", "still",
    "conversely", "instead", "rather", "unlike", "on the other hand",
}

POWER_WORDS = {
    "amazing", "astonishing", "awesome", "best", "brilliant",
    "critical", "crucial", "deadly", "definitive", "effective",
    "essential", "exclusive", "extraordinary", "free", "genius",
    "guaranteed", "huge", "important", "incredible", "indispensable",
    "ingenious", "innovative", "insane", "inspiring",
    "irresistible", "life-changing", "magic", "massive", "master",
    "mind-blowing", "miraculous", "powerful",
    "proven", "radical", "remarkable", "revolutionary", "secret",
    "shocking", "simple", "spectacular", "stunning",
    "surprising", "ultimate", "unbelievable", "unique", "vital",
}

_analyzer = None
def _sent():
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer

def title_features(title):
    f = {}
    f["title_len"] = len(title)
    f["title_word_count"] = len(title.split())
    f["title_has_question"] = 1 if "?" in title else 0
    f["title_has_number"] = 1 if re.search(r"\d", title) else 0
    f["title_has_colon"] = 1 if ":" in title else 0
    title_lower = title.lower()
    f["title_power_word_count"] = sum(1 for w in POWER_WORDS if w in title_lower)
    sent = _sent().polarity_scores(title)
    f["title_sentiment"] = sent["compound"]
    f["title_pos"] = sent["pos"]
    f["title_neg"] = sent["neg"]
    f["title_starts_with_how"] = 1 if title_lower.startswith("how") else 0
    f["title_starts_with_why"] = 1 if title_lower.startswith("why") else 0
    f["title_starts_with_number"] = 1 if title and title[0].isdigit() else 0
    return f

def content_features(text):
    f = {}
    if not text or len(text.strip()) < 100:
        return f

    f["content_len"] = len(text)
    f["word_count"] = len(text.split())

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    f["num_paragraphs"] = len(paragraphs)
    para_lens = [len(p.split()) for p in paragraphs]
    f["avg_paragraph_len"] = statistics.mean(para_lens) if para_lens else 0
    f["std_paragraph_len"] = statistics.stdev(para_lens) if len(para_lens) > 1 else 0

    raw_sents = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in raw_sents if len(s.strip()) > 10]
    f["num_sentences"] = len(sentences)
    sent_lens = [len(s.split()) for s in sentences]
    f["avg_sentence_len"] = statistics.mean(sent_lens) if sent_lens else 0
    f["std_sentence_len"] = statistics.stdev(sent_lens) if len(sent_lens) > 1 else 0

    f["flesch_reading_ease"] = textstat.flesch_reading_ease(text[:5000])
    f["coleman_liau"] = textstat.coleman_liau_index(text[:5000])
    f["automated_readability"] = textstat.automated_readability_index(text[:5000])

    sent_scores = [_sent().polarity_scores(s)["compound"] for s in sentences[:100]]
    f["sentiment_mean"] = statistics.mean(sent_scores) if sent_scores else 0
    f["sentiment_std"] = statistics.stdev(sent_scores) if len(sent_scores) > 1 else 0
    f["sentiment_max"] = max(sent_scores) if sent_scores else 0
    f["sentiment_min"] = min(sent_scores) if sent_scores else 0
    f["pos_ratio"] = sum(1 for s in sent_scores if s > 0.3) / len(sent_scores) if sent_scores else 0
    f["neg_ratio"] = sum(1 for s in sent_scores if s < -0.3) / len(sent_scores) if sent_scores else 0

    first_para = paragraphs[0] if paragraphs else ""
    f["first_para_len"] = len(first_para.split())
    if sentences:
        fs = _sent().polarity_scores(sentences[0])
        f["first_sent_sentiment"] = fs["compound"]

    f["has_bullets"] = 1 if re.search(r"^[\*\-+]\s", text, re.MULTILINE) else 0
    f["has_numbered_list"] = 1 if re.search(r"^\d+[\.\)]\s", text, re.MULTILINE) else 0
    f["num_links"] = len(re.findall(r"https?://", text))
    f["has_code"] = 1 if re.search(r"```", text) else 0

    pronouns = re.findall(r"\b(I|you|we|our|your|me|us)\b", text, re.IGNORECASE)
    f["pronoun_count"] = len(pronouns)
    f["pronoun_ratio"] = len(pronouns) / max(f["word_count"], 1)

    words = text.split()
    word_count = max(f["word_count"], 1)

    # passive voice count (be + past participle)
    passive = re.findall(
        r"\b(am|is|are|was|were|been|being)\s+(\w+ed|brought|built|bought|cought|done|driven|given|kept|known|left|made|put|run|said|seen|sent|shown|taken|told|used|won|written)\b",
        text, re.IGNORECASE,
    )
    f["passive_count"] = len(passive)
    f["passive_ratio"] = len(passive) / word_count

    # specificity: digits and capitalized non-stop words
    digits = len(re.findall(r"\d", text))
    f["digit_density"] = digits / max(len(text), 1)

    sensory_count = sum(1 for w in words if w.lower().rstrip(".,!?;:") in SENSORY_WORDS)
    f["sensory_density"] = sensory_count / word_count

    transition_count = sum(1 for w in words if w.lower().rstrip(".,!?;:") in TRANSITION_WORDS)
    f["transition_density"] = transition_count / word_count

    contrast_count = sum(1 for w in words if w.lower().rstrip(".,!?;:") in CONTRAST_WORDS)
    f["contrast_density"] = contrast_count / word_count

    short_sents = sum(1 for s in sentences if len(s.split()) < 8)
    long_sents = sum(1 for s in sentences if len(s.split()) > 40)
    n_sents = max(len(sentences), 1)
    f["short_sentence_ratio"] = short_sents / n_sents
    f["long_sentence_ratio"] = long_sents / n_sents

    f["question_density"] = text.count("?") / n_sents
    f["exclamation_ratio"] = text.count("!") / n_sents

    emphasis = len(re.findall(r"\b[A-Z]{2,}\b", text))  # ALL CAPS
    emphasis += text.count("**") // 2
    emphasis += text.count("__") // 2
    f["emphasis_score"] = emphasis

    # anecdotal opening: first paragraph starts with personal pronoun
    first_para = paragraphs[0] if paragraphs else ""
    first_word = first_para.split()[0].lower().rstrip('"\'""') if first_para else ""
    f["anecdotal_open"] = 1 if first_word in {"i", "we", "my", "our", "when", "last"} else 0

    # hook strength: first sentence short + emotional or contrasting
    first_sent_words = sentences[0].split() if sentences else []
    f["first_sent_short"] = 1 if 3 <= len(first_sent_words) <= 12 else 0
    f["first_has_contrast"] = 1 if any(
        w.lower().rstrip(".,!?;:") in CONTRAST_WORDS for w in first_sent_words
    ) else 0

    return f

FEATURE_ORDER = [
    "title_len", "title_word_count", "title_has_question", "title_has_number",
    "title_has_colon", "title_power_word_count", "title_sentiment",
    "title_pos", "title_neg", "title_starts_with_how", "title_starts_with_why",
    "title_starts_with_number",
    "content_len", "word_count", "num_paragraphs", "avg_paragraph_len",
    "std_paragraph_len", "num_sentences", "avg_sentence_len",
    "std_sentence_len", "flesch_reading_ease", "coleman_liau",
    "automated_readability", "sentiment_mean", "sentiment_std",
    "sentiment_max", "sentiment_min", "pos_ratio", "neg_ratio",
    "first_para_len", "first_sent_sentiment", "has_bullets",
    "has_numbered_list", "num_links", "has_code",
    "pronoun_count", "pronoun_ratio",
    "passive_count", "passive_ratio", "digit_density", "sensory_density",
    "transition_density", "contrast_density", "short_sentence_ratio",
    "long_sentence_ratio", "question_density", "exclamation_ratio",
    "emphasis_score", "anecdotal_open", "first_sent_short",
    "first_has_contrast",
]

def extract_all(title, text):
    feats = {}
    feats.update(title_features(title))
    feats.update(content_features(text))
    return feats
