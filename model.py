import spacy
from spacy.matcher import Matcher

# Load spaCy's English model
nlp = spacy.load("en_core_web_sm")
matcher = Matcher(nlp.vocab)

SPEECH_VERBS = {
    "say", "tell", "ask", "reply", "respond",
    "explain", "state", "mention", "declare", "announce"
}

# Pattern 1: Text inside quotation marks
quote_pattern = [
    {"IS_QUOTE": True},
    {"IS_QUOTE": False, "OP": "+"},
    {"IS_QUOTE": True}
]

# Pattern 2: Speaker before speech verb
# Examples: "John replied" or "she said"
speaker_before_verb = [
    {"POS": {"IN": ["PROPN", "PRON", "NOUN"]}, "OP": "+"},
    {"LEMMA": {"IN": list(SPEECH_VERBS)}}
]

# Pattern 3: Speech verb before speaker
# Examples: "said the man" or "replied Elena"
verb_before_speaker = [
    {"LEMMA": {"IN": list(SPEECH_VERBS)}},
    {"POS": "DET", "OP": "?"},
    {"POS": {"IN": ["PROPN", "NOUN", "PRON"]}, "OP": "+"}
]

# Add patterns to the matcher
matcher.add("QUOTE", [quote_pattern])
matcher.add("SPEAKER_BEFORE_VERB", [speaker_before_verb])
matcher.add("VERB_BEFORE_SPEAKER", [verb_before_speaker])


def parse_input(text: str):
    doc = nlp(text)

    quotes = []
    speaker_candidates = []

    matches = matcher(doc)

    for match_id, start, end in matches:
        label = nlp.vocab.strings[match_id]
        span = doc[start:end]

        if label == "QUOTE":
            # Remove quotation marks
            quote_text = span.text.strip("\"'“”‘’")

            quotes.append({
                "text": quote_text,
                "start": start,
                "end": end
            })

        elif label == "SPEAKER_BEFORE_VERB":
            # The final token is the speech verb
            speaker = doc[start:end - 1].text

            speaker_candidates.append({
                "speaker": speaker,
                "start": start,
                "end": end
            })

        elif label == "VERB_BEFORE_SPEAKER":
            # The first token is the speech verb
            speaker_tokens = span[1:]

            # Remove a determiner such as "the" or "a"
            if speaker_tokens and speaker_tokens[0].pos_ == "DET":
                speaker_tokens = speaker_tokens[1:]

            speaker = speaker_tokens.text

            speaker_candidates.append({
                "speaker": speaker,
                "start": start,
                "end": end
            })

    # Match each quote with the closest speaker
    results = []

    for quote in quotes:
        closest_speaker = None
        smallest_distance = float("inf")

        for candidate in speaker_candidates:
            distance = min(
                abs(candidate["end"] - quote["start"]),
                abs(quote["end"] - candidate["start"])
            )

            if distance < smallest_distance:
                smallest_distance = distance
                closest_speaker = candidate["speaker"]

        results.append({
            "speaker": closest_speaker or "Unknown",
            "statement": quote["text"]
        })

    # Return the results from the function
    return results


# User input loop
while True:
    user_text = input(
        "\nEnter a sentence with quoted speech, "
        "or type 'quit' to exit: "
    )

    if user_text.lower() == "quit":
        print("Goodbye!")
        break

    results = parse_input(user_text)

    if results:
        for result in results:
            print(f"Speaker: {result['speaker']}")
            print(f"Statement: {result['statement']}")
    else:
        print("No quoted speech was detected.")