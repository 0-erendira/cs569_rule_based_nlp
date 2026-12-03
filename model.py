import spacy
from spacy.matcher import Matcher

# Load spaCy
nlp = spacy.load("en_core_web_sm")
matcher = Matcher(nlp.vocab)

SPEECH_VERBS = {
    "say", "tell", "ask", "reply", "respond",
    "explain", "state", "mention", "declare", "announce"
}

RELATIONS = {
    "like", "love", "hate", "eat", "want", "enjoy"
}

# Match quoted speech
quote_pattern = [
    {"IS_QUOTE": True},
    {"IS_QUOTE": False, "OP": "+"},
    {"IS_QUOTE": True}
]

# Examples: John said / Maria replied
speaker_before_verb = [
    {"POS": {"IN": ["PROPN", "PRON", "NOUN"]}, "OP": "+"},
    {"LEMMA": {"IN": list(SPEECH_VERBS)}}
]

# Examples: said John / replied the woman
verb_before_speaker = [
    {"LEMMA": {"IN": list(SPEECH_VERBS)}},
    {"POS": "DET", "OP": "?"},
    {"POS": {"IN": ["PROPN", "NOUN", "PRON"]}, "OP": "+"}
]

matcher.add("QUOTE", [quote_pattern])
matcher.add("SPEAKER_BEFORE_VERB", [speaker_before_verb])
matcher.add("VERB_BEFORE_SPEAKER", [verb_before_speaker])


def parse_input(text):
    """
    Finds quoted speech and its speaker.
    """
    doc = nlp(text)

    quotes = []
    speaker_candidates = []

    matches = matcher(doc)

    for match_id, start, end in matches:
        label = nlp.vocab.strings[match_id]
        span = doc[start:end]

        if label == "QUOTE":
            quote_text = span.text.strip("\"'“”‘’")

            quotes.append({
                "text": quote_text,
                "start": start,
                "end": end
            })

        elif label == "SPEAKER_BEFORE_VERB":
            # The last token is the speech verb
            speaker = doc[start:end - 1].text

            speaker_candidates.append({
                "speaker": speaker,
                "start": start,
                "end": end
            })

        elif label == "VERB_BEFORE_SPEAKER":
            # The first token is the speech verb
            speaker_tokens = span[1:]

            # Remove "the", "a", or "an"
            if speaker_tokens and speaker_tokens[0].pos_ == "DET":
                speaker_tokens = speaker_tokens[1:]

            speaker = speaker_tokens.text

            speaker_candidates.append({
                "speaker": speaker,
                "start": start,
                "end": end
            })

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

    return results


def get_phrase(token):
    """
    Gets the complete phrase connected to a token.
    For example, "ice cream" instead of only "cream".
    """
    words = sorted(list(token.subtree), key=lambda word: word.i)
    return " ".join(word.text for word in words)


def extract_facts_from_doc(doc, speaker=None):
    """
    Extracts facts such as:

    John likes ice cream.

    {
        "subject": "John",
        "relation": "like",
        "object": "ice cream"
    }
    """
    facts = []

    for token in doc:
        relation = token.lemma_.lower()

        if relation not in RELATIONS:
            continue

        subject = None
        object_token = None

        for child in token.children:
            if child.dep_ in {"nsubj", "nsubjpass"}:
                subject = child

            if child.dep_ in {"dobj", "obj", "pobj"}:
                object_token = child

        if subject is None or object_token is None:
            continue

        subject_text = get_phrase(subject)
        object_text = get_phrase(object_token)

        # Resolve "I" using the speaker of the quote
        if subject_text.lower() in {"i", "me"} and speaker:
            subject_text = speaker

        facts.append({
            "subject": subject_text,
            "relation": relation,
            "object": object_text
        })

    return facts


def extract_facts(sentence):
    """
    Extracts facts from either ordinary or quoted speech.
    """
    facts = []
    quoted_results = parse_input(sentence)

    if quoted_results:
        # Process quoted statements
        for result in quoted_results:
            speech_doc = nlp(result["statement"])

            speech_facts = extract_facts_from_doc(
                speech_doc,
                speaker=result["speaker"]
            )

            facts.extend(speech_facts)

    else:
        # Process ordinary speech
        doc = nlp(sentence)
        facts.extend(extract_facts_from_doc(doc))

    return facts


def parse_question(question):
    """
    Parses questions such as:

    Who likes ice cream?
    What does John like?
    Who does John like?
    """
    doc = nlp(question)

    question_type = None

    for token in doc:
        if token.text.lower() in {"who", "what"}:
            question_type = token.text.lower()
            break

    if question_type is None:
        return None

    # Find the main verb, ignoring do/does/did
    verb = None

    for token in doc:
        if (
            token.pos_ == "VERB"
            and token.lemma_.lower() not in {"do", "does", "did"}
        ):
            verb = token
            break

    if verb is None:
        return None

    subject = None
    object_token = None

    for child in verb.children:
        if child.dep_ in {"nsubj", "nsubjpass"}:
            subject = child

        if child.dep_ in {"dobj", "obj", "pobj"}:
            object_token = child

    return {
        "type": question_type,
        "relation": verb.lemma_.lower(),
        "subject": get_phrase(subject) if subject else None,
        "object": get_phrase(object_token) if object_token else None
    }


def answer_question(sentence, question):
    """
    Matches the question to the extracted facts.
    """
    facts = extract_facts(sentence)
    question_info = parse_question(question)

    if question_info is None:
        return "I do not understand that question."

    answers = []

    for fact in facts:
        # The relation must match
        if fact["relation"] != question_info["relation"]:
            continue

        # Example: Who likes ice cream?
        if (
            question_info["type"] == "who"
            and question_info["object"] is not None
        ):
            wanted_object = question_info["object"].lower()
            actual_object = fact["object"].lower()

            if wanted_object in actual_object:
                answers.append(fact["subject"])

        # Example: What does John like?
        elif (
            question_info["type"] == "what"
            and question_info["subject"] is not None
        ):
            wanted_subject = question_info["subject"].lower()
            actual_subject = fact["subject"].lower()

            if wanted_subject == actual_subject:
                answers.append(fact["object"])

        # Example: Who does John like?
        elif (
            question_info["type"] == "who"
            and question_info["subject"] is not None
        ):
            wanted_subject = question_info["subject"].lower()
            actual_subject = fact["subject"].lower()

            if wanted_subject == actual_subject:
                answers.append(fact["object"])

    # Remove duplicate answers
    answers = list(dict.fromkeys(answers))

    if answers:
        return ", ".join(answers)

    return "No answer found."


# Main interactive program
if __name__ == "__main__":
    while True:
        sentence = input(
            "\nEnter a sentence, or type 'quit' to exit: "
        )

        if sentence.lower() == "quit":
            print("Goodbye!")
            break

        question = input("Enter your question: ")

        print("\nExtracted facts:")

        facts = extract_facts(sentence)

        if facts:
            for fact in facts:
                print(
                    f"Subject: {fact['subject']}\n"
                    f"Relation: {fact['relation']}\n"
                    f"Object: {fact['object']}"
                )
        else:
            print("No facts found.")

        answer = answer_question(sentence, question)

        print(f"\nQuestion: {question}")
        print(f"Answer: {answer}")