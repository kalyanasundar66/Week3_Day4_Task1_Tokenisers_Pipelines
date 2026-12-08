
# Task 1: Tokenisers and Pipelines
# Week 3 - Day 4
# Hugging Face Transformers

from transformers import AutoTokenizer, pipeline


# --------------------------------------------------
# 1. TOKENIZATION USING AUTOTOKENIZER
# --------------------------------------------------

def perform_tokenization():

    print("\n" + "=" * 60)
    print("1. TOKENIZATION USING AUTOTOKENIZER")
    print("=" * 60)

    # Load the pretrained DistilBERT tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )

    # Three sample sentences
    sentences = [
        "I am learning Natural Language Processing.",
        "Hugging Face provides powerful transformer models.",
        "Python is useful for building machine learning applications."
    ]

    # Tokenize each sentence
    for sentence in sentences:

        encoded_input = tokenizer(sentence)

        tokens = tokenizer.convert_ids_to_tokens(
            encoded_input["input_ids"]
        )

        print("\nSentence:", sentence)
        print("Tokens:", tokens)
        print("Input IDs:", encoded_input["input_ids"])
        print("Attention Mask:", encoded_input["attention_mask"])


# --------------------------------------------------
# 2. RARE WORD SUB-WORD TOKENIZATION
# --------------------------------------------------

def show_subword_tokenization():

    print("\n" + "=" * 60)
    print("2. RARE WORD SUB-WORD TOKENIZATION")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )

    # A rare and lengthy English word
    rare_word = "antidisestablishmentarianism"

    tokens = tokenizer.tokenize(rare_word)

    print("\nOriginal Word:", rare_word)
    print("Sub-word Tokens:", tokens)
    print("Number of Sub-word Pieces:", len(tokens))


# --------------------------------------------------
# 3. SENTIMENT ANALYSIS PIPELINE
# --------------------------------------------------

def perform_sentiment_analysis():

    print("\n" + "=" * 60)
    print("3. SENTIMENT ANALYSIS PIPELINE")
    print("=" * 60)

    # Load sentiment analysis pipeline
    sentiment_analyzer = pipeline(
        "sentiment-analysis"
    )

    # Five sample sentences
    sentences = [
        "I really enjoyed this machine learning course.",
        "The customer service was very helpful.",
        "This product is terrible and disappointing.",
        "I am unhappy with the support I received.",
        "The application works perfectly and saves my time."
    ]

    # Perform sentiment analysis
    results = sentiment_analyzer(sentences)

    for sentence, result in zip(sentences, results):

        print("\nSentence:", sentence)
        print("Label:", result["label"])
        print("Score:", round(result["score"], 4))


# --------------------------------------------------
# 4. NAMED ENTITY RECOGNITION (NER) PIPELINE
# --------------------------------------------------

def perform_ner():

    print("\n" + "=" * 60)
    print("4. NAMED ENTITY RECOGNITION (NER)")
    print("=" * 60)

    # Load NER pipeline
    ner_analyzer = pipeline(
        "ner",
        aggregation_strategy="simple"
    )

    sentence = (
        "Ravi from Yoho Technologies paid Rs. 45000 "
        "in Chennai on 12 March"
    )

    # Extract named entities
    entities = ner_analyzer(sentence)

    print("\nInput Sentence:", sentence)
    print("\nExtracted Entities:")

    for entity in entities:

        print(
            "Entity:", entity["word"],
            "| Label:", entity["entity_group"],
            "| Score:", round(entity["score"], 4)
        )


# --------------------------------------------------
# 5. ZERO-SHOT CLASSIFICATION PIPELINE
# --------------------------------------------------

def perform_zero_shot_classification():

    print("\n" + "=" * 60)
    print("5. ZERO-SHOT CLASSIFICATION")
    print("=" * 60)

    # Load zero-shot classification pipeline
    classifier = pipeline(
        "zero-shot-classification"
    )

    # Sample customer support ticket
    ticket = (
    "My subscription payment was charged twice. "
    "I want a refund for the duplicate payment."
)

    # Available ticket categories
    categories = [
        "Billing",
        "Technical",
        "Account"
    ]

    # Classify the ticket
    result = classifier(
        ticket,
        candidate_labels=categories
    )

    print("\nCustomer Support Ticket:")
    print(ticket)

    print("\nClassification Results:")

    for label, score in zip(
        result["labels"],
        result["scores"]
    ):

        print(label, ":", round(score, 4))

    print("\nPredicted Category:", result["labels"][0])


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nTOKENISERS AND PIPELINES")
    print("Hugging Face Transformers")
    print("=" * 60)

    perform_tokenization()

    show_subword_tokenization()

    perform_sentiment_analysis()

    perform_ner()

    perform_zero_shot_classification()

    print("\n" + "=" * 60)
    print("ALL TASKS COMPLETED SUCCESSFULLY")
    print("=" * 60)


# Run the program
if __name__ == "__main__":
    main()
