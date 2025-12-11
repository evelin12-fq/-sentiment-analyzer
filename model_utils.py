from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import torch.nn.functional as F

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

def load_sentiment_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return model, tokenizer


def analyze_sentiment(model, tokenizer, text):
    tokens = tokenizer(text, return_tensors="pt")
    output = model(**tokens)
    probs = F.softmax(output.logits, dim=1)[0]

    labels = ["Negative", "Positive"]
    pred_index = torch.argmax(probs).item()

    return labels[pred_index], float(probs[pred_index])
