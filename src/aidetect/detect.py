"""
Local AI-writing detector for my drafts.

Scores each paragraph of a .docx (or a .txt / --text string) with the
Vanguard detector (ModernBERT-large, MIT, PAN-CLEF 2026 2nd place). Everything
runs on my Mac, offline: the model is fetched once by `aidetect download` and
never during a run. The score is a rough, directional read, NOT Turnitin:
high just means "this paragraph reads AI-ish, maybe reword it".

Usage:
    aidetect score path/to/draft.docx
    aidetect score notes.txt
    aidetect score --text "some sentence to score"
"""

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .segments import classify, document_sentences, paragraph_windows, print_report, sentence_scores
from .text import MIN_WORDS, bar, read_paragraphs

MODEL_ID = "ShantanuT01/vanguard-ai-text-detector"
MAX_LEN = 1024         # Vanguard was trained with at most 1024 tokens; longer text is truncated


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")   # Apple Silicon GPU
    return torch.device("cpu")


def load_model(device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()
    return tokenizer, model


def score_text(text, tokenizer, model, device):
    """Return P(AI-generated) in [0, 1] for one chunk of text.

    The text is stripped first: Vanguard is very sensitive to trailing
    whitespace. One human corpus paragraph scored logit -4.68 stripped and
    +3.21 with its trailing newline, i.e. clean vs deep red."""
    encoded = tokenizer(text.strip(), truncation=True, max_length=MAX_LEN, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        return torch.sigmoid(logits.reshape(-1)[0]).item()


def score_windows(paragraphs, tokenizer, model, device):
    """Segment pass: overlapping sentence windows through the model.
    Returns (sentences, per-sentence worst window scores)."""
    sentences = document_sentences(paragraphs)
    windows = paragraph_windows(sentences)
    window_scores = []
    for start, end in windows:
        chunk = " ".join(sentence for _number, sentence in sentences[start:end])
        window_scores.append(score_text(chunk, tokenizer, model, device))
    return sentences, sentence_scores(len(sentences), windows, window_scores)


def segment_report(paragraphs, tokenizer, model, device):
    if not paragraphs:
        print("No prose found.")
        return
    sentences, scores = score_windows(paragraphs, tokenizer, model, device)
    statuses = [classify(score) for score in scores]
    print_report(sentences, scores, statuses)
    print("reminder: directional only, not a Turnitin score.")


def report(paragraphs, tokenizer, model, device):
    if not paragraphs:
        print("No paragraphs with >= %d words found." % MIN_WORDS)
        return
    scores = []
    for i, para in enumerate(paragraphs, 1):
        prob = score_text(para, tokenizer, model, device)
        scores.append(prob)
        flag = {"red": "  <-- AI-ish", "amber": "  <-- borderline", "clean": ""}[classify(prob)]
        preview = para[:70].replace("\n", " ")
        print(f"P{i:>3}  {prob:5.2f}  [{bar(prob)}]{flag}")
        print(f"      {preview}...")
    avg = sum(scores) / len(scores)
    high = sum(1 for s in scores if classify(s) == "red")
    print("-" * 60)
    print(f"average AI score: {avg:.2f}   |   {high}/{len(scores)} paragraphs flagged")
    print("reminder: directional only, not a Turnitin score.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aidetect score",
                                 description="Local AI-writing detector (Vanguard).")
    ap.add_argument("path", nargs="?", help=".docx or .txt file to score")
    ap.add_argument("--text", help="score a single string instead of a file")
    ap.add_argument("--segments", action="store_true",
                    help="score overlapping sentence windows (Turnitin-shaped) instead of paragraphs")
    args = ap.parse_args(argv)

    if not args.path and not args.text:
        ap.error("give a file path or --text")

    device = pick_device()
    print(f"loading {MODEL_ID} on {device}...")
    tokenizer, model = load_model(device)

    if args.segments:
        # min_words=0: short paragraphs are the point of segment mode, they
        # ride inside windows instead of being skipped as noise
        paragraphs = [args.text] if args.text else read_paragraphs(args.path, min_words=0)
        segment_report(paragraphs, tokenizer, model, device)
    elif args.text:
        prob = score_text(args.text, tokenizer, model, device)
        print(f"AI score: {prob:.2f}  [{bar(prob)}]")
    else:
        report(read_paragraphs(args.path), tokenizer, model, device)
