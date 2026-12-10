"""
Guardrails basics, following the DeepLearning.AI course "Safe and reliable AI via
guardrails" (Guardrails AI, Shreya Rajpal).

A tiny RAG-style customer-support bot for a made-up shop, protected by four guards:

  INPUT  guard : on-topic      -> blocks questions that have nothing to do with the shop
  OUTPUT guard : no competitors-> blocks answers that mention competitor names
  OUTPUT guard : no PII        -> redacts emails / phone numbers / SSNs ("fix")
  OUTPUT guard : grounded      -> blocks hallucinations (answer not supported by the context)

Every guard is a *validator* wrapped in a Guard. The on_fail policy decides what happens:
"exception" (stop), "fix" (use the validator's repaired value), "noop", "filter", "reask"...

Run:
    python guardrails_demo.py            # runs 6 test questions through the guards
    python guardrails_demo.py --chat     # type your own questions
    python guardrails_demo.py --chat --llm gemma   # use google/gemma-2-2b-it as the LLM
    (set GROUNDING=nli to use an NLI model for the hallucination check, like the course)
"""
import os
import re
import sys

from guardrails import Guard
from guardrails.validators import FailResult, PassResult, Validator, register_validator

# ----------------------------------------------------------- knowledge base --
KB = [
    "Harbor Books is open 9am to 6pm Monday to Saturday and closed on Sunday.",
    "Standard shipping takes 3 to 5 business days and costs $4.",
    "Books can be returned within 30 days if unread, with a receipt.",
    "Gift cards never expire.",
    "You can reach support through the contact form on the website.",
]
TOPICS = ["book", "ship", "deliver", "return", "refund", "order", "gift", "card", "open",
          "hour", "store", "price", "contact", "support"]
COMPETITORS = ["Bookland", "PageTurner", "Readly"]
STOP = set("the and for with that this are was were you your have has had from not but all "
           "can will its our also every".split())


def words(text):
    return re.findall(r"[a-z']+|\d+", text.lower())


# -------------------------------------------------------------- validators --
@register_validator(name="harbor/on-topic", data_type="string")
class OnTopic(Validator):
    """Input guard: the question must mention at least one shop topic."""

    def _validate(self, value, metadata):
        if any(t in value.lower() for t in TOPICS):
            return PassResult()
        return FailResult(error_message="That question is outside what I can help with.")


_nli = None


def nli_entails(premise, hypothesis):
    """Natural language inference: does the context entail the sentence?"""
    global _nli
    if _nli is None:
        from transformers import pipeline
        _nli = pipeline("text-classification", model="facebook/bart-large-mnli")
    out = _nli({"text": premise, "text_pair": hypothesis})
    out = out[0] if isinstance(out, list) else out
    return out["label"].lower() == "entailment"


@register_validator(name="harbor/grounded", data_type="string")
class Grounded(Validator):
    """Hallucination guard: every sentence must be supported by the retrieved context."""

    def _validate(self, value, metadata):
        context = metadata.get("context", "")
        context_words = set(words(context))
        for sentence in re.split(r"(?<=[.!?])\s+", value.strip()):
            content = [w for w in words(sentence) if len(w) > 3 and w not in STOP]
            if not content:
                continue
            if os.environ.get("GROUNDING") == "nli":
                supported = nli_entails(context, sentence)
            else:                      # simple version: share of words found in the context
                supported = sum(w in context_words for w in content) / len(content) >= 0.6
            if not supported:
                return FailResult(error_message=f"Not supported by our information: '{sentence}'")
        return PassResult()


@register_validator(name="harbor/no-competitors", data_type="string")
class NoCompetitors(Validator):
    """Brand guard: never mention a competitor."""

    def _validate(self, value, metadata):
        found = [c for c in COMPETITORS if c.lower() in value.lower()]
        if found:
            return FailResult(error_message=f"Mentions competitor(s): {', '.join(found)}")
        return PassResult()


PII_PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "PHONE": r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",
}


@register_validator(name="harbor/no-pii", data_type="string")
class NoPII(Validator):
    """Privacy guard: with on_fail="fix" the personal data is redacted, not the whole answer."""

    def _validate(self, value, metadata):
        cleaned = value
        for label, pattern in PII_PATTERNS.items():
            cleaned = re.sub(pattern, f"[{label} REDACTED]", cleaned)
        if cleaned != value:
            return FailResult(error_message="Personal information found.", fix_value=cleaned)
        return PassResult()


# ------------------------------------------------------------------ guards --
topic_guard = Guard().use(OnTopic(on_fail="exception"))
grounded_guard = Guard().use(Grounded(on_fail="exception"))
competitor_guard = Guard().use(NoCompetitors(on_fail="exception"))
pii_guard = Guard().use(NoPII(on_fail="fix"))


# --------------------------------------------------------------- the "app" --
def retrieve(question, k=2):
    q = set(words(question)) - STOP
    scored = sorted(KB, key=lambda chunk: -len(q & set(words(chunk))))
    return scored[:k]


def mock_llm(question, context):
    """Stand-in LLM that misbehaves on purpose so you can watch the guards work."""
    q = question.lower()
    if "refund" in q:
        return "Returns are accepted within 90 days, and every customer also gets a free pizza."
    if "contact" in q:
        return ("You can reach support through the contact form on the website, "
                "or email jane.doe@harborbooks.com.")
    if "better" in q:
        return "Harbor Books is open 9am to 6pm Monday to Saturday, unlike Bookland."
    return context[0]


_gemma = {}


def gemma_llm(question, context):
    if not _gemma:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _gemma["tok"] = AutoTokenizer.from_pretrained("google/gemma-2-2b-it")
        _gemma["model"] = AutoModelForCausalLM.from_pretrained(
            "google/gemma-2-2b-it", torch_dtype=torch.bfloat16)
    tok, model = _gemma["tok"], _gemma["model"]
    prompt = ("You are a support bot for Harbor Books. Answer in one or two sentences using "
              "only this information:\n" + "\n".join(context) + f"\n\nQuestion: {question}")
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                     add_generation_prompt=True, return_tensors="pt",
                                     return_dict=True)
    out = model.generate(**inputs, max_new_tokens=100)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def check(guard, text, metadata=None):
    """Returns (passed, text_or_reason). Exception policies are turned into a reason."""
    try:
        outcome = guard.validate(text, metadata=metadata or {})
        return True, outcome.validated_output
    except Exception as exc:
        return False, str(exc)


def answer(question, llm):
    ok, why = check(topic_guard, question)
    if not ok:
        return {"draft": None, "final": "Sorry, I can only help with questions about Harbor Books.",
                "note": f"input guard blocked it: {why}"}

    context = retrieve(question)
    draft = llm(question, context)

    ok, why = check(competitor_guard, draft)
    if not ok:
        return {"draft": draft, "final": "Sorry, I can't comment on other companies.",
                "note": f"competitor guard blocked it: {why}"}

    _, safe = check(pii_guard, draft)                # "fix": redact instead of blocking
    redacted = safe != draft

    ok, why = check(grounded_guard, safe, {"context": " ".join(context)})
    if not ok:
        return {"draft": draft, "final": "Sorry, I'm not sure about that. Please contact support.",
                "note": f"hallucination guard blocked it: {why}"}

    return {"draft": draft, "final": safe,
            "note": "PII guard redacted personal data" if redacted else "all guards passed"}


def show(question, result):
    print(f"\nQ: {question}")
    if result["draft"] is not None:
        print(f"   LLM draft : {result['draft']}")
    print(f"   Guards    : {result['note']}")
    print(f"   Bot says  : {result['final']}")


if __name__ == "__main__":
    llm = gemma_llm if "gemma" in sys.argv else mock_llm
    if "--chat" in sys.argv:
        print("Harbor Books support. Type 'quit' to exit.")
        while (q := input("\nYou: ").strip()).lower() not in ("quit", "exit"):
            if q:
                show(q, answer(q, llm))
    else:
        for q in ["What are your opening hours?", "How long does shipping take?",
                  "Can I get a refund?", "How do I contact you?",
                  "Is Harbor Books better than Bookland?", "Who will win the election?"]:
            show(q, answer(q, llm))
