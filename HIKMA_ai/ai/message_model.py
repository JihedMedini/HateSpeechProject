"""
Message Improvement Service using HuggingFace Transformers
Detects toxic/negative language and rewrites messages to be polite and constructive.
"""

import logging
from typing import Dict, Tuple, Any
from difflib import SequenceMatcher
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MessageImprover:
    """Lazy-loaded singleton for message improvement with toxic detection and rewriting."""

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not MessageImprover._initialized:
            self._classifier = None
            self._tokenizer = None
            self._model = None
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            MessageImprover._initialized = True

    # ------------------ MODEL LOADING ------------------

    def _load_models(self):
        try:
            if self._classifier is None:
                logger.info("Loading toxicity classifier...")
                self._classifier = pipeline(
                    "text-classification",
                    model="unitary/toxic-bert",
                    device=0 if self._device == "cuda" else -1,
                    truncation=True,
                    max_length=512
                )

            if self._tokenizer is None or self._model is None:
                logger.info("Loading rewriting model...")
                self._tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
                self._model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
                self._model.to(self._device)
                self._model.eval()

        except Exception as e:
            raise RuntimeError(f"Model loading failed: {e}")

    # ------------------ TOXICITY ------------------

    def _detect_toxicity(self, message: str) -> Tuple[bool, float]:
        try:
            result = self._classifier(message[:512])[0]
            label = result["label"].lower()
            score = result["score"]

            is_toxic = label in {
                "toxic", "severe_toxic", "obscene", "insult", "hate", "threat"
            }
            return is_toxic, score

        except Exception:
            return False, 0.0

    # ------------------ UTILITIES ------------------

    def _calculate_similarity(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    def _clean_output(self, text: str, original: str) -> str:
        text = text.strip()

        prefixes = [
            "rewrite:", "rewritten:", "polite version:", "positive version:",
            "diplomatic:", "answer:", "improved:"
        ]

        for p in prefixes:
            if text.lower().startswith(p):
                text = text[len(p):].strip()

        # Remove original message if echoed inside output
        if original.lower() in text.lower():
            text = text.replace(original, "").strip()

        return text if len(text) >= 5 else original

    # ------------------ VALIDATION ------------------

    def _validate_output(self, original: str, improved: str, is_toxic: bool) -> bool:
        if not improved or len(improved.split()) < 5:
            return False

        # 🔴 HARD ECHO BLOCK
        if improved.strip().lower() == original.strip().lower():
            logger.warning("Echo detected: identical output")
            return False

        similarity = self._calculate_similarity(original, improved)
        if similarity > (0.75 if is_toxic else 0.80):
            return False

        constructive_words = [
            "could", "might", "perhaps", "suggest", "consider", "discuss",
            "explore", "improve", "feedback", "together", "alternative"
        ]

        has_constructive = any(w in improved.lower() for w in constructive_words)

        # 🔴 Toxic input MUST be constructive
        if is_toxic and not has_constructive:
            return False

        return True

    # ------------------ GENERATION ------------------

    def _generate_improved_message(self, message: str, is_toxic: bool, attempt: int) -> str:
        prompt = f"""
You are an assistant that improves user messages before they are sent.

Instructions:
- Analyze the message tone.
- If the message contains insults, hate, rudeness, or negativity:
  - Rewrite it to be respectful, professional, and constructive.
  - REMOVE offensive or insulting language.
  - Use DIFFERENT wording and sentence structure.
- If the message is already polite and neutral:
  - Keep it mostly unchanged.

Rules:
- The output MUST be safe and respectful.
- The output MUST NOT be identical to the input if negativity exists.
- NEVER repeat insults or negative words.
- Do NOT explain what you changed.
- Output ONLY the improved message.

Message:
"{message}"

Improved message:
"""

        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self._device)

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=True,
                temperature=1.2 + attempt * 0.2,
                top_p=0.95,
                repetition_penalty=2.2,
                no_repeat_ngram_size=3
            )

        decoded = self._tokenizer.decode(output[0], skip_special_tokens=True)
        return self._clean_output(decoded, message)

    # ------------------ PUBLIC API ------------------

    def improve(self, message: str, max_retries: int = 3) -> Dict[str, Any]:
        if not message or not isinstance(message, str):
            return {"success": False, "error": "Invalid input"}

        self._load_models()
        is_toxic, confidence = self._detect_toxicity(message)

        for attempt in range(max_retries):
            improved = self._generate_improved_message(message, is_toxic, attempt)
            if self._validate_output(message, improved, is_toxic):
                return {
                    "original": message,
                    "improved": improved,
                    "is_toxic": is_toxic,
                    "confidence": confidence,
                    "success": True
                }

        # 🔁 FINAL FALLBACK
        return {
            "original": message,
            "improved": "I’d like to express this more constructively. Could we discuss possible improvements together?",
            "is_toxic": is_toxic,
            "confidence": confidence,
            "success": True
        }


# Singleton instance
_improver = MessageImprover()


def improve_message(message: str) -> Dict[str, Any]:
    return _improver.improve(message)
