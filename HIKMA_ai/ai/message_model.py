"""
Message Improvement Service — Gemini Only
Uses Google Gemini API for toxicity detection and message rewriting.
No local models, no large downloads.
"""

import logging
import os
from typing import Dict, Tuple, Any
from difflib import SequenceMatcher

import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MessageImprover:
    """Singleton that improves messages via Google Gemini API."""

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not MessageImprover._initialized:
            self._model = None
            self._ready = False
            MessageImprover._initialized = True

    # ------------------ INITIALISATION ------------------

    def _init_client(self):
        """Configure Gemini with the API key from environment."""
        if self._ready:
            return

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )

        genai.configure(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        self._model = genai.GenerativeModel(model_name)
        self._ready = True
        logger.info(f"Gemini client ready (model: {model_name})")

    # ------------------ TOXICITY ------------------

    def _detect_toxicity(self, message: str) -> Tuple[bool, float]:
        """Ask Gemini to classify the message as toxic or not."""
        try:
            prompt = (
                "You are a strict toxicity classifier for a chat application.\n\n"
                "A message is TOXIC only if it contains:\n"
                "- Direct insults or name-calling (e.g. 'you're an idiot')\n"
                "- Hate speech targeting race, gender, religion, sexuality\n"
                "- Threats of violence or harm\n"
                "- Obscene / vulgar language directed at someone\n"
                "- Harassment or bullying\n\n"
                "A message is NOT TOXIC if it:\n"
                "- Expresses a negative opinion about an idea or thing (e.g. 'bad idea')\n"
                "- Uses mild informal language without targeting a person\n"
                "- Is critical but not personally attacking anyone\n\n"
                "Examples:\n"
                "'You're a useless idiot' -> toxic\n"
                "'I hate you' -> toxic\n"
                "'Shut up nobody cares' -> toxic\n"
                "'It's a bad idea' -> not_toxic\n"
                "'I don't think this will work' -> not_toxic\n"
                "'This is the worst plan ever' -> not_toxic\n"
                "'I disagree with your approach' -> not_toxic\n\n"
                "Reply with EXACTLY one word: toxic or not_toxic\n\n"
                f'Message: "{message}"'
            )

            response = self._model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.0,
                    max_output_tokens=10,
                ),
                safety_settings={
                    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                },
            )
            label = response.text.strip().lower()
            logger.info(f"Gemini toxicity result: '{label}' for message: '{message[:50]}'")
            is_toxic = "toxic" in label and "not" not in label
            return is_toxic, 0.9 if is_toxic else 0.1

        except Exception as e:
            logger.warning(f"Gemini toxicity detection failed: {e}")
            # Simple keyword fallback so the endpoint never crashes
            return self._keyword_fallback(message)

    @staticmethod
    def _keyword_fallback(message: str) -> Tuple[bool, float]:
        """Minimal keyword check if Gemini fails."""
        toxic_words = {
            "i hate you", "kill", "die", "stupid", "idiot", "dumb", "ugly",
            "loser", "shut up", "worthless", "pathetic", "moron", "useless",
        }
        lower = message.lower()
        hits = [w for w in toxic_words if w in lower]
        if hits:
            return True, min(1.0, 0.5 + 0.1 * len(hits))
        return False, 0.0

    # ------------------ UTILITIES ------------------

    @staticmethod
    def _calculate_similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    @staticmethod
    def _clean_output(text: str, original: str) -> str:
        text = text.strip()

        # Remove common LLM prefixes
        prefixes = [
            "rewrite:", "rewritten:", "polite version:", "positive version:",
            "diplomatic:", "answer:", "improved:", "improved message:",
            "here is the improved message:", "here's the improved message:",
            "here is a polite version:", "sure,", "sure!",
        ]
        for p in prefixes:
            if text.lower().startswith(p):
                text = text[len(p):].strip()

        # Strip wrapping quotes
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
            text = text[1:-1].strip()
        if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
            text = text[1:-1].strip()

        return text if len(text) >= 5 else original

    # ------------------ VALIDATION ------------------

    def _validate_output(self, original: str, improved: str) -> bool:
        if not improved or len(improved.strip()) < 5:
            logger.warning(f"Validation REJECTED (too short): '{improved}'")
            return False
        if improved.strip().lower() == original.strip().lower():
            logger.warning(f"Validation REJECTED (identical): '{improved}'")
            return False
        similarity = self._calculate_similarity(original, improved)
        if similarity > 0.95:
            logger.warning(f"Validation REJECTED (similarity {similarity:.2f}): '{improved}'")
            return False
        logger.info(f"Validation PASSED (similarity {similarity:.2f}): '{improved}'")
        return True

    # ------------------ GENERATION ------------------

    def _generate_improved(self, message: str, attempt: int) -> str:
        """Ask Gemini to rewrite the message."""
        try:
            prompt = (
                "You are a message rewriter for a chat application. Your ONLY job is to "
                "rewrite the user's message so it sounds more polite, respectful, and constructive, "
                "while keeping the SAME meaning and intent.\n\n"
                "STRICT RULES:\n"
                "1. PRESERVE the original sentence structure and topic. Keep the core message intact.\n"
                "2. If the message contains a valid question or statement PLUS an insult, "
                "   just REMOVE the insult part and keep the rest of the sentence as-is.\n"
                "3. REMOVE insults, slurs, hate speech, name-calling, and aggressive language.\n"
                "4. If the message is ALREADY polite, return it unchanged.\n"
                "5. Output ONLY the rewritten message. No quotes, no labels, no explanations, "
                "   no prefixes like 'Improved:', 'Here is', or 'Sure'.\n"
                "6. Keep a similar length to the original (minus the removed insults).\n"
                "7. NEVER generate generic filler like 'let us discuss' or 'could we talk about this'. "
                "   Be specific to what the user actually said.\n"
                "8. Do NOT change the subject or add new meaning that wasn't in the original.\n\n"
                "EXAMPLES:\n"
                "Input: 'Why did you leave the fridge open are you dumb?'\n"
                "Output: Why did you leave the fridge open?\n\n"
                "Input: 'Who broke the printer you idiot?'\n"
                "Output: Who broke the printer?\n\n"
                "Input: 'Stop being such a moron and finish the report'\n"
                "Output: Please finish the report\n\n"
                "Input: 'This is the dumbest idea ever'\n"
                "Output: I think this idea could use some more thought\n\n"
                "Input: 'You're such an idiot for suggesting this'\n"
                "Output: I respectfully disagree with this suggestion\n\n"
                "Input: 'I hate you and everything you stand for'\n"
                "Output: I have some strong disagreements and I think we should discuss them calmly\n\n"
                "Input: 'Shut up nobody cares'\n"
                "Output: Please be quiet, I think we should listen to each other\n\n"
                "Input: 'You're so annoying just leave me alone'\n"
                "Output: I need some space right now, please leave me alone\n\n"
                "Input: 'Clean your stupid mess in the kitchen'\n"
                "Output: Please clean your mess in the kitchen\n\n"
                "Input: 'Great job on the presentation!'\n"
                "Output: Great job on the presentation!\n\n"
                "Input: 'I disagree with your point'\n"
                "Output: I disagree with your point\n\n"
                f"Now rewrite this message:\n{message}"
            )

            response = self._model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.4 + attempt * 0.1,
                    max_output_tokens=200,
                ),
                safety_settings={
                    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                },
            )
            text = response.text if response.text else ""
            cleaned = self._clean_output(text, message)
            logger.info(f"Gemini raw: '{text}' -> cleaned: '{cleaned}'")
            return cleaned

        except Exception as e:
            logger.error(f"Gemini generation failed (attempt {attempt}): {e}")
            return ""

    # ------------------ PUBLIC API ------------------

    def improve(self, message: str, max_retries: int = 3) -> Dict[str, Any]:
        if not message or not isinstance(message, str):
            return {"success": False, "error": "Invalid input"}

        self._init_client()

        # Step 1: Detect toxicity
        is_toxic, confidence = self._detect_toxicity(message)

        # Step 2: Generate improved message
        last_output = ""
        for attempt in range(max_retries):
            improved = self._generate_improved(message, attempt)
            last_output = improved or last_output
            if self._validate_output(message, improved):
                return {
                    "original": message,
                    "improved": improved,
                    "is_toxic": is_toxic,
                    "confidence": confidence,
                    "success": True,
                }

        # Use last Gemini output even if validation was strict
        if (
            last_output
            and len(last_output.strip()) >= 5
            and last_output.strip().lower() != message.strip().lower()
        ):
            logger.info(f"Using last Gemini output as fallback: '{last_output}'")
            return {
                "original": message,
                "improved": last_output,
                "is_toxic": is_toxic,
                "confidence": confidence,
                "success": True,
            }

        # Static fallback (should rarely be reached)
        return {
            "original": message,
            "improved": "I'd like to rephrase this more respectfully and constructively.",
            "is_toxic": is_toxic,
            "confidence": confidence,
            "success": True,
        }


# Singleton
_improver = MessageImprover()


def improve_message(message: str) -> Dict[str, Any]:
    return _improver.improve(message)
