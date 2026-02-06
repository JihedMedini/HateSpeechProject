"""
Scenario Generation Service using HuggingFace Transformers
Creates educational scenarios for empathy and social skills learning.
"""

import logging
import random
from typing import Dict, List
from transformers import pipeline, set_seed
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ScenarioGenerator:
    """
    Lazy-loaded singleton for educational scenario generation.
    Generates social interaction scenarios with response options.
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize generator lazily on first use."""
        if not ScenarioGenerator._initialized:
            self._generator = None
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            ScenarioGenerator._initialized = True
    
    def _load_model(self):
        """Lazy load the text generation model."""
        try:
            if self._generator is None:
                logger.info("Loading scenario generation model...")
                self._generator = pipeline(
                    "text-generation",
                    model="gpt2",
                    device=0 if self._device == "cuda" else -1,
                    pad_token_id=50256  # Set pad token to eos token
                )
                logger.info(f"Scenario generator loaded successfully on {self._device}")
        except Exception as e:
            logger.error(f"Error loading scenario generator: {e}")
            raise RuntimeError(f"Failed to initialize scenario generator: {e}")
    
    def _get_scenario_prompts(self) -> List[str]:
        """
        Get a variety of scenario prompts for diverse educational content.
        
        Returns:
            List of scenario prompts
        """
        return [
            "A student sees their classmate being bullied at school. The empathetic response would be to",
            "During lunch, someone accidentally spills food on another student. A kind student would",
            "A new student arrives at school and looks lost and alone. To show empathy, a student should",
            "In class, a student is struggling with a difficult assignment. An empathetic classmate would",
            "On the playground, a student falls and gets hurt. The right thing to do is to",
            "A friend seems sad and withdrawn today. To be a good friend, you should",
            "Someone makes a mistake during a group presentation. A supportive team member would",
            "A classmate forgot their lunch money and looks embarrassed. The kind thing to do is",
            "During recess, someone is sitting alone while others are playing. An inclusive action would be to",
            "A student receives a lower grade than expected and feels upset. A caring friend would"
        ]
    
    def _generate_response_options(self, scenario_text: str) -> List[Dict[str, any]]:
        """
        Generate contextual response options based on the scenario.
        
        Args:
            scenario_text: The generated scenario
            
        Returns:
            List of response options with correctness indicators
        """
        # Template response sets for different scenarios
        positive_responses = [
            "Offer help and support",
            "Listen and show understanding",
            "Include them in activities",
            "Ask if they're okay",
            "Stand up for them",
            "Share and be generous",
            "Show compassion",
            "Be a good friend",
            "Reach out with kindness"
        ]
        
        negative_responses = [
            "Ignore the situation",
            "Walk away without helping",
            "Laugh at them",
            "Join in the teasing",
            "Pretend not to notice",
            "Make fun of their struggle",
            "Tell them it's not your problem"
        ]
        
        neutral_responses = [
            "Tell a teacher",
            "Wait and see what happens",
            "Ask someone else to help"
        ]
        
        # Select diverse response options
        responses = []
        
        # Add 2 positive responses
        for positive in random.sample(positive_responses, 2):
            responses.append({
                "text": positive,
                "isGood": True
            })
        
        # Add 1 negative response
        negative = random.choice(negative_responses)
        responses.append({
            "text": negative,
            "isGood": False
        })
        
        # Add 1 neutral/ambiguous response (sometimes good, context-dependent)
        neutral = random.choice(neutral_responses)
        responses.append({
            "text": neutral,
            "isGood": neutral == "Tell a teacher"  # Telling teacher is usually good
        })
        
        # Shuffle to randomize order
        random.shuffle(responses)
        
        return responses
    
    def _clean_generated_text(self, text: str, prompt: str) -> str:
        """
        Clean and validate generated scenario text.
        
        Args:
            text: Raw generated text
            prompt: Original prompt
            
        Returns:
            Cleaned scenario text
        """
        # Remove the prompt if it's repeated in the output
        if text.startswith(prompt):
            text = text[len(prompt):].strip()
        
        # Take only the first complete sentence or two
        sentences = text.split('.')
        if len(sentences) > 0:
            # Take first 1-2 sentences
            text = '. '.join(sentences[:2]).strip()
            if text and not text.endswith('.'):
                text += '.'
        
        # Remove any incomplete or problematic text
        if len(text) < 10 or len(text) > 300:
            return None
        
        # Basic content filter
        inappropriate_words = ['hate', 'kill', 'die', 'stupid', 'idiot', 'dumb']
        text_lower = text.lower()
        if any(word in text_lower for word in inappropriate_words):
            return None
        
        return text
    
    def generate(self, max_retries: int = 3) -> Dict[str, any]:
        """
        Generate an educational scenario with response options.
        
        Args:
            max_retries: Maximum number of generation attempts
            
        Returns:
            Dictionary containing:
                - scenarioText: The generated scenario
                - responses: List of response options
                - success: Whether generation was successful
        """
        try:
            # Ensure model is loaded
            self._load_model()
            
            # Set random seed for reproducibility during retries
            set_seed(random.randint(0, 10000))
            
            # Try generating a valid scenario
            scenario_text = None
            for attempt in range(max_retries):
                try:
                    # Select a random prompt
                    prompt = random.choice(self._get_scenario_prompts())
                    
                    # Generate text
                    logger.info(f"Generating scenario (attempt {attempt + 1}/{max_retries})...")
                    output = self._generator(
                        prompt,
                        max_length=100,
                        num_return_sequences=1,
                        temperature=0.8,
                        top_p=0.9,
                        do_sample=True,
                        repetition_penalty=1.2,
                        pad_token_id=50256
                    )[0]["generated_text"]
                    
                    # Clean the generated text
                    cleaned = self._clean_generated_text(output, prompt)
                    
                    if cleaned:
                        scenario_text = prompt + " " + cleaned
                        logger.info(f"Scenario generated successfully on attempt {attempt + 1}")
                        break
                    else:
                        logger.info(f"Attempt {attempt + 1} produced invalid output, retrying...")
                        
                except Exception as e:
                    logger.warning(f"Generation attempt {attempt + 1} failed: {e}")
                    continue
            
            # Fallback to curated scenarios if generation fails
            if scenario_text is None:
                logger.warning("All generation attempts failed, using curated scenario")
                scenario_text = self._get_fallback_scenario()
            
            # Generate response options
            responses = self._generate_response_options(scenario_text)
            
            return {
                "scenarioText": scenario_text,
                "responses": responses,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error in generate_scenario: {e}", exc_info=True)
            return {
                "scenarioText": self._get_fallback_scenario(),
                "responses": self._get_fallback_responses(),
                "success": False,
                "error": str(e)
            }
    
    def _get_fallback_scenario(self) -> str:
        """
        Get a curated fallback scenario when generation fails.
        
        Returns:
            A pre-written educational scenario
        """
        fallback_scenarios = [
            "A student sees their classmate sitting alone at lunch looking sad. What should they do?",
            "During recess, a new student is standing by themselves. How can you make them feel welcome?",
            "A friend is struggling with homework and looks frustrated. What's the best way to help?",
            "Someone accidentally drops their books in the hallway. What would a kind person do?",
            "A classmate is being teased by others. How should you respond to this situation?",
            "Your friend didn't get invited to a birthday party and seems upset. What should you do?",
            "A student made a mistake during a presentation and looks embarrassed. How can you be supportive?",
            "Someone needs help carrying heavy items to class. What's the empathetic thing to do?",
        ]
        return random.choice(fallback_scenarios)
    
    def _get_fallback_responses(self) -> List[Dict[str, bool]]:
        """
        Get fallback response options.
        
        Returns:
            List of generic response options
        """
        return [
            {"text": "Offer help and be kind", "isGood": True},
            {"text": "Show empathy and understanding", "isGood": True},
            {"text": "Ignore the situation", "isGood": False},
            {"text": "Tell a teacher or adult", "isGood": True}
        ]


# Global instance
_generator = ScenarioGenerator()


def generate_scenario() -> Dict[str, any]:
    """
    Main entry point for scenario generation.
    
    Returns:
        Dictionary with scenarioText, responses, and metadata
    """
    return _generator.generate()
