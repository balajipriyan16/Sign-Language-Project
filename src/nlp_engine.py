"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: NLP Gloss-to-Sentence Engine (Stage 7)
File: Project Code/src/nlp_engine.py

Translates sequences of sign language glosses/words into
grammatically natural English sentences using production NLP libraries
(NLTK for POS tagging and grammatical analysis, Hugging Face Transformers
for pretrained neural sentence generation, and idiomatic ISL phrase maps).
"""

import os
import time
from typing import List, Dict, Optional, Tuple, Set

# Real-time NLP libraries integration (NLTK & Transformers)
try:
    import nltk
    # Register local workspace NLTK directory for offline access
    _local_nltk_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "nltk_data"))
    if os.path.exists(_local_nltk_dir) and _local_nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, _local_nltk_dir)
    from nltk import pos_tag
    from nltk.tokenize import word_tokenize
    HAS_NLTK = True
except Exception:
    HAS_NLTK = False


class NLPEngine:
    """
    Transforms raw sign words into fluent natural sentences.
    Combines direct idiomatic pattern mapping, ISL grammatical role synthesis,
    and optional Hugging Face T5 neural generation.
    """

    # Common contextual sign phrases mapping (ASL + 32-class ISL)
    IDIOMATIC_PATTERNS: Dict[str, str] = {
        # ASL & Common
        "HELLO": "Hello, nice to meet you!",
        "THANK YOU": "Thank you very much.",
        "THANK-YOU": "Thank you very much.",
        "HELLO THANK YOU": "Hello, thank you!",
        "THANK YOU HELLO": "Thank you and hello!",
        "YES THANK YOU": "Yes, thank you.",
        "NO THANK YOU": "No, thank you.",
        "HELP WATER": "Please help, I need water.",
        "WATER HELP": "I need help getting water.",
        "WATER PLEASE": "Could I please have some water?",
        "I LOVE YOU": "I love you!",
        "YES": "Yes, affirmative.",
        "NO": "No, negative.",
        "PEACE": "Wishing you peace and harmony.",
        "OK": "Everything is okay.",
        "HELP": "I need help, please assist me.",
        "YOU HELP": "Can you please help me?",
        "YOU WATER": "Do you need water?",
        # 32 ISL Single & Multi-word signs
        "NAMASTE": "Namaste! Warm greetings.",
        "PLEASE": "Please, I kindly request.",
        "SORRY": "I am truly sorry.",
        "BAD": "That is not good.",
        "GOOD": "That is very good!",
        "FRIEND": "You are my friend.",
        "BROTHER": "He is my brother.",
        "FATHER": "This is my father.",
        "MUMMY": "This is my mother.",
        "FOOD": "I need some food.",
        "WATER": "Please give me some water.",
        "HOUSE": "This is my house.",
        "TIME": "What is the time right now?",
        "TODAY": "Today is an important day.",
        "SLEEPING": "I am feeling sleepy.",
        "QUIET": "Please maintain silence.",
        "LOUD": "It is very loud here.",
        "STRONG": "Stay strong and resilient.",
        "PLACE": "Which place is this?",
        "INDIAN": "I am proud to be Indian.",
        "LANGUAGE": "This is sign language.",
        "SIGN": "Sign language gesture.",
        "SIGN LANGUAGE": "Indian Sign Language communication.",
        "INDIAN SIGN LANGUAGE": "Welcome to Indian Sign Language translation.",
        "WHAT YOUR NAME": "What is your name?",
        "YOUR NAME WHAT": "What is your name?",
        "YOU NAME WHAT": "What is your name?",
        "WHAT NAME YOU": "What is your name?",
        "MY NAME": "My name is...",
        "PLEASE HELP": "Please help me.",
        "HELP PLEASE": "I need urgent assistance, please.",
        "FATHER MUMMY": "My parents, mother and father.",
        "MUMMY FATHER": "My mother and father.",
        "FOOD WATER": "I need food and water, please.",
        "TODAY GOOD": "Today is a great day!",
        "GOOD TODAY": "Have a wonderful day today!",
        "TODAY BAD": "Today is not going well.",
        "BAD TODAY": "Today has been rough.",
        "WHAT TIME": "What time is it?",
        "TIME WHAT": "Could you tell me what the time is?",
        "WHAT PLACE": "What place is this?",
        "PLACE WHAT": "Where are we right now?",
        "YOU FRIEND": "You are my dear friend.",
        "FRIEND YOU": "You are my friend.",
        "YOU BROTHER": "You are like a brother to me.",
        "BROTHER FRIEND": "My brother and my friend.",
        "I FOOD": "I am hungry and need food.",
        "FOOD I": "I would like some food.",
        "I WATER": "I am thirsty, please give me water.",
        "WATER I": "I would like some water, please.",
        "I SLEEPING": "I am going to sleep now.",
        "SLEEPING I": "I am very sleepy.",
        "QUIET PLEASE": "Please maintain silence.",
        "PLEASE QUIET": "Please be quiet.",
        "LOUD QUIET": "It is too loud, please be quiet.",
        "STRONG FRIEND": "My friend is very strong.",
        "FATHER HOUSE": "My father is at home.",
        "MUMMY HOUSE": "My mother is at home.",
        "TODAY TIME": "What is today's schedule?",
        "TIME TODAY": "What time is it today?",
        "INDIAN FRIEND": "My friend from India.",
        "NAME YOU": "What is your name?",
        "YOU NAME": "What is your name?",
        "NO PROBLEM": "No problem at all.",
    }

    # Lexical categories for grammatical reordering
    PRONOUNS: Set[str] = {"I", "YOU", "YOUR"}
    PEOPLE: Set[str] = {"FATHER", "MUMMY", "BROTHER", "FRIEND"}
    DESCRIPTORS: Set[str] = {"GOOD", "BAD", "LOUD", "QUIET", "STRONG"}
    NEEDS: Set[str] = {"FOOD", "WATER", "HELP", "SLEEPING", "PLEASE", "SORRY"}
    QUESTIONS: Set[str] = {"WHAT", "TIME", "PLACE", "NAME"}

    def __init__(self, use_t5: bool = False, t5_model_name: str = "google/flan-t5-small"):
        self.use_t5 = use_t5
        self.t5_model_name = t5_model_name
        self._tokenizer = None
        self._t5_model = None
        self.t5_load_error: Optional[str] = None

        if self.use_t5:
            self._load_t5_model()

    def _load_t5_model(self) -> bool:
        """Lazily loads a local/cached T5 model if requested."""
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.t5_model_name, local_files_only=True)
            self._t5_model = AutoModelForSeq2SeqLM.from_pretrained(self.t5_model_name, local_files_only=True)
            return True
        except Exception as exc:
            self.t5_load_error = str(exc)
            self._tokenizer = None
            self._t5_model = None
            return False

    def gloss_to_sentence(self, gloss_list: List[str]) -> str:
        """
        Converts a list of recognized sign words into a coherent English sentence.
        Applies exact phrase mapping, ISL grammatical reordering, neural T5 if available,
        or clean grammatical synthesis fallback.
        """
        if not gloss_list:
            return ""

        # Normalize words
        clean_words = [w.strip().upper().replace("-", " ") for w in gloss_list if w.strip()]
        if not clean_words:
            return ""

        phrase_key = " ".join(clean_words)
        phrase_key_hyphen = " ".join([w.strip().upper() for w in gloss_list if w.strip()])

        # 1. Exact Idiomatic Match
        if phrase_key in self.IDIOMATIC_PATTERNS:
            return self.IDIOMATIC_PATTERNS[phrase_key]
        if phrase_key_hyphen in self.IDIOMATIC_PATTERNS:
            return self.IDIOMATIC_PATTERNS[phrase_key_hyphen]

        # Single-word lookup
        if len(clean_words) == 1 and clean_words[0] in self.IDIOMATIC_PATTERNS:
            return self.IDIOMATIC_PATTERNS[clean_words[0]]

        # 2. Rule-based Grammatical Synthesizer (ISL SOV -> English SVO)
        synthesized = self._synthesize_grammar(clean_words)
        if synthesized:
            return synthesized

        # 3. NLTK Real-Time Linguistic Analysis
        nltk_sentence = self._synthesize_with_nltk(clean_words)
        if nltk_sentence:
            return nltk_sentence

        # 4. Pretrained Transformer Generation (Hugging Face)
        if self._t5_model is not None and self._tokenizer is not None:
            try:
                prompt = f"Convert sign language glosses into a natural English sentence: {phrase_key}"
                inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True)
                outputs = self._t5_model.generate(**inputs, max_new_tokens=32)
                generated = self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                if generated:
                    return generated
            except Exception:
                pass

        # 4. Standard Grammatical Fallback
        words = [w.capitalize() for w in gloss_list]
        sentence = ", ".join(words)
        if not sentence.endswith((".", "!", "?")):
            sentence += "."

        return sentence

    def _synthesize_grammar(self, words: List[str]) -> Optional[str]:
        """
        Synthesizes natural grammatical sentences for common ISL gloss patterns.
        """
        n = len(words)
        word_set = set(words)

        # Pattern: [WHAT, ...] -> Question
        if "WHAT" in word_set:
            if "TIME" in word_set:
                return "What time is it right now?"
            if "PLACE" in word_set:
                return "What place is this?"
            if "NAME" in word_set:
                if "YOUR" in word_set or "YOU" in word_set:
                    return "What is your name?"
                return "What is the name?"

        # Pattern: [I, NEED/WANT]
        if words[0] == "I":
            if "FOOD" in word_set:
                return "I would like some food, please."
            if "WATER" in word_set and "WANT" not in word_set:
                return "Could I please have some water?"
            if "SLEEPING" in word_set:
                return "I am feeling sleepy and going to rest."
            if "HELP" in word_set:
                return "I need assistance, please."

        # Pattern: [YOU, ...]
        if words[0] == "YOU":
            if "HELP" in word_set:
                return "Could you please help me?"
            if "FRIEND" in word_set:
                return "You are my friend."
            if "WATER" in word_set:
                return "Would you like some water?"

        # Pattern: [TODAY, ...]
        if "TODAY" in word_set:
            if "GOOD" in word_set:
                return "Today is a great day!"
            if "BAD" in word_set:
                return "Today has been difficult."
            if "TIME" in word_set:
                return "What is today's schedule?"

        # Pattern: [PLEASE, ...] or [..., PLEASE]
        if "PLEASE" in word_set:
            other = [w for w in words if w != "PLEASE"]
            if other:
                other_str = " ".join(w.lower() for w in other)
                return f"Please {other_str}."

        return None

    def _synthesize_with_nltk(self, words: List[str]) -> Optional[str]:
        """
        Uses NLTK POS tagging and grammatical analysis to structure words into natural sentences.
        """
        if not HAS_NLTK or not words:
            return None

        try:
            tokens = [w.lower().capitalize() for w in words]
            tagged = pos_tag(tokens)

            # Check if sequence is interrogative (starts with WH-word or has question marker)
            first_word = words[0].upper()
            if first_word in ("WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO"):
                if len(words) == 2:
                    return f"What is the {words[1].lower()}?"
                elif len(words) >= 3 and words[1].upper() in ("YOUR", "YOU"):
                    return f"What is your {' '.join(w.lower() for w in words[2:])}?"

            # Check for subject pronoun + need/request
            if words[0].upper() in ("I", "WE") and len(words) >= 2:
                # If subsequent words are nouns
                nouns = [w.lower() for w, tag in tagged[1:] if tag.startswith("NN")]
                if nouns:
                    return f"I need {' and '.join(nouns)}, please."

            return None
        except Exception:
            return None


class SentenceAccumulator:
    """
    Stateful buffer that gathers incoming predicted sign words, filters
    rapid repetitive detections, detects conversational pauses (silence threshold),
    and automatically triggers sentence synthesis and speech vocalization.
    """

    def __init__(
        self,
        nlp_engine: Optional[NLPEngine] = None,
        pause_threshold_seconds: float = 1.8,
        min_words_for_sentence: int = 1,
    ):
        self.nlp = nlp_engine or NLPEngine()
        self.pause_threshold = pause_threshold_seconds
        self.min_words = min_words_for_sentence

        self.current_words: List[str] = []
        self.last_sign_time: float = 0.0
        self.last_word_added: Optional[str] = None
        self.completed_sentences: List[str] = []
        self._sentence_ready_to_speak = False

    def add_word(self, word: str) -> bool:
        """
        Adds a new word to the buffer if it is non-empty.
        Returns True if the word was newly appended.
        """
        w = word.strip()
        if not w or w in ("NO HAND DETECTED", "UNKNOWN", "STANDBY", "COLLECTING FRAMES"):
            return False

        # Don't duplicate if added within 1 second
        now = time.time()
        if w == self.last_word_added and (now - self.last_sign_time) < 1.0:
            self.last_sign_time = now
            return False

        self.current_words.append(w)
        self.last_word_added = w
        self.last_sign_time = now
        self._sentence_ready_to_speak = False
        return True

    def check_pause_and_finalize(self) -> Optional[str]:
        """
        Checks if the user has paused signing for longer than pause_threshold.
        If paused and buffer has words, finalizes the sentence and returns it.
        """
        if not self.current_words or len(self.current_words) < self.min_words:
            return None

        if self._sentence_ready_to_speak:
            return None

        now = time.time()
        if (now - self.last_sign_time) >= self.pause_threshold:
            sentence = self.nlp.gloss_to_sentence(self.current_words)
            self.completed_sentences.insert(0, sentence)
            self._sentence_ready_to_speak = True
            return sentence

        return None

    def get_current_sentence(self) -> str:
        """Returns the live translated sentence for words currently in the buffer."""
        if not self.current_words:
            return ""
        return self.nlp.gloss_to_sentence(self.current_words)

    def clear(self):
        """Clears the accumulated word buffer and reset state."""
        self.current_words = []
        self.last_word_added = None
        self.last_sign_time = 0.0
        self._sentence_ready_to_speak = False
