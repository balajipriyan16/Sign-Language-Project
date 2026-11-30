"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Text-to-Speech (TTS) Voice Engine (Stage 9)
File: Project Code/src/tts_engine.py

Converts recognized text and synthesized sentences into real-time speech
using Windows SAPI5 (pyttsx3) in non-blocking background worker threads.
"""

import os
import queue
import subprocess
import threading
import time
from typing import Optional
import pyttsx3


class TTSEngine:
    """
    Non-blocking speech synthesizer using pyttsx3 with dynamic rate adjustment,
    speech queue prioritization, non-blocking worker threads, and native Windows
    System.Speech fallback.
    """

    def __init__(self, speech_rate: int = 150, volume: float = 1.0):
        self.speech_rate = speech_rate
        self.volume = volume

        self.speech_queue = queue.Queue()
        self.is_running = True
        self._is_speaking = False
        self._last_spoken_text = ""

        # Start background worker thread
        self.worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.worker_thread.start()

    def _speak_powershell(self, text: str):
        """Fallback offline speech using Windows native System.Speech synthesizer."""
        try:
            clean_text = text.replace("'", "''").replace('"', '`"')
            rate_val = max(-10, min(10, int((self.speech_rate - 150) / 10)))
            cmd = f"Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = {rate_val}; $s.Speak('{clean_text}')"
            subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                capture_output=True,
                creationflags=0x08000000 if os.name == "nt" else 0,  # CREATE_NO_WINDOW
                timeout=15,
            )
        except Exception as err:
            print(f"[TTS Fallback Error] {err}")

    def _speak_one(self, text: str):
        """
        Executes a single vocalization using isolated COM initialization and multi-tier failover.
        Prevents Windows SAPI thread deadlocks across subsequent speech requests.
        """
        # Tier 1: Direct Windows SAPI SpVoice via COM
        if os.name == "nt":
            try:
                import pythoncom
                import win32com.client
                pythoncom.CoInitialize()
                try:
                    speaker = win32com.client.Dispatch("SAPI.SpVoice")
                    # SAPI rate: -10 to +10 (150 WPM maps to 0)
                    speaker.Rate = max(-10, min(10, int((self.speech_rate - 150) / 10)))
                    speaker.Volume = int(self.volume * 100)
                    speaker.Speak(text)
                    return True
                finally:
                    pythoncom.CoUninitialize()
            except Exception:
                pass

        # Tier 2: pyttsx3 with fresh instance
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", int(self.speech_rate))
            engine.setProperty("volume", float(self.volume))
            engine.say(text)
            engine.runAndWait()
            del engine
            return True
        except Exception:
            pass

        # Tier 3: PowerShell System.Speech
        self._speak_powershell(text)
        return True

    def _speech_worker(self):
        """Worker loop that dequeues text items and executes speech sequentially."""
        while self.is_running:
            try:
                item = self.speech_queue.get(timeout=0.1)
                if item is None:
                    break

                text = item.strip() if isinstance(item, str) else ""
                if text:
                    self._is_speaking = True
                    self._last_spoken_text = text
                    self._speak_one(text)
                    self._is_speaking = False

                self.speech_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[TTS Error] Speech worker loop error: {e}")
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[TTS Error] Speech worker loop error: {e}")

    def speak(self, text: str):
        """
        Enqueues text to be spoken asynchronously.
        Does not block the calling video frame loop.
        """
        if text and text.strip():
            self.speech_queue.put(text.strip())

    def speak_sentence(self, sentence: str, clear_pending: bool = True):
        """
        Speaks a synthesized grammatical sentence.
        Optionally clears pending single-word clips so the full sentence is heard cleanly.
        """
        if not sentence or not sentence.strip():
            return
        if clear_pending:
            self.clear_queue()
        self.speak(sentence.strip())

    def clear_queue(self):
        """Discards queued speech requests that have not yet started."""
        while not self.speech_queue.empty():
            try:
                self.speech_queue.get_nowait()
                self.speech_queue.task_done()
            except (queue.Empty, ValueError):
                break

    @property
    def is_speaking(self) -> bool:
        """Returns True if the TTS engine is currently vocalizing speech."""
        return self._is_speaking or not self.speech_queue.empty()

    @property
    def last_spoken(self) -> str:
        """Returns the most recent text spoken by the engine."""
        return self._last_spoken_text

    def stop(self):
        """Stops the worker thread."""
        self.is_running = False
        self.speech_queue.put(None)
