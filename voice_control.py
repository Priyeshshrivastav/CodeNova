import speech_recognition as sr
import threading
import time

class VoiceController:
    def __init__(self, voice_assist):
        self.recognizer = sr.Recognizer()
        self.voice = voice_assist
        self.is_listening = False
        self.command_queue = []
        self.running = True
        self.detection_active = False
        
        # Adjust for ambient noise
        with sr.Microphone() as source:
            self.recognizer.adjust_for_ambient_noise(source)
        
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()
        print("🎙️ Voice Controller initialized and listening...")

    def _listen_loop(self):
        while self.running:
            try:
                with sr.Microphone() as source:
                    audio = self.recognizer.listen(source, timeout=2, phrase_time_limit=3)
                
                command = self.recognizer.recognize_google(audio).lower()
                print(f"User said: {command}")
                
                if "start detection" in command:
                    self.detection_active = True
                    self.voice.speak("Detection mode activated")
                elif "stop" in command:
                    self.detection_active = False
                    self.voice.speak("Detection paused")
                elif "describe surroundings" in command or "look" in command:
                    self.command_queue.append("describe")
                
            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                continue
            except Exception as e:
                print(f"Voice Recognition Error: {e}")
                time.sleep(1)

    def get_and_clear_command(self):
        if self.command_queue:
            cmd = self.command_queue.pop(0)
            return cmd
        return None

    def stop(self):
        self.running = False
