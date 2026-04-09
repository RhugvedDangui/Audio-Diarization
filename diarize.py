from pyannote.audio import Pipeline
from pydub import AudioSegment
import torch
import os

# 1. Configuration
AUDIO_FILE = "input.wav"   # Change this to your audio file
OUTPUT_DIR = "speaker_outputs"
CONFIG_PATH = "./pyannote_offline/config.yaml"  # Path to your local config

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load the pipeline offline
print("Loading diarization model from local offline files...")
pipeline = Pipeline.from_pretrained(CONFIG_PATH)

# 3. Force the pipeline to use your NVIDIA GPU
if torch.cuda.is_available():
    print("GPU detected! Accelerating processing...")
    pipeline.to(torch.device("cuda"))
else:
    print("Warning: GPU not detected. Running on CPU (this will be slow).")

# 4. Run Diarization
print("Running diarization...")
diarization = pipeline(AUDIO_FILE)

# 5. Process Audio Sub-segments
print("Loading audio file for slicing...")
audio = AudioSegment.from_wav(AUDIO_FILE)

# Dictionary to store audio segments for each speaker
speaker_segments = {}

print("\n--- Results ---\n")
for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"{turn.start:.2f}s → {turn.end:.2f}s : Speaker {speaker}")
    
    # Extract audio segment (pydub works in milliseconds)
    start_ms = int(turn.start * 1000)
    end_ms = int(turn.end * 1000)
    segment = audio[start_ms:end_ms]
    
    # Add segment to the speaker's collection
    if speaker not in speaker_segments:
        speaker_segments[speaker] = []
    speaker_segments[speaker].append(segment)

# 6. Combine and save audio for each speaker
print("\n--- Saving speaker audio files ---\n")
for speaker, segments in speaker_segments.items():
    # Combine all segments for this speaker
    combined = segments[0]
    for segment in segments[1:]:
        combined += segment
    
    # Save to file
    output_file = os.path.join(OUTPUT_DIR, f"{speaker}.wav")
    combined.export(output_file, format="wav")
    print(f"Saved {speaker} audio to: {output_file}")

print(f"\nAll speaker audio files saved in '{OUTPUT_DIR}/' directory")