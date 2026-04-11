from pyannote.audio import Pipeline
from pydub import AudioSegment
import torch
import os

# 1. Configuration
AUDIO_FILE = "test1.wav"   # Change this to your audio file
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

# 6. Find the speaker with the highest total duration and save their audio
print("\n--- Finding and saving longest speaker ---\n")
longest_speaker = None
max_duration = 0
speaker_combined = {}

for speaker, segments in speaker_segments.items():
    # Combine all segments for this speaker
    combined = segments[0]
    for segment in segments[1:]:
        combined += segment
    
    # Store combined audio and calculate duration
    speaker_combined[speaker] = combined
    duration_ms = len(combined)
    
    if duration_ms > max_duration:
        max_duration = duration_ms
        longest_speaker = speaker

if longest_speaker:
    # Save only the longest speaker's audio
    output_file = os.path.join(OUTPUT_DIR, f"{longest_speaker}.wav")
    speaker_combined[longest_speaker].export(output_file, format="wav")
    print(f"Saved longest speaker ({longest_speaker}) audio to: {output_file}")
    print(f"Total duration: {max_duration / 1000.0:.2f}s")
else:
    print("No speakers found.")