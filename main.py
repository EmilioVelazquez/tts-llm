import soundfile as sf
from kokoro_onnx import Kokoro
import numpy as np
import time
from datetime import datetime
import sys
from pathlib import Path
import asyncio
import argparse
import re

# Configuration Variables
INPUT_DIR = Path("src/input").resolve()
OUTPUT_DIR = Path("output")
MODEL_PATH = Path("src/model/kokoro-v1.0.onnx")
VOICES_PATH = Path("src/voices/voices-v1.0.bin")

def split_text(text, max_chars=400):
    """Splits text into chunks of max_chars, preferring to break at punctuation or spaces."""
    chunks = []
    # Replace whitespace with single spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    while text:
        if len(text) <= max_chars:
            chunks.append(text)
            break
            
        # Find the last sentence terminator within max_chars
        match = re.search(r'([.?!])\s', text[:max_chars][::-1])
        if match:
            split_idx = max_chars - match.start()
            chunks.append(text[:split_idx].strip())
            text = text[split_idx:].strip()
            continue
            
        # If no sentence terminator, try finding a comma
        match = re.search(r'([,])\s', text[:max_chars][::-1])
        if match:
            split_idx = max_chars - match.start()
            chunks.append(text[:split_idx].strip())
            text = text[split_idx:].strip()
            continue
            
        # If no punctuation, just split at the last space
        match = re.search(r'\s', text[:max_chars][::-1])
        if match:
            split_idx = max_chars - match.start()
            chunks.append(text[:split_idx].strip())
            text = text[split_idx:].strip()
            continue
            
        # If no spaces (very long word), force split
        chunks.append(text[:max_chars])
        text = text[max_chars:]
        
    return chunks

async def process_chunk(kokoro, chunk_text, chunk_idx, semaphore, voice_id):
    """Processes a single text chunk into audio using a semaphore to limit concurrency."""
    async with semaphore:
        print(f"  -> Generating audio for chunk {chunk_idx + 1}...")
        
        # collect samples from the stream
        audio_chunks = []
        sample_rate = 24000
        
        # create_stream expects plain text and yields audio samples
        stream = kokoro.create_stream(
            chunk_text,
            voice=voice_id,
            speed=1.0,
            lang="en-us"
        )
        
        async for samples, sr in stream:
            audio_chunks.append(samples)
            sample_rate = sr
            
        if not audio_chunks:
            return chunk_idx, None, sample_rate
            
        # concatenate samples for text chunk
        chunk_audio = np.concatenate(audio_chunks)
        print(f"  <- Completed chunk {chunk_idx + 1}")
        return chunk_idx, chunk_audio, sample_rate

async def main():
    parser = argparse.ArgumentParser(description="TTS using Kokoro ONNX")
    parser.add_argument("--file", type=str, help="Input text file name (must be in src/input/)")
    parser.add_argument("--concurrency", type=int, default=4, help="Number of concurrent chunks to process")
    parser.add_argument("--voice", type=str, default="af_bella", help="Voice ID to use (default: af_bella)")
    parser.add_argument("--list-voices", action="store_true", help="List all available voices and exit")
    args = parser.parse_args()

    # 0. Check for model files
    if not MODEL_PATH.exists() or not VOICES_PATH.exists():
        print(f"Critical Error: Model files not found.")
        print(f"Please ensure {MODEL_PATH} and {VOICES_PATH} exist.")
        print("Check the README.md for download instructions.")
        sys.exit(1)

    if args.list_voices:
        print("Loading Kokoro ONNX model to fetch voices...")
        kokoro = Kokoro(str(MODEL_PATH), str(VOICES_PATH))
        voices = kokoro.get_voices()
        print("\nAvailable voices:")
        for voice in voices:
            print(f"  - {voice}")
        sys.exit(0)

    if not args.file:
        print("Critical Error: --file is required unless using --list-voices.")
        parser.print_help()
        sys.exit(1)

    input_file = (INPUT_DIR / args.file).resolve()
    
    # Ensure the input and output directories exist
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Validation and Dynamic Path Construction
    if not input_file.is_relative_to(INPUT_DIR):
        print(f"Critical Error: File must be inside {INPUT_DIR}")
        sys.exit(1)

    if not input_file.exists():
        print(f"Critical Error: '{input_file}' does not exist.")
        sys.exit(1)
        
    # Generate the timestamp in HH-MM-SS-DD-MM-YY format
    timestamp = datetime.now().strftime("%H-%M-%S-%d-%m-%y")
    
    # Construct the output filename dynamically using the input's stem
    output_filename = f"{input_file.stem}_{timestamp}.wav"
    output_file = OUTPUT_DIR / output_filename

    # Ensure the output directory exists before processing
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Enforce UTF-8 to prevent charmap decoding errors
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        print("Critical Error: The input file is empty.")
        sys.exit(1)

    # Split text into smaller chunks to prevent exceeding Kokoro's 510 phoneme limit
    text_chunks = split_text(text, max_chars=400)
    if not text_chunks:
        print("Critical Error: No valid text chunks found in the file.")
        sys.exit(1)

    # 2. Initialization
    print("Loading Kokoro ONNX model...")
    kokoro = Kokoro("src/model/kokoro-v1.0.onnx", "src/voices/voices-v1.0.bin")

    # 3. Parallel Streaming Synthesis
    print(f"Synthesizing {len(text)} characters ({len(text_chunks)} chunks) into audio with concurrency {args.concurrency}...")
    start_time = time.time()
    
    semaphore = asyncio.Semaphore(args.concurrency)
    
    # Create tasks for all chunks
    tasks = []
    for idx, chunk_text in enumerate(text_chunks):
        task = asyncio.create_task(process_chunk(kokoro, chunk_text, idx, semaphore, args.voice))
        tasks.append(task)
        
    # Run them concurrently and wait for all to finish
    results = await asyncio.gather(*tasks)
    
    # 4. Assembly & Export
    print("Concatenating chunks and writing to disk...")
    # Results are (chunk_idx, audio_array, sample_rate)
    # Sort them by chunk_idx to ensure correct order
    results.sort(key=lambda x: x[0])
    
    final_audio_chunks = []
    sample_rate = 24000
    for chunk_idx, audio_data, sr in results:
        if audio_data is not None:
            final_audio_chunks.append(audio_data)
            sample_rate = sr
            
    if not final_audio_chunks:
        print("Error: Failed to generate audio chunks. Check text formatting.")
        sys.exit(1)
        
    final_audio = np.concatenate(final_audio_chunks)
    sf.write(output_file, final_audio, sample_rate)

    elapsed = time.time() - start_time
    print(f"Success. Audio saved to '{output_file}' in {elapsed:.2f} seconds.")

if __name__ == "__main__":
    asyncio.run(main())