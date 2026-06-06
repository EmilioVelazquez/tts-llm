import soundfile as sf
from kokoro_onnx import Kokoro
import numpy as np
import time
from datetime import datetime
import sys
from pathlib import Path
import asyncio
import argparse

# Configuration Variables
INPUT_DIR = Path("src/input").resolve()
OUTPUT_DIR = Path("output")
MODEL_PATH = Path("src/model/kokoro-v1.0.onnx")
VOICES_PATH = Path("src/voices/voices-v1.0.bin")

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

    # Split text into paragraphs
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        print("Critical Error: No valid paragraphs found in the file.")
        sys.exit(1)

    # 2. Initialization
    print("Loading Kokoro ONNX model...")
    kokoro = Kokoro("src/model/kokoro-v1.0.onnx", "src/voices/voices-v1.0.bin")

    # 3. Parallel Streaming Synthesis
    print(f"Synthesizing {len(text)} characters ({len(paragraphs)} paragraphs) into audio with concurrency {args.concurrency}...")
    start_time = time.time()
    
    semaphore = asyncio.Semaphore(args.concurrency)
    
    # Create tasks for all paragraphs
    tasks = []
    for idx, paragraph in enumerate(paragraphs):
        task = asyncio.create_task(process_chunk(kokoro, paragraph, idx, semaphore, args.voice))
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