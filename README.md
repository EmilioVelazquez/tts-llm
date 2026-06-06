# TTS LLM

This project uses the Kokoro ONNX model to generate text-to-speech from text files. The application supports processing large files by splitting the text into paragraphs and synthesizing them concurrently.

## Setup

### 1. Virtual Environment
A Python virtual environment should be set up in the `kokoro-env` directory. To run the script, activate the virtual environment and execute the script.

**Activating the Virtual Environment (Windows):**
```powershell
.\kokoro-env\Scripts\activate
```

### 2. Downloading the Models
Because the Kokoro ONNX models are very large, they are not included in the repository. Before running the script, you must download the models and place them in the correct directories:

1. Download the Kokoro ONNX model (`kokoro-v1.0.onnx`) and place it inside the `src/model/` directory.
2. Download the voices file (`voices-v1.0.bin`) and place it inside the `src/voices/` directory.

*(Check the official Kokoro HuggingFace or releases page for download links).*

## Usage

Place the text file you wish to convert into speech in the `src/input` folder. Then, run the `main.py` script and pass the filename as an argument.

```powershell
python main.py --file "my_text_file.txt"
```

### Options

- `--file`: **(Required)** The name of the file to synthesize (must be placed inside the `src/input` folder).
- `--list-voices`: *(Optional)* List all available voice IDs inside the downloaded `.bin` file and exit.
- `--concurrency`: *(Optional)* The number of simultaneous chunks to synthesize in parallel. The default is 4. Increase this for faster generation if your system has enough memory and CPU power.
- `--voice`: *(Optional)* The ID of the voice to use for generation. The default is `af_bella`.

**Example with custom concurrency and voice:**
```powershell
python main.py --file "my_text.txt" --concurrency 8 --voice "am_adam"
```

## Output
The generated audio file will be saved in the `output/` directory with a `.wav` extension and a timestamp appended to the original filename.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
