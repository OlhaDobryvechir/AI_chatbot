# Python Chatbot + Mini Chatbot (neural-network demo)

## Run
```
python -m venv .venv
.venv\Scripts\python -m pip install flask huggingface_hub
.venv\Scripts\python -m pip install llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
.venv\Scripts\python download_model.py      # ~1 GB model into ./data (already done)
.venv\Scripts\python app.py                 # http://localhost:2008
```

## Alternative: llama-cpp-python for old CPUs without AVX
The prebuilt wheels from `.../whl/cpu` are compiled with AVX/AVX2/FMA/F16C
(`llama_print_system_info()` shows `AVX = 1 | AVX2 = 1 | ...`). On a basic x86-64 CPU without AVX
they crash on load ("Illegal instruction" / `0xC000001D`). Build llama-cpp-python from source with
every AVX-family instruction set turned off instead (only SSE2-SSSE3 are used, they are part of every 64-bit AMD/Intel CPU).
The rest of the steps (flask, model download, `app.py`) are the same as in **Run**.

### (1) Python 3.12, Windows 64-bit (AMD64), basic CPU, no AVX
Prerequisite: [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
with the workload **"Desktop development with C++"** (contains the MSVC compiler and CMake). Run in `cmd`:
if you have many modules installed globally, you can use:
python -m venv .venv --system-site-packages
```
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install flask huggingface_hub
set CMAKE_ARGS=-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF
set FORCE_CMAKE=1
.venv\Scripts\python -m pip install "llama-cpp-python>=0.3" --no-binary llama-cpp-python --no-cache-dir --force-reinstall --verbose
.venv\Scripts\python -c "import llama_cpp; print(llama_cpp.llama_print_system_info().decode())"
```
(PowerShell instead of `cmd`: `$env:CMAKE_ARGS="-DGGML_NATIVE=OFF ..."; $env:FORCE_CMAKE="1"`.)

### (2) Python 3.12, Linux Ubuntu 64-bit (amd64), basic CPU, no AVX
Ubuntu 24.04 ships Python 3.12; on 22.04 add it first with `sudo add-apt-repository ppa:deadsnakes/ppa`.
```
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3.12-dev build-essential cmake git
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install flask huggingface_hub
CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF" \
FORCE_CMAKE=1 .venv/bin/python -m pip install "llama-cpp-python>=0.3" --no-binary llama-cpp-python --no-cache-dir --force-reinstall --verbose
.venv/bin/python -c "import llama_cpp; print(llama_cpp.llama_print_system_info().decode())"
.venv/bin/python download_model.py
.venv/bin/python app.py                     # http://localhost:2008
```

### Check
The last command must print `AVX = 0` (or not list AVX at all), and `AVX2`, `FMA`, `F16C` must not be `1`.
`-DGGML_NATIVE=OFF` is important: otherwise the compiler targets the build machine's CPU, so a wheel built
on a modern PC would again crash on the old one.

### Model compatibility
`data/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` works unchanged with this build: GGUF v3, architecture `qwen2`
(supported since llama-cpp-python 0.2.x, so fine with `>=0.3`), quantization `Q4_K_M` (`general.file_type = 15`).
llama.cpp has plain C/SSE implementations of all K-quants, so no AVX is needed - it is only slower
(roughly 2-4x fewer tokens/s than with AVX2; a 1.5B Q4 model is still usable on 4+ cores).
If it is too slow, use a smaller model, e.g. `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` from the same
repository (`Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF`), and put it into `./data` instead of the 1.5B file
(`app.py` loads the first `.gguf` it finds there).

## Structure
| Path | Purpose |
|---|---|
| `app.py` | Flask server, port 2008. `POST /api/chatbot`; every other non-`/api` path serves `html/` |
| `data/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | Local LLM (Qwen2.5-Coder 1.5B Instruct, 4-bit, runs on CPU) |
| `data/python_kb.json` | Python knowledge base searched (BM25) before each answer; best hits are given to the LLM as context |
| `html/index.html`, `js/app.js` | Chatbot UI (EN / NO / UK) |
| `html/minichat.html`, `js/minichat.js` | Neural-network visualisation (SVG) |
| `html/js/model.js` | Vocabulary (15 + 15 numbered words), layer sizes, pretraining / training / test records |
| `html/js/nn.js` | 5-layer network on math.js: forward pass, back-propagation, Adam |

## Mini chatbot data
Input `animal state situation` → output `sound action condition`, e.g. `dog tired night → barks sleeps dark`.
- Pretraining: 140 records (all single words, all word pairs, 50 phrases)
- Training: 12 new phrases (pretraining data is replayed to avoid forgetting)
- Testing: 20 phrases never seen in any set → 20/20 correct after training
