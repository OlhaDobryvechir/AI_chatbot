set CMAKE_ARGS=-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF
set FORCE_CMAKE=1
.venv\Scripts\python -m pip install "llama-cpp-python>=0.3" --no-binary llama-cpp-python --no-cache-dir --force-reinstall --verbose
.venv\Scripts\python -c "import llama_cpp; print(llama_cpp.llama_print_system_info().decode())"
