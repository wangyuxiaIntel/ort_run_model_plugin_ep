# ort_run_model_plugin_ep

Benchmarks an ONNX model through ONNX Runtime using the **plugin EP (auto-EP) API**
(`Env::RegisterExecutionProviderLibrary` + `SessionOptions::AppendExecutionProvider_V2`).

## Usage

```
cd x64\Release
ort_run_model_plugin_ep.exe -m <model.onnx> [options]
```

| Option | Description |
| --- | --- |
| `-m <path>` | ONNX model path (required) |
| `-t <sec>` | Benchmark duration in seconds (default 10) |
| `-ep <name>` | EP name, matched against `OrtEpDevice::EpName()` |
| `-d <device>` | Device selection, see below |
| `-cg <path>` | OpenVINO `load_config` JSON |
| `-lib <path>` | Plugin EP library (default `onnxruntime_providers_openvino.dll`) |
| `-epname <name>` | Library registration name (default `ov_plugin_ep`) |

### Device syntax

* Normal EP - exactly one device: `-d NPU`
* `.AUTO` EP - ordered priority list: `-d AUTO:NPU,CPU`
  (first entry has the highest priority; inference starts on a lower priority
  device while the higher priority one is still compiling, then switches over)

### Examples

```powershell
# built-in CPU EP (no library registration needed)
ort_run_model_plugin_ep.exe -m model.onnx -ep CPUExecutionProvider -d CPU

# OpenVINO on a single device
ort_run_model_plugin_ep.exe -m model.onnx -ep OpenVINOExecutionProvider -d NPU
ort_run_model_plugin_ep.exe -m model.onnx -ep OpenVINOExecutionProvider -d GPU

# OpenVINO AUTO: NPU preferred, CPU used until the NPU is ready
ort_run_model_plugin_ep.exe -m model.onnx -t 30 -ep OpenVINOExecutionProvider.AUTO -d AUTO:NPU,CPU
```

## Build

```powershell
msbuild ort_run_model_plugin_ep.sln /p:Configuration=Release /p:Platform=x64
```

A post-build step (`CopyRuntimeDependencies`) copies every runtime DLL next to the
executable, so `x64\Release\` can be zipped and run as-is on another machine.

## Self-contained dependencies

All native dependencies are vendored under `third_party\` so the repository can be
cloned and built without installing ONNX Runtime or OpenVINO on the machine.

```
third_party\
?? onnxruntime\
?  ?? include\   ONNX Runtime C/C++ headers (v1.24.1)
?  ?? lib\       onnxruntime.lib + onnxruntime.dll
?                onnxruntime_providers_openvino.dll   (plugin EP factory)
?                onnxruntime_providers_shared.dll
?? openvino\
   ?? bin\       OpenVINO 25.4.1 runtime + CPU/GPU/NPU/AUTO plugins + oneTBB
```

The project file references these through `$(SolutionDir)` only - there are no
machine specific absolute paths.

> **Note:** `onnxruntime_providers_openvino.dll` must be a build that exports
> `CreateEpFactories`. The public `Microsoft.ML.OnnxRuntime.OpenVino` NuGet package
> does **not** ship the plugin-EP capable provider, which is why the binaries are
> vendored instead of restored from NuGet.