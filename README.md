# ONNX Model Loader

Loads ONNX files into Unity Inference Engine models at runtime, in players as in the Editor. The model matches what the Editor importer makes from the same file.

[OpenUPM](https://openupm.com/packages/tools.doji.onnx-model-loader/) · [Documentation](https://docs.doji-tech.com/tools.doji.onnx-model-loader/) · [Changelog](tools.doji.onnx-model-loader/CHANGELOG.md) · [More packages](https://www.doji-tech.com/)

## Installation

<details>
<summary>Install from OpenUPM</summary>

1. In **Edit > Project Settings > Package Manager**, add a scoped registry:
   - Name: `OpenUPM`
   - URL: `https://package.openupm.com`
   - Scope: `tools.doji`
2. In **Window > Package Manager**, open **My Registries** and install **ONNX Model Loader**.

Or, with the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html): `openupm add tools.doji.onnx-model-loader`

</details>

## Usage

```csharp
using Doji.AI;
using Unity.InferenceEngine;

Model model = OnnxModelLoader.Load(Path.Combine(Application.persistentDataPath, "model.onnx"));
using var worker = new Worker(model, BackendType.GPUCompute);
```

`Load` reads a local file, and the external weights next to it. On Android and Web, `StreamingAssets` isn't a local file: copy the model to `Application.persistentDataPath` first. [Loading models](docs/manual/loading-models.md) covers metadata, external weights and errors.

The converter uses internal APIs of Inference Engine, so each release supports one Inference Engine version. This release supports 2.6.1.

[AI Model Hub](https://github.com/julienkay/tools.doji.model-hub) converts the ONNX models it downloads with this package, in the Editor and in players.

## Development

Open `projects/ONNX Model Loader` in Unity to work on the package and run its EditMode tests.

## Acknowledgements

- [Unity Inference Engine](https://docs.unity3d.com/Packages/com.unity.ai.inference@latest), whose Editor importer this loader matches.
- [ONNX](https://onnx.ai/), the model format.

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/)</sub>
