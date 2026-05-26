# RMBG Designer Studio

Browser-only background removal for designer teams. The UI runs ONNX image-segmentation models with Transformers.js v4 and ONNX Runtime directly in the browser, so uploaded images stay on the user's machine.

## Deploy on Netlify

1. Push this folder as a Git repo.
2. In Netlify, create a new site from that repo.
3. Use:
   - Build command: `npm run build`
   - Publish directory: `public`
4. Deploy.

No API key is required for the default browser path. The first run downloads the ONNX weights and the browser caches them for later runs.

## Model Source

The app defaults to `studioludens/birefnet-lite-512`, a browser-ready BiRefNet Lite model. It loads with the `image-segmentation` pipeline and, on WebGPU-capable browsers, uses the fp16 ONNX file at about 94 MB.

`OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX` is included as the `InSPyReNet Ultra` preset. It is tagged for Image Segmentation, Transformers.js, and ONNX, and browser testing reached `Model sẵn sàng` with WebGPU / auto dtype. Its fp16 ONNX file is about 199 MB, so first load is slower than the default stable preset.

Recommended browser setup for the design team:

- Model: `InSPyReNet Ultra`
- Device: `Auto`
- Dtype: `Auto`

`kn4666/bria-rmbg-2.0-web` is still included as the RMBG-2.0 preset. Its quantized ONNX file is about 367 MB and full precision is about 1.02 GB, but current browser testing hits this ONNX Runtime error even after a compatibility retry:

```text
[ShapeInferenceError] Mismatch between number of inferred and declared dimensions. inferred=4 declared=6
```

You can switch the model in the UI:

- `Browser stable`: `studioludens/birefnet-lite-512`, tested for browser loading.
- `InSPyReNet Ultra`: `OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX`, tested for browser loading.
- `RMBG-2.0 kn4666`: `kn4666/bria-rmbg-2.0-web`, public RMBG-2.0 ONNX mirror kept for testing.
- `BRIA chính thức` and `webnn/RMBG-2.0`: these repos currently return 401/gated responses for direct browser fetches.
- `Custom`: use another model id or a same-origin path such as `/models/rmbg`.

If the browser reports `ShapeInferenceError`, the app retries once with ONNX Runtime compatibility options. If it still fails, the remote ONNX export itself is not compatible with that browser/runtime combination; use a patched/self-hosted ONNX model or a server-side deployment.

## License Notes

BRIA's model card states the RMBG-2.0 weights are available for non-commercial use and commercial use requires a BRIA agreement. Confirm the license path before using this for paid production work.

Transformers.js docs also warn that private/gated model tokens should not be used in browser apps because they can leak to users. For a gated official repo, either self-host the ONNX files under your own controlled URL after license approval, or use a server-side/API deployment.

## Local Preview

```bash
npm run serve
```

Open `http://localhost:8888`.

## Designer Workflow

- Drop an image.
- Click `Tải model` once or go straight to `Tách nền`.
- Adjust `Dọn viền` and `Độ mềm alpha`.
- Preview against checker, white, dark, teal, or coral backgrounds.
- Export transparent PNG or alpha mask.
