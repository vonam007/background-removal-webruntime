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

The app defaults to `Khoanh vùng + cutout`: designers draw one or more outline selections on the original image, then the app crops those regions, runs the selected cutout model on each crop, and gates the output to the selected outline. This avoids class-based helper models and lets the user decide exactly what should stay.

`OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX` is included as the `InSPyReNet Ultra` preset. It is tagged for Image Segmentation, Transformers.js, and ONNX, and browser testing reached `Model sẵn sàng` with WebGPU / auto dtype. Its fp16 ONNX file is about 199 MB, so first load is slower than the default stable preset.

`studioludens/birefnet-lite-512` is still available as `Browser stable`, a browser-ready BiRefNet Lite model. It loads with the `image-segmentation` pipeline and, on WebGPU-capable browsers, uses the fp16 ONNX file at about 94 MB.

Recommended browser setup for the design team:

- Mode: `Khoanh vùng + cutout`
- Model: `InSPyReNet Ultra`
- Device: `Auto`
- Dtype: `Auto`

You can switch the model in the UI:

- `Browser stable`: `studioludens/birefnet-lite-512`, tested for browser loading.
- `InSPyReNet Ultra`: `OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX`, tested for browser loading.
- `Custom`: use another model id or a same-origin path such as `/models/rmbg`.

InSPyReNet is a salient-object segmentation/background-removal model. In this browser app it outputs a foreground mask that the UI turns into a transparent PNG, an alpha mask export, and editable edge/alpha previews. It is not a prompt-based model and does not provide object labels or prompt selection by itself, so the outline mode uses user-drawn regions as the selection guide.

## License Notes

Check each selected model's license before using it for paid production work. Do not place private Hugging Face tokens in this browser app; anything shipped to the frontend can be inspected by users.

## Local Preview

```bash
npm run serve
```

Open `http://localhost:8888`.

## Designer Workflow

- Drop an image.
- In `Khoanh vùng + cutout`, draw one or more outlines around the subject areas to keep.
- Click `Tải model` once or go straight to `Tách nền`.
- Use `Hoàn tác nét` or `Xóa vùng vẽ` to adjust the outlines.
- Adjust `Dọn viền` and `Độ mềm alpha`.
- Preview against checker, white, dark, teal, or coral backgrounds.
- Export transparent PNG or alpha mask.
