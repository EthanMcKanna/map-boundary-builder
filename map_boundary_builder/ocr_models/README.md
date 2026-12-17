The reader detects lines with PP-OCRv4, reads crops with the multilingual
PP-OCRv6 tiny recognizer and retries uncertain Latin text with English
PP-OCRv5. The native detector on Apple Silicon and supported Linux builds
and the native tiny recognizer on Apple Silicon use the original model
bytes. A compiled weight index is used only after a whole-file SHA-256
match. ONNX Runtime handles replacements, missing extensions and English
recognition. Set `MAP_BOUNDARY_READER_BACKEND=ort` for the reference path.

The unmodified detector `ch_PP-OCRv4_det_infer.onnx` is from
[`rapidocr-onnxruntime` 1.4.4](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/),
in `rapidocr_onnxruntime/models` inside the wheel. Its SHA-256 is
`d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9`.
The package metadata credits RapidAI/RapidOCR and declares Apache-2.0.

The English PP-OCRv5 assets are also used by the legacy reader.

Source URLs:

- https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.8.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx
- https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.8.0/paddle/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile/ppocrv5_en_dict.txt

SHA-256:

- `en_PP-OCRv5_rec_mobile.onnx`: `c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8`
- `ppocrv5_en_dict.txt`: `e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6`

The files are from RapidAI/RapidOCR ModelScope release assets. The RapidOCR
package metadata declares Apache-2.0 licensing.

Dense text recognition uses the unmodified multilingual PP-OCRv6 tiny
recognizer from [RapidOCR v3.10.0](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx).
The vocabulary is embedded in the ONNX metadata. The file's SHA-256
is `e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b`.
See the [RapidOCR model manifest](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml).
Credits to the PaddleOCR and RapidOCR authors under the
[Apache License 2.0](LICENSE-Apache-2.0.txt).
