# sd-forge-moss-loom

An extension for [Stable Diffusion WebUI Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo): use the dictionaries trained with [MOSS Loom](https://github.com/oron1208/MossLoom) on MOSS-Image by writing `@keyword` in the prompt.

- `@keyword` is taken out of the text, and the keyword's vectors are prepended to the Qwen3.5 output, as MOSS Loom's ComfyUI node does. A dictionary may hold 1 to 16 vectors per keyword.
- The model weights are not changed. Without `@keyword` the image is the same as without the extension.
- By default the same `@keyword` is also added to the negative prompt (see below).
- A LoRA that MOSS Loom trained together with a dictionary is used with Forge Neo's own `<lora:name:1>`.
- Other models are left alone: there `@keyword` is ordinary text.

## Install

Extensions > Install from URL: `https://github.com/flyfront/sd-forge-moss-loom`, then restart Forge Neo.

## Usage

1. Put the dictionaries (`.safetensors`) into `models/moss_loom/` (subfolders are fine). Not into `models/embeddings/`, which is Forge Neo's folder for Textual Inversion.
2. Write `@keyword` anywhere in the prompt, e.g. `@my_style, 1girl, solo, classroom`. The panel lists the keywords that were found, with the number of vectors (K) and the model the dictionary was trained on when it says so. Press Rescan after adding a file (the folder is also rescanned at every generation).
3. With a LoRA trained on the dictionary: `@my_style, 1girl, solo, classroom <lora:my_style_lora:1>`.

Case, spaces and `_` make no difference (`@My_Style` is `@my style`). An `@word` that no dictionary has stays in the text. `@a, @b` uses both, in the written order.

Supported files: MOSS Loom dictionaries (`weight` of shape [N, 4096] or [N, K, 4096] with `vocab_json` in the metadata), and the older tables of the same format from KromossArtistTrainer and [lodestones/kromoss-artist-embeddings](https://huggingface.co/lodestones/kromoss-artist-embeddings) (CC BY-NC 4.0). Dictionaries that need a LoRA to be loaded with them (`requires_lora`) are skipped. To make a dictionary, see MOSS Loom; this extension only reads them.

### Dictionaries to try

- `@ooo`: the examples of MOSS Loom, [examples/ooo](https://github.com/oron1208/MossLoom/tree/main/examples/ooo). Dictionaries with K = 1 to 16 for Kromoss v3, and a K = 1 dictionary with its LoRA for MOSS-Image Base.
- `@fyfnt`: the style of my FFF_MOSS-Alba, a dictionary and its LoRA for MOSS-Image SFT, [flyfront/FFF_MOSS-Alba-Loom](https://huggingface.co/flyfront/FFF_MOSS-Alba-Loom).

### Negative prompt

"Add the same @keyword to the negative prompt" is on by default. The added text is visible in the negative prompt of the PNG info. Nothing is added when the negative prompt already has an `@keyword`.

With the vectors on the positive side only, CFG also amplifies the style itself. In my tests the images became brighter with more blown-out highlights, and details written in the prompt (skin color, "watercolor") were followed less often. On both sides the colors settle and the details are kept, but the style is somewhat weaker. Turn it off for the stronger look, or when the author of a dictionary recommends the positive side only (MOSS Loom's ComfyUI workflows apply it to the positive side only).

### LoRA trigger word

MOSS Loom adds a trigger word (by default the keyword) to the start of the captions when it trains a LoRA, and its workflows ask you to write that word at the start of the prompt. In my test (one SFT dictionary and its LoRA) leaving it out gave almost the same style, while writing it made MOSS-Image draw the word as text on signs in 4 of 16 images. Try without it first.

### Prompt editing and weights

- Prompt editing such as `[@a::0.3]` adds or removes a keyword part of the way. Write the same in the negative prompt yourself.
- Weights such as `(@a:1.2)` are not supported. They are ignored and reported in the console.

### Compatibility

- Works with Forge Neo's built-in MOSS-Image support. Tested with Forge Neo 2.34: txt2img, Hires. fix, batches and [sd-forge-negpip](https://github.com/flyfront/sd-forge-negpip).
- For ADetailer, add `moss_loom` to its setting "Script names to apply to ADetailer" (not tested).
- It relies on Forge Neo internals (`get_learned_conditioning`, `setup_conds`), so a Forge Neo update may break it.

Made for personal use, written with AI assistance.

## 日本語

[MOSS Loom](https://github.com/oron1208/MossLoom) で学習した辞書を、Forge Neo の MOSS-Image でプロンプトに `@登録名` と書いて使う拡張です。`@登録名` は文章から外れ、そのベクトル(1 語あたり 1～16 本)が Qwen3.5 の出力の先頭に足されます。モデルの重みは変わらないので、`@登録名` を書かなければ絵は拡張なしと同じです。

- 辞書を `models/moss_loom/` に置き、プロンプトに `@登録名` を書きます(`models/embeddings/` は Forge Neo の Textual Inversion 用なので使いません)。辞書と組で学んだ LoRA は `<lora:名前:1>` で付けます。
- 試せる辞書: `@ooo` は MOSS Loom の [examples/ooo](https://github.com/oron1208/MossLoom/tree/main/examples/ooo)(Kromoss v3 用の K=1～16 と、MOSS-Image Base 用の K=1 + LoRA)。`@fyfnt` は FFF_MOSS-Alba の画風で、SFT 用の辞書と LoRA を [flyfront/FFF_MOSS-Alba-Loom](https://huggingface.co/flyfront/FFF_MOSS-Alba-Loom) に置いています。
- 既定で、同じ `@登録名` をネガティブにも足します。ポジティブ側だけだと CFG が画風そのものまで強め、明るく白飛びが増え、肌の色や画材などの指定が効きにくくなりました。両側に付けると落ち着き、指定も守られますが、画風は少し弱まります。強く出したいとき、または辞書の作者がポジティブ側だけを勧めているときは OFF にします。
- LoRA の学習時のトリガー文字(既定は登録名)は、書かなくても画風はほぼ同じでした。書くと看板などに文字として描かれることがあったので、まず書かずに試してください。
- `(@名前:1.2)` の重みには対応していません。

## Test

```
python -m unittest discover -s tests
```

The tests of `tests/test_tables.py` that read vectors need torch and safetensors (for example Forge Neo's venv); without them they are skipped.

## License

MIT
