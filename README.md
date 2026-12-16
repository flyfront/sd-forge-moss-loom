# sd-forge-moss-artist-embeddings

[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) の MOSS-Image で、絵柄ベクトル(artist embeddings)を `@名前` で使うための拡張です。モデルの重みは変わらないので、`@名前` を書かなければ絵は元のモデルのままです。

## 使い方

1. 絵柄の表(`.safetensors`)を `models/artist_embeddings/` に置きます。
   対応する形式は [KromossArtistTrainer](https://github.com/oron1208/KromossArtistTrainer) で学習したものと、[lodestones/kromoss-artist-embeddings](https://huggingface.co/lodestones/kromoss-artist-embeddings) の表です(後者は CC BY-NC 4.0)。
2. プロンプトのどこかに `@名前` と書きます。例: `@my_style, 1girl, solo, classroom`
   使える名前は画面の「MOSS Artist Embeddings」に出ます。起動後に表を足したら Rescan を押します(生成時にも読み直します)。

`@名前` は文章からは取り除かれ、Qwen3.5 には渡りません。表に無い `@名前` はそのまま文章として残ります。大文字と小文字、空白と `_` は区別しません。

### ネガティブプロンプト

「Add the same @name to the negative prompt」(既定 ON)は、プロンプトに書いた `@名前` をネガティブにも自動で足します。足した内容は PNG info のネガティブにそのまま残ります。

プロンプト側だけに付けると、CFG が画風の差まで強めるので、色と光が派手になります。派手なほうがよいときや、配布元がプロンプト側だけの使い方を勧めているときは OFF にします。ネガティブに `@名前` が既に書いてあれば、何も足しません。

### 複数の絵柄と途中からの切り替え

- `@a, @b` のように並べると両方が効きます。
- `[@a::0.3]` のような Prompt Editing で、途中から付けたり外したりできます。このときはネガティブ側も自分で同じように書いてください。
- `(@a:1.2)` の重みには対応していません。重みは無視され、コンソールに表示されます。

### 動作の範囲

- Forge Neo 本体の MOSS-Image 対応(`MOSSImage`)だけで動きます。ほかのモデルでは何もせず、`@名前` は普通の文字として扱われます。
- Hires. fix、バッチ、[sd-forge-negpip](https://github.com/flyfront/sd-forge-negpip) との併用を確認しています。
- ADetailer の描き直しで使うには、ADetailer の設定「Script names to apply to ADetailer」に `moss_artist_embeddings` を足します(未確認)。

## English

Use artist embeddings with MOSS-Image in Forge Neo by writing `@name` in the prompt. Put the tables (`.safetensors`, from KromossArtistTrainer or lodestones/kromoss-artist-embeddings) into `models/artist_embeddings/`. The name is removed from the text and its vector is prepended to the Qwen3.5 output; the model weights are not changed.

By default the same `@name` is also added to the negative prompt. Without it CFG amplifies the style as well, which makes colors and highlights stronger. Weights such as `(@name:1.2)` are not supported.

## Test

```
python -m unittest discover -s tests
```

## License

MIT
