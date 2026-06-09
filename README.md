# Hologram Depth Tracking

インラインホログラム画像から最小強度投影画像を作成し、その投影画像に対して YOLO + BoT-SORT で 2D トラッキングを行い、最後に `src/depthdetect.jl` で各検出粒子の奥行き位置を推定するサンプルリポジトリです。

## 内容

このリポジトリには、公開用に小さくしたサンプルデータだけを含めています。

- `260106/01_bkgrem/C001H001S0011`: Cam1 の背景除去済みホログラム 10 枚
- `260106/01_bkgrem/C002H001S0011`: Cam2 の背景除去済みホログラム 10 枚
- `260106/05_03_xyproj/C000H001S0011`: 上記から得た投影画像 10 枚
- `260106/02_calibration/C000H001S0010`: 歪み補正係数と焦点距離調整値
- `src/genMinIP.jl`: 2 カメラのホログラムから最小強度投影画像を作成
- `src/yolotrack.py`: YOLO + BoT-SORT による 2D トラッキング
- `src/depthdetect.jl`: トラック CSV とホログラムから奥行き位置を推定
- `src/best.pt`: 粒子検出用 YOLO 重み
- `yolo26n-cls.pt`: BoT-SORT の ReID 用重み

`uv.lock` と `Manifest.toml` は Git 管理しません。Python は `pyproject.toml`、Julia は `Project.toml` から環境を作ります。

## 環境構築

Python:

```bash
uv sync
```

Julia:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## 実行手順

投影画像は同梱済みなので、2D トラッキングから試せます。

```bash
uv run python src/yolotrack.py
```

出力は `runs/C000H001S0011` に作成されます。主なファイルは `tracks_all.csv`、`tracks_with_diameter.csv`、`tracks_summary.csv`、`vis/*.png` です。

ホログラムから投影画像を再生成する場合:

```bash
julia --project=. src/genMinIP.jl
```

奥行き推定を実行する場合:

```bash
julia --project=. src/depthdetect.jl
```

## License

MIT License
