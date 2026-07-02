from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from queue import Queue
from threading import Thread
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

from src.utils import get_logger
from src.utils import ensure_dir

log = get_logger("src.data.chart_pipeline")


@dataclass
class ChartRenderConfig:
    image_size: int = 64
    candles: int = 30
    include_volume: bool = True
    include_ma: bool = True


@dataclass
class InstrumentRenderCache:
    frame: pd.DataFrame
    date_to_pos: dict[pd.Timestamp, int]


def build_chart_manifest(samples: pd.DataFrame, horizon: int, output_dir: Path, *, candles: int = 30) -> pd.DataFrame:
    out = samples.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce").dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    out["horizon"] = int(horizon)
    out["chart_window_end"] = out["datetime"]
    out["chart_window_start"] = out.groupby("instrument")["datetime"].shift(candles - 1)
    out["chart_window_start"] = out["chart_window_start"].fillna(out["datetime"])
    out["chart_id"] = out.apply(lambda r: f"{r['datetime']:%Y%m%d}_{r['instrument']}_h{int(r['horizon'])}", axis=1)
    img_dir = Path(output_dir) / f"h{horizon}" / "images"
    ensure_dir(img_dir)
    out["chart_path"] = out["chart_id"].map(lambda cid: str(img_dir / f"{cid}.pgm"))
    return out[
        [
            "datetime",
            "instrument",
            "horizon",
            "chart_id",
            "chart_window_start",
            "chart_window_end",
            "chart_path",
        ]
    ].copy()


def _normalise(series: np.ndarray) -> np.ndarray:
    if len(series) == 0:
        return series
    series = np.asarray(series, dtype=float)
    finite = np.isfinite(series)
    if not finite.any():
        return np.full(series.shape, 0.5, dtype=float)
    lo = np.nanmin(series)
    hi = np.nanmax(series)
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return np.full_like(series, 0.5, dtype=float)
    return (series - lo) / (hi - lo)


def render_chart_array(window: pd.DataFrame, cfg: ChartRenderConfig) -> np.ndarray:
    size = int(cfg.image_size)
    canvas = np.full((size, size), 255, dtype=np.uint8)
    if window.empty:
        return canvas
    window = window.sort_values("datetime").tail(cfg.candles).copy()
    price_cols = [c for c in ["open", "high", "low", "close"] if c in window.columns]
    if len(price_cols) < 4:
        return canvas
    px = window[price_cols].astype(float)
    pmin = float(np.nanmin(px[["low"]].to_numpy()))
    pmax = float(np.nanmax(px[["high"]].to_numpy()))
    if not np.isfinite(pmin) or not np.isfinite(pmax) or abs(pmax - pmin) < 1e-12:
        pmin, pmax = 0.0, 1.0
    body_top = int(size * (0.70 if cfg.include_volume else 0.95))
    x_positions = np.linspace(2, size - 3, len(window)).astype(int)
    for i, (_, row) in enumerate(window.iterrows()):
        x = x_positions[i]
        low_y = int((1.0 - (float(row["low"]) - pmin) / (pmax - pmin + 1e-12)) * (body_top - 1))
        high_y = int((1.0 - (float(row["high"]) - pmin) / (pmax - pmin + 1e-12)) * (body_top - 1))
        open_y = int((1.0 - (float(row["open"]) - pmin) / (pmax - pmin + 1e-12)) * (body_top - 1))
        close_y = int((1.0 - (float(row["close"]) - pmin) / (pmax - pmin + 1e-12)) * (body_top - 1))
        canvas[min(low_y, high_y) : max(low_y, high_y) + 1, x] = 80
        top = min(open_y, close_y)
        bottom = max(open_y, close_y)
        left = max(0, x - 1)
        right = min(size - 1, x + 1)
        fill = 30 if float(row["close"]) >= float(row["open"]) else 150
        canvas[top : bottom + 1, left : right + 1] = fill
    if cfg.include_ma:
        for ma_col, shade in [("ma_5", 40), ("ma_20", 100)]:
            if ma_col not in window.columns:
                continue
            series = window[ma_col].astype(float).to_numpy()
            normed = _normalise(series)
            ys = np.clip(((1.0 - normed) * (body_top - 1)).round().astype(int), 0, body_top - 1)
            for i in range(1, len(ys)):
                x0, x1 = int(x_positions[i - 1]), int(x_positions[i])
                y0, y1 = int(ys[i - 1]), int(ys[i])
                steps = max(abs(int(x1 - x0)), abs(int(y1 - y0)), 1)
                for step in range(steps + 1):
                    xx = int(round(x0 + (x1 - x0) * step / steps))
                    yy = int(round(y0 + (y1 - y0) * step / steps))
                    canvas[min(size - 1, max(0, yy)), min(size - 1, max(0, xx))] = shade
    if cfg.include_volume and "volume" in window.columns:
        vol = _normalise(window["volume"].astype(float).fillna(0.0).to_numpy())
        vol_top = body_top + 2
        for i, vv in enumerate(vol):
            x = x_positions[i]
            bar_h = int(vv * max(1, size - vol_top - 1))
            canvas[size - bar_h : size, max(0, x - 1) : min(size, x + 2)] = 180
    return canvas


def save_pgm(array: np.ndarray, path: Path) -> None:
    ensure_dir(path)
    h, w = array.shape
    header = f"P2\n{w} {h}\n255\n"
    body = "\n".join(" ".join(str(int(v)) for v in row) for row in array)
    path.write_text(header + body + "\n", encoding="ascii")


def load_pgm(path: Path) -> np.ndarray:
    text = path.read_text(encoding="ascii").strip().split()
    if text[0] != "P2":
        raise ValueError(f"unsupported PGM file: {path}")
    width = int(text[1])
    height = int(text[2])
    maxv = int(text[3])
    data = np.array([int(x) for x in text[4:]], dtype=np.float32).reshape(height, width)
    return data / max(maxv, 1)


def pgm_to_pil(path: Path) -> Image.Image:
    arr = (load_pgm(path) * 255.0).clip(0, 255).astype(np.uint8)
    rgb = np.repeat(arr[..., None], 3, axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def chart_array_to_pil(array: np.ndarray) -> Image.Image:
    rgb = np.repeat(array[..., None], 3, axis=-1)
    return Image.fromarray(rgb.astype(np.uint8), mode="RGB")


def _build_instrument_render_cache(price_panel: pd.DataFrame) -> dict[str, InstrumentRenderCache]:
    panel = price_panel.copy()
    panel["datetime"] = pd.to_datetime(panel["datetime"], errors="coerce").dt.normalize()
    panel["instrument"] = panel["instrument"].astype(str)
    caches: dict[str, InstrumentRenderCache] = {}
    for inst, g in panel.groupby("instrument", sort=False):
        ordered = g.sort_values("datetime").reset_index(drop=True)
        date_to_pos = {pd.Timestamp(dt): int(i) for i, dt in enumerate(ordered["datetime"].tolist())}
        caches[str(inst)] = InstrumentRenderCache(frame=ordered, date_to_pos=date_to_pos)
    return caches


def _window_from_cache(
    caches: dict[str, InstrumentRenderCache],
    instrument: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    cache = caches.get(str(instrument))
    if cache is None:
        return pd.DataFrame()
    end_pos = cache.date_to_pos.get(pd.Timestamp(end))
    if end_pos is None:
        return pd.DataFrame(columns=cache.frame.columns)
    start_pos = cache.date_to_pos.get(pd.Timestamp(start))
    if start_pos is None:
        start_pos = max(0, end_pos - max(0, len(cache.frame) - 1))
    if start_pos > end_pos:
        start_pos = end_pos
    return cache.frame.iloc[start_pos : end_pos + 1]


def render_manifest_images(manifest: pd.DataFrame, price_panel: pd.DataFrame, cfg: ChartRenderConfig) -> pd.DataFrame:
    out = manifest.copy()
    caches = _build_instrument_render_cache(price_panel)
    for row in out.itertuples(index=False):
        window = _window_from_cache(caches, str(row.instrument), pd.Timestamp(row.chart_window_start), pd.Timestamp(row.chart_window_end))
        image = render_chart_array(window, cfg)
        save_pgm(image, Path(row.chart_path))
    return out


def render_manifest_pil_images(manifest: pd.DataFrame, price_panel: pd.DataFrame, cfg: ChartRenderConfig) -> list[Image.Image]:
    caches = _build_instrument_render_cache(price_panel)
    images: list[Image.Image] = []
    for row in manifest.itertuples(index=False):
        window = _window_from_cache(caches, str(row.instrument), pd.Timestamp(row.chart_window_start), pd.Timestamp(row.chart_window_end))
        if window.empty:
            images.append(Image.fromarray(np.full((cfg.image_size, cfg.image_size, 3), 255, dtype=np.uint8), mode="RGB"))
            continue
        images.append(chart_array_to_pil(render_chart_array(window, cfg)))
    return images


def _render_batch_worker(
    rows: list[dict[str, object]],
    price_panel: pd.DataFrame,
    cfg: ChartRenderConfig,
) -> tuple[list[dict[str, object]], list[Image.Image]]:
    caches = _build_instrument_render_cache(price_panel)
    images: list[Image.Image] = []
    for row in rows:
        window = _window_from_cache(
            caches,
            str(row["instrument"]),
            pd.Timestamp(row["chart_window_start"]),
            pd.Timestamp(row["chart_window_end"]),
        )
        if window.empty:
            images.append(Image.fromarray(np.full((cfg.image_size, cfg.image_size, 3), 255, dtype=np.uint8), mode="RGB"))
        else:
            images.append(chart_array_to_pil(render_chart_array(window, cfg)))
    return rows, images


def iter_rendered_image_batches(
    manifest: pd.DataFrame,
    price_panel: pd.DataFrame,
    cfg: ChartRenderConfig,
    *,
    batch_size: int,
    num_workers: int = 1,
) -> Iterable[tuple[pd.DataFrame, list[Image.Image]]]:
    batch_size = max(1, int(batch_size))
    worker_count = max(1, int(num_workers))
    rows_buffer: list[dict[str, object]] = []
    for row in manifest.itertuples(index=False):
        rows_buffer.append(row._asdict())
        if len(rows_buffer) >= batch_size:
            break
    if worker_count <= 1:
        caches = _build_instrument_render_cache(price_panel)
        images: list[Image.Image] = []
        rows: list[dict] = []
        for row in manifest.itertuples(index=False):
            rows.append(row._asdict())
            window = _window_from_cache(caches, str(row.instrument), pd.Timestamp(row.chart_window_start), pd.Timestamp(row.chart_window_end))
            if window.empty:
                images.append(Image.fromarray(np.full((cfg.image_size, cfg.image_size, 3), 255, dtype=np.uint8), mode="RGB"))
            else:
                images.append(chart_array_to_pil(render_chart_array(window, cfg)))
            if len(images) >= batch_size:
                if rows:
                    last = rows[-1]
                    log.info(
                        "chart_render batch_ready size=%s last_chart=%s instrument=%s horizon=%s",
                        len(images),
                        last.get("chart_id"),
                        last.get("instrument"),
                        last.get("horizon"),
                    )
                yield pd.DataFrame(rows), images
                images = []
                rows = []
        if images:
            if rows:
                last = rows[-1]
                log.info(
                    "chart_render batch_ready size=%s last_chart=%s instrument=%s horizon=%s",
                    len(images),
                    last.get("chart_id"),
                    last.get("instrument"),
                    last.get("horizon"),
                )
            yield pd.DataFrame(rows), images
        return
    all_rows = [row._asdict() for row in manifest.itertuples(index=False)]
    chunks = [all_rows[start : start + batch_size] for start in range(0, len(all_rows), batch_size)]
    with ProcessPoolExecutor(max_workers=worker_count) as ex:
        futures = [ex.submit(_render_batch_worker, chunk, price_panel, cfg) for chunk in chunks]
        for fut in futures:
            rows, images = fut.result()
            if rows:
                last = rows[-1]
                log.info(
                    "chart_render batch_ready size=%s last_chart=%s instrument=%s horizon=%s",
                    len(images),
                    last.get("chart_id"),
                    last.get("instrument"),
                    last.get("horizon"),
                )
            yield pd.DataFrame(rows), images


def deterministic_chart_embedding(image: np.ndarray, embedding_dim: int = 32) -> np.ndarray:
    flat = image.astype(np.float32).reshape(-1)
    grid = int(np.sqrt(embedding_dim))
    if grid * grid < embedding_dim:
        grid += 1
    h, w = image.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    feats: list[float] = []
    for yi in range(grid):
        for xi in range(grid):
            patch = image[ys[yi] : ys[yi + 1], xs[xi] : xs[xi + 1]]
            feats.append(float(patch.mean()) if patch.size else 0.0)
    diff_h = np.abs(np.diff(image, axis=0)).mean()
    diff_w = np.abs(np.diff(image, axis=1)).mean()
    stats = np.array([float(image.mean()), float(image.std()), float(diff_h), float(diff_w)], dtype=np.float32)
    vec = np.array(feats[: max(0, embedding_dim - len(stats))], dtype=np.float32)
    if len(vec) < embedding_dim - len(stats):
        vec = np.pad(vec, (0, embedding_dim - len(stats) - len(vec)))
    emb = np.concatenate([stats, vec], axis=0)[:embedding_dim]
    norm = float(np.linalg.norm(emb))
    return emb if norm <= 1e-12 else emb / norm


def _encode_chart_manifest_deterministic(manifest: pd.DataFrame, *, encoder_name: str, embedding_dim: int) -> pd.DataFrame:
    rows = []
    for row in manifest.itertuples(index=False):
        image = load_pgm(Path(row.chart_path))
        emb = deterministic_chart_embedding(image, embedding_dim=embedding_dim)
        out = {
            "datetime": pd.Timestamp(row.datetime),
            "instrument": str(row.instrument),
            "horizon": int(row.horizon),
            "chart_embedding_source": encoder_name,
        }
        for i, value in enumerate(emb):
            out[f"chart_emb_{i:03d}"] = float(value)
        rows.append(out)
    return pd.DataFrame(rows)


def _encode_chart_manifest_clip(
    manifest: pd.DataFrame,
    *,
    encoder_name: str,
    embedding_dim: int | None,
    batch_size: int,
    device: str,
    rendered_images: list[Image.Image] | None = None,
    rendered_batches: Iterable[tuple[pd.DataFrame, list[Image.Image]]] | None = None,
) -> pd.DataFrame:
    import torch
    if not hasattr(torch, "float8_e8m0fnu") and hasattr(torch, "float8_e4m3fn"):
        # transformers may probe this dtype on newer releases even when the local
        # torch build only exposes the standard float8 variants.
        torch.float8_e8m0fnu = torch.float8_e4m3fn
    from transformers import CLIPModel, CLIPProcessor

    model_id = encoder_name
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id)
    model = model.to(device)
    if device.startswith("cuda"):
        model = model.half()
    model.eval()

    rows = []
    total = 0

    def _iter_chunks():
        if rendered_batches is not None:
            yield from rendered_batches
            return
        for start in range(0, len(manifest), max(1, batch_size)):
            chunk = manifest.iloc[start : start + max(1, batch_size)].copy()
            images = rendered_images[start : start + len(chunk)] if rendered_images is not None else [pgm_to_pil(Path(p)) for p in chunk["chart_path"].tolist()]
            yield chunk, images

    with torch.inference_mode():
        for chunk, images in _iter_chunks():
            inputs = processor(images=images, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                feats = model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            feats_np = feats.detach().float().cpu().numpy()
            if embedding_dim is not None and embedding_dim > 0 and feats_np.shape[1] > embedding_dim:
                feats_np = feats_np[:, :embedding_dim]
            for row, emb in zip(chunk.itertuples(index=False), feats_np):
                out = {
                    "datetime": pd.Timestamp(row.datetime),
                    "instrument": str(row.instrument),
                    "horizon": int(row.horizon),
                    "chart_embedding_source": encoder_name,
                }
                for i, value in enumerate(emb):
                    out[f"chart_emb_{i:03d}"] = float(value)
                rows.append(out)
            total += len(chunk)
            log.info(
                "chart_encode clip_batch_done encoded=%s total=%s device=%s embedding_dim=%s source=%s",
                len(chunk),
                total,
                device,
                feats_np.shape[1],
                encoder_name,
            )
    return pd.DataFrame(rows)


def encode_chart_manifest(
    manifest: pd.DataFrame,
    *,
    encoder_name: str = "deterministic_pgm_encoder",
    embedding_dim: int = 32,
    batch_size: int = 64,
    device: str = "cpu",
    rendered_images: list[Image.Image] | None = None,
    rendered_batches: Iterable[tuple[pd.DataFrame, list[Image.Image]]] | None = None,
) -> pd.DataFrame:
    if encoder_name == "deterministic_pgm_encoder":
        return _encode_chart_manifest_deterministic(manifest, encoder_name=encoder_name, embedding_dim=embedding_dim)
    if encoder_name.startswith("openai/clip-") or encoder_name.startswith("laion/CLIP-") or "clip" in encoder_name.lower():
        return _encode_chart_manifest_clip(
            manifest,
            encoder_name=encoder_name,
            embedding_dim=embedding_dim,
            batch_size=batch_size,
            device=device,
            rendered_images=rendered_images,
            rendered_batches=rendered_batches,
        )
    raise ValueError(f"unsupported chart encoder: {encoder_name}")


def encode_chart_manifest_clip_pipeline(
    manifest: pd.DataFrame,
    price_panel: pd.DataFrame,
    cfg: ChartRenderConfig,
    *,
    encoder_name: str,
    embedding_dim: int,
    render_batch_size: int,
    encode_batch_size: int,
    device: str,
    queue_size: int = 4,
    render_workers: int = 1,
) -> pd.DataFrame:
    queue: Queue[tuple[pd.DataFrame, list[Image.Image]] | None] = Queue(maxsize=max(1, queue_size))

    def _producer() -> None:
        try:
            for batch in iter_rendered_image_batches(
                manifest,
                price_panel,
                cfg,
                batch_size=render_batch_size,
                num_workers=render_workers,
            ):
                queue.put(batch)
        finally:
            queue.put(None)

    def _consumer_iter():
        while True:
            item = queue.get()
            if item is None:
                break
            yield item

    producer = Thread(target=_producer, daemon=True)
    log.info(
        "chart_pipeline start manifest_rows=%s render_batch_size=%s encode_batch_size=%s queue_size=%s render_workers=%s device=%s encoder=%s",
        len(manifest),
        render_batch_size,
        encode_batch_size,
        queue_size,
        render_workers,
        device,
        encoder_name,
    )
    producer.start()
    out = encode_chart_manifest(
        manifest,
        encoder_name=encoder_name,
        embedding_dim=embedding_dim,
        batch_size=encode_batch_size,
        device=device,
        rendered_batches=_consumer_iter(),
    )
    producer.join()
    log.info("chart_pipeline finished rows=%s encoder=%s", len(out), encoder_name)
    return out


def merge_chart_embeddings(samples: pd.DataFrame, embeddings: pd.DataFrame, *, horizon: int, prefix: str = "") -> pd.DataFrame:
    out = samples.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce").dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    emb = embeddings[embeddings["horizon"].eq(int(horizon))].drop(columns=["horizon"]).copy()
    rename_map = {}
    if prefix:
        rename_map["chart_embedding_source"] = f"{prefix}chart_embedding_source"
        for col in emb.columns:
            if col.startswith("chart_emb_"):
                rename_map[col] = f"{prefix}{col}"
    if rename_map:
        emb = emb.rename(columns=rename_map)
    merged = out.merge(
        emb,
        on=["datetime", "instrument"],
        how="left",
        validate="one_to_one",
    )
    source_col = f"{prefix}chart_embedding_source" if prefix else "chart_embedding_source"
    merged[f"{prefix}chart_available" if prefix else "chart_available"] = merged[source_col].notna()
    return merged
