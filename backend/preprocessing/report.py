"""Görsel değerlendirme raporu: bir klasördeki fotoğraf ve videoları analiz eder, HTML rapor yazar.

    cd backend
    .venv/Scripts/python -m preprocessing.report ../data          # -> ../outputs/rapor/index.html

Rapor tek dosyadır (görseller içine gömülü), ekip içinde gönderilebilir.
Yüz fotoğrafları içerir: outputs/ git'e girmez; ekip dışına, GitHub'a veya internete koymayın.
"""
from __future__ import annotations

import base64
import html
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import preprocessing as P

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VID_EXT = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}
KEY = {1: "burun ucu", 33: "göz", 263: "göz", 61: "ağız", 291: "ağız", 234: "yanak", 454: "yanak", 168: "burun kökü"}
NOSE = [1, 2, 4, 5, 6, 19, 94, 97, 98, 168, 195, 197, 326, 327, 48, 278, 64, 294, 129, 358, 115, 344, 220, 440]


def _overlay(v, scale_to: int = 520) -> np.ndarray:
    im = cv2.cvtColor(v.image, cv2.COLOR_RGB2BGR).copy()
    L = v.landmarks
    r = max(2, im.shape[1] // 400)
    for p in L:
        cv2.circle(im, (int(p[0]), int(p[1])), r, (200, 200, 200), -1)
    for i in NOSE:
        cv2.circle(im, (int(L[i, 0]), int(L[i, 1])), r + 1, (255, 160, 0), -1)
    for i in KEY:
        cv2.circle(im, (int(L[i, 0]), int(L[i, 1])), r * 3, (0, 220, 0) if i == 1 else (0, 0, 255), -1)
    s = scale_to / im.shape[1]
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def _embed(img: np.ndarray, quality: int = 82) -> str:
    """Görseli HTML'ye gömülü data URI olarak döndürür: rapor tek dosya, her yerde açılır."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _metrics(v) -> dict:
    crop = P._face_crop(v.image, v.landmarks)
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    L = v.landmarks
    face_w = float(np.ptp(L[:, 0]))
    return {
        "sharp": P._sharpness(crop),
        "light": float(g.mean()),
        "face_pct": 100.0 * face_w / v.image.shape[1],
        "res": f"{v.image.shape[1]}×{v.image.shape[0]}",
    }


def _badge(ok: bool, text: str) -> str:
    return f'<span class="b {"ok" if ok else "bad"}">{html.escape(text)}</span>'


def build(folder: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in folder.iterdir() if p.is_file())
    imgs = [(p.name, p.read_bytes()) for p in files if p.suffix.lower() in IMG_EXT]
    vids = [p for p in files if p.suffix.lower() in VID_EXT]

    P.warmup()
    t = time.perf_counter()
    pre = P.analyze(imgs, (vids[0].name, vids[0].read_bytes()) if vids else None)
    elapsed = time.perf_counter() - t

    photos = [v for v in pre.views if not v.from_video]
    frames = sorted((v for v in pre.views if v.from_video), key=lambda v: v.yaw)

    cards = []
    for k, v in enumerate(photos):
        m = _metrics(v)
        cards.append(f"""<figure><img src="{_embed(_overlay(v), 85)}" alt="">
<figcaption><b>{html.escape(v.pose or 'poz yok')}</b> · {html.escape(v.name)}<br>
yaw {v.yaw:+.1f}° · pitch {v.pitch:+.1f}° · {m['res']}<br>
{_badge(m['sharp'] >= P.BLUR_THRESHOLD, f"netlik {m['sharp']:.0f} (eşik {P.BLUR_THRESHOLD:.0f})")}
{_badge(m['light'] >= P.LOW_LIGHT_THRESHOLD, f"ışık {m['light']:.0f} (eşik {P.LOW_LIGHT_THRESHOLD:.0f})")}
{_badge(m['face_pct'] >= 35, f"yüz genişliği %{m['face_pct']:.0f}")}</figcaption></figure>""")

    vid_html = "<p>Video yok.</p>"
    if frames:
        thumbs = []
        for k, v in enumerate(frames):
            m = _metrics(v)
            thumbs.append(f'<figure class="s"><img src="{_embed(_overlay(v, 260), 80)}" alt=""><figcaption>{html.escape(v.name)}<br>'
                          f'yaw {v.yaw:+.1f}° · netlik {m["sharp"]:.0f}</figcaption></figure>')
        yaws = [v.yaw for v in frames]
        W, H = 600, 60
        dots = "".join(f'<circle cx="{(y + 90) / 180 * W:.1f}" cy="30" r="6" fill="#4d8bff"/>' for y in yaws)
        ticks = "".join(f'<line x1="{(a + 90) / 180 * W}" y1="18" x2="{(a + 90) / 180 * W}" y2="42" stroke="#888"/>'
                        f'<text x="{(a + 90) / 180 * W}" y="56" font-size="11" text-anchor="middle" fill="#888">{a:+d}°</text>'
                        for a in (-90, -45, 0, 45, 90))
        vid_html = (f"<p>{html.escape(vids[0].name)}: {len(frames)} kare seçildi, yaw aralığı "
                    f"{min(yaws):+.0f}° … {max(yaws):+.0f}°.</p>"
                    f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px">'
                    f'<line x1="0" y1="30" x2="{W}" y2="30" stroke="#555"/>{ticks}{dots}</svg>'
                    f'<div class="grid s">{"".join(thumbs)}</div>')

    warns = "".join(f"<li><code>{html.escape(w.code)}</code> {html.escape(w.file or '')}: {html.escape(w.message)}</li>"
                    for w in pre.warnings) or "<li>Uyarı yok</li>"
    poses = {v.pose for v in photos}
    need = [p for p in ("front", "right45", "left45") if p not in poses]

    page = f"""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>K2 değerlendirme raporu</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:0;padding:20px 4vw;background:#111;color:#eee}}
h1{{font-size:26px;margin:0 0 6px}}h2{{font-size:19px;margin:28px 0 8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}}.grid.s{{grid-template-columns:repeat(auto-fill,minmax(150px,1fr))}}
figure{{margin:0;background:#1b1f24;border-radius:8px;overflow:hidden}}img{{width:100%;display:block}}
figcaption{{padding:8px 10px;font-size:13px}}.b{{display:inline-block;padding:1px 7px;border-radius:9px;margin:3px 3px 0 0;font-size:12px}}
.ok{{background:#14532d}}.bad{{background:#7f1d1d}}code{{color:#fbbf24}}.note{{color:#aaa;font-size:13px}}</style>
<h1>K2 değerlendirme raporu</h1>
<p class="note">{html.escape(str(folder))} · {time.strftime('%d.%m.%Y %H:%M')} · analiz {elapsed:.2f} sn · Kişisel veri: yalnız ekip içinde paylaşın.</p>
<p>Zorunlu pozlar: {"tamam ✓" if not need else "EKSİK: " + ", ".join(need)}</p>
<h2>Fotoğraflar</h2><p class="note">Kırmızı: göz/ağız/yanak · yeşil: burun ucu · turuncu: burun bölgesi · gri: 478 nokta.</p>
<div class="grid">{''.join(cards)}</div>
<h2>Video</h2>{vid_html}
<h2>Uyarılar</h2><ul>{warns}</ul>
</html>"""
    for old in out.glob("*.jpg"):  # eski sürümün ayrı görsel dosyaları
        old.unlink()
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "../data").resolve()
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "outputs" / "rapor")
    print(build(src, dst))
