import io
import re
from datetime import datetime, timedelta
from difflib import SequenceMatcher

import easyocr
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================


DEFAULT_SHEET_URL = (
    "https://docs.google.com/spreadsheets/d/e/"
    "2PACX-1vSZtEqLrUQs6SGA_5yuUtU1xnF8QBcnoY1RZvMdcrpymOlwYtNeENu-YOj2lzaYITFw_0azUa89Gx4e/"
    "pub?output=csv"
)

AUTO_SCORE = 0.80      # skor >= ini DAN unggul jelas dari kandidat ke-2 -> otomatis diterima
AUTO_MARGIN = 0.10     # selisih minimal terhadap kandidat ke-2
MIN_CANDIDATE = 0.50   # di bawah ini dianggap tidak ada di database
RETRY_CONF = 0.70      # OCR dengan keyakinan < ini dibaca ulang (diperbesar)

DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

_CONFUSE = str.maketrans({"0": "o", "1": "l", "i": "l", "|": "l", "5": "s", "$": "s"})
_ALLIANCE = re.compile(r"^\s*[\[\(].*[\]\)]")
_BADGE_ONLY = re.compile(r"^\s*R\s?[0-9SsIl]\W*$")
_BADGE_PREFIX = re.compile(r"^\s*R\s?[0-9SsIl]\s*[\]\|\)]\s*")
_NUMERIC = re.compile(r"^[\d.,\s]+$")


# ==============================================================================
# CACHING RESOURCE (OCR ENGINE & DATABASE)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model OCR (hanya saat pertama kali dijalankan)...")
def load_ocr_reader():
    try:
        import torch
        use_gpu = torch.cuda.is_available()
    except Exception:
        use_gpu = False
    return easyocr.Reader(["en"], gpu=use_gpu, verbose=False)


def pick_name_column(df: pd.DataFrame):
    """Pilih kolom yang paling banyak berisi teks nama (bukan angka urut)."""
    best, best_score = None, -1
    for c in df.columns:
        s = df[c].dropna().astype(str).str.strip()
        s = s[(s != "") & (s.str.lower() != "nan")]
        if s.empty:
            continue
        non_numeric = s[~s.str.fullmatch(r"\d+([.,]\d+)?")]
        score = non_numeric.nunique()
        if score > best_score:
            best, best_score = c, score
    return best


@st.cache_data(ttl=300, show_spinner="Memuat database komandan dari Google Sheets...")
def load_commander_database(sheet_url: str, manual_col: str | None = None):
    raw = pd.read_csv(sheet_url)
    col = manual_col if (manual_col and manual_col in raw.columns) else pick_name_column(raw)
    if col is None or col not in raw.columns:
        raise ValueError("Tidak ada kolom nama yang valid di Google Sheet.")

    names = raw[col].dropna().astype(str).str.strip()
    names = names[(names != "") & (names.str.lower() != "nan")]
    names = names[~names.str.fullmatch(r"\d+([.,]\d+)?")]
    commander_list = names.drop_duplicates().tolist()
    return commander_list, col, raw.columns.tolist()


# ==============================================================================
# FUNGSI NORMALISASI, OCR & VERIFIKASI NAMA
# ==============================================================================
def norm(s: str) -> str:
    """Huruf kecil, buang spasi/tanda baca, samakan karakter mirip (0/o, 1/l/i, 5/s)."""
    s = re.sub(r"[^0-9a-z]", "", str(s).lower())
    return s.translate(_CONFUSE)


def key_name(name: str) -> str:
    """Normalisasi khusus pengecekan duplikasi jadwal."""
    return re.sub(r"[^0-9a-z]", "", str(name).casefold())


def natural_sort_key(filename: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", filename)]


def rank_candidates(name: str, db_list: list[str], n: int = 3):
    key = norm(name)
    scored = []
    for db in db_list:
        k = norm(db)
        if not key or not k:
            continue
        sc = 1.0 if key == k else SequenceMatcher(None, key, k).ratio()
        scored.append((sc, db))
    scored.sort(key=lambda x: -x[0])
    return scored[:n]


def verify_name(raw: str, db_list: list[str]):
    """Return (final_name, status, candidates). status: exact | auto | review | not_in_db | empty"""
    raw = str(raw).strip()
    if not raw:
        return None, "empty", []
    cands = rank_candidates(raw, db_list)
    if not cands:
        return raw, "not_in_db", []
    best_sc, best = cands[0]
    second = cands[1][0] if len(cands) > 1 else 0.0
    if best_sc == 1.0:
        return best, "exact", cands
    if best_sc >= AUTO_SCORE and (best_sc - second) >= AUTO_MARGIN:
        return best, "auto", cands
    if best_sc >= MIN_CANDIDATE:
        return best, "review", cands
    return raw, "not_in_db", cands


def is_badge(txt: str, width: float, img_width: int) -> bool:
    t = txt.strip()
    if _BADGE_ONLY.match(t):
        return True
    return width < 0.065 * img_width and t[:1] in ("R", "r") and len(t) <= 4


def _reread(reader, img: Image.Image, box, pad: int = 6):
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    x0, x1 = max(0, int(min(xs)) - pad), min(img.width, int(max(xs)) + pad)
    y0, y1 = max(0, int(min(ys)) - pad), min(img.height, int(max(ys)) + pad)
    crop = img.crop((x0, y0, x1, y1))
    crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
    crop = ImageEnhance.Contrast(ImageOps.autocontrast(crop.convert("L"))).enhance(1.6)
    res = reader.readtext(np.array(crop), detail=1, paragraph=False)
    if not res:
        return None, 0.0
    res.sort(key=lambda r: r[0][0][0])
    txt = " ".join(r[1] for r in res)
    conf = sum(r[2] for r in res) / len(res)
    return txt, conf


def read_screenshot(reader, uploaded_file):
    """Return (tipe, [nama_mentah,...]) tipe: 'duel' | 'donation'."""
    uploaded_file.seek(0)
    img = Image.open(uploaded_file).convert("RGB")
    w = img.width
    items = []
    for box, txt, conf in reader.readtext(np.array(img)):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append(
            dict(
                box=box,
                txt=txt.strip(),
                conf=conf,
                x0=min(xs),
                x1=max(xs),
                yc=(min(ys) + max(ys)) / 2,
                h=max(ys) - min(ys),
            )
        )

    n_alliance = sum(1 for it in items if _ALLIANCE.match(it["txt"]))
    kind = "duel" if n_alliance >= 1 else "donation"

    hdr = [it for it in items if it["txt"].lower().startswith("komandan")]
    top = (hdr[0]["yc"] + hdr[0]["h"]) if hdr else 0

    names = []
    for it in items:
        t = it["txt"]
        if it["yc"] <= top:
            continue
        if not (0.28 * w <= it["x0"] <= 0.72 * w):
            continue
        if _ALLIANCE.match(t) or _NUMERIC.match(t):
            continue
        if is_badge(t, it["x1"] - it["x0"], w):
            continue
        t = _BADGE_PREFIX.sub("", t).strip()
        if len(t) < 2:
            continue
        if it["conf"] < RETRY_CONF:
            t2, c2 = _reread(reader, img, it["box"])
            if t2 and c2 > it["conf"]:
                t2 = _BADGE_PREFIX.sub("", t2).strip()
                if len(t2) >= 2 and not is_badge(t2, it["x1"] - it["x0"], w):
                    t = t2
        names.append((it["yc"], t))

    names.sort(key=lambda x: x[0])
    return kind, [n for _, n in names]


def process_uploaded_category(reader, files, expected_kind: str, db_list: list[str], sort_by_name: bool):
    if sort_by_name:
        files = sorted(files, key=lambda f: natural_sort_key(f.name))

    combined_raw = []
    file_logs = []
    for f in files:
        detected_kind, names = read_screenshot(reader, f)
        if detected_kind != expected_kind:
            expected_label = "TECHNOLOGY DONATION" if expected_kind == "donation" else "ALLIANCE DUEL"
            raise ValueError(
                f"File '{f.name}' terdeteksi sebagai kategori berbeda ('{detected_kind.upper()}'). "
                f"Kelompok ini seharusnya {expected_label}."
            )
        file_logs.append(f"📄 `{f.name}`: **{len(names)}** nama terbaca")
        combined_raw.extend(names)

    if not combined_raw:
        raise ValueError("Tidak ada nama yang berhasil dibaca dari screenshot yang diunggah.")

    entries = []
    for i, raw in enumerate(combined_raw, 1):
        final, status, cands = verify_name(raw, db_list)
        if final is None:
            continue
        entries.append(
            {
                "rank": i,
                "ocr_name": raw,
                "final_name": final,
                "status": status,
                "candidates": cands,
            }
        )
    return entries, file_logs


def dedup_entries(entries: list[dict]) -> list[dict]:
    """Hapus nama ganda dalam satu kategori tanpa mengubah urutan ranking asli."""
    seen, out = set(), []
    for idx, e in enumerate(sorted(entries, key=lambda x: x["rank"]), 1):
        k = norm(e["final_name"])
        if k and k not in seen:
            item = dict(e)
            item["rank"] = len(out) + 1
            out.append(item)
            seen.add(k)
    return out


# ==============================================================================
# LOGIKA PENJADWALAN & GENERATOR OUTPUT (TEKS, EXCEL, GAMBAR PNG)
# ==============================================================================
def get_sunday_of_week(d):
    days_since_sunday = (d.weekday() + 1) % 7
    return d - timedelta(days=days_since_sunday)


def generate_schedule(donation: list[dict], duel: list[dict], sunday_names: list[str]):
    """Alokasi 6 slot Donation lalu 6 slot Duel; prioritas rank 1-6, fallback rank 7-14."""
    used = {key_name(n) for n in sunday_names}
    schedule = {
        "Sunday": (sunday_names[0], sunday_names[1]),
        "Monday": (None, None),
        "Tuesday": (None, None),
        "Wednesday": (None, None),
        "Thursday": (None, None),
        "Friday": (None, None),
        "Saturday": (None, None),
    }
    audit = []

    def pick_six(entries, category, target_days):
        selected = []
        ordered = sorted(entries, key=lambda e: e.get("rank", 999))
        primary = [e for e in ordered if e.get("rank", 999) <= 6]
        fallback = [e for e in ordered if 7 <= e.get("rank", 999) <= 14]
        for e in primary + fallback:
            if len(selected) == 6:
                break
            name = str(e.get("final_name", "")).strip()
            k = key_name(name)
            if not name or not k or k in used:
                audit.append(
                    {
                        "Kategori": category,
                        "Rank": e.get("rank"),
                        "Komandan": name,
                        "Status": "SKIP — duplikat/kosong",
                    }
                )
                continue
            selected.append(name)
            used.add(k)
            audit.append(
                {
                    "Kategori": category,
                    "Rank": e.get("rank"),
                    "Komandan": name,
                    "Status": "SELECTED",
                }
            )
        if len(selected) < 6:
            raise ValueError(
                f"{category}: hanya {len(selected)} dari 6 slot terisi. "
                "Tambahkan screenshot ranking hingga rank 14 dan pastikan tersedia cukup nama unik."
            )
        for i, day in enumerate(target_days):
            schedule[day] = (selected[i * 2], selected[i * 2 + 1])

    pick_six(donation, "TECHNOLOGY DONATION", ["Monday", "Tuesday", "Wednesday"])
    pick_six(duel, "ALLIANCE DUEL", ["Thursday", "Friday", "Saturday"])

    all_names = [n for pair in schedule.values() for n in pair]
    keys = [key_name(n) for n in all_names]
    if len(keys) != 14 or len(set(keys)) != 14:
        raise RuntimeError("Validasi akhir gagal: jadwal belum berisi 14 nama unik.")
    return schedule, audit


def build_whatsapp_text(schedule: dict, sunday_date) -> str:
    end_date = sunday_date + timedelta(days=6)
    lines = [
        "*CONDUCTOR SCHEDULE*",
        f"{sunday_date.strftime('%d/%m/%Y')} - {end_date.strftime('%d/%m/%Y')}",
        "",
    ]
    for i, day in enumerate(DAYS):
        dt_str = (sunday_date + timedelta(days=i)).strftime("%d/%m")
        d1, d2 = schedule[day]
        lines.extend(
            [
                f"*{day} ({dt_str})*",
                "🚨 *DEPARTURE 1 — 15.00–16.00 WIB*",
                f"👑 {d1}",
                "🚨 *DEPARTURE 2 — 19.00–20.00 WIB*",
                f"👑 {d2}",
            ]
        )
    lines.extend(
        [
            "",
            "*Rules*",
            "- Sunday: manual special assignments — Doom Elite Hunter & Farming King.",
            "- Monday–Wednesday: 6 conductors from Technology Donation ranking.",
            "- Thursday–Saturday: 6 conductors from Alliance Duel ranking.",
            "- Top 6 are priority; ranks 7–14 are replacements when duplicates occur.",
            "- Every conductor is assigned once only across all 14 weekly slots.",
            "",
            "Good luck and thank you for your participation!",
        ]
    )
    return "\n".join(lines)


def build_excel_bytes(schedule: dict, audit: list[dict], donation_data: list[dict], duel_data: list[dict], sunday_date) -> bytes:
    wb = openpyxl.Workbook()

    # Sheet 1: Jadwal Kondektur
    ws = wb.active
    ws.title = "Conductor Schedule"

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    title_font = Font(bold=True, size=14)

    end_date = sunday_date + timedelta(days=6)
    ws["A1"] = f"CONDUCTOR SCHEDULE ({sunday_date.strftime('%d/%m/%Y')} - {end_date.strftime('%d/%m/%Y')})"
    ws["A1"].font = title_font

    headers = ["Day", "Date", "Category Source", "Departure 1 (15.00–16.00 WIB)", "Departure 2 (19.00–20.00 WIB)"]
    ws.append([])
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=3, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    source_map = {
        "Sunday": "Special Assignment (Manual)",
        "Monday": "Technology Donation",
        "Tuesday": "Technology Donation",
        "Wednesday": "Technology Donation",
        "Thursday": "Alliance Duel",
        "Friday": "Alliance Duel",
        "Saturday": "Alliance Duel",
    }

    for i, day in enumerate(DAYS):
        dt_str = (sunday_date + timedelta(days=i)).strftime("%d/%m/%Y")
        d1, d2 = schedule[day]
        ws.append([day, dt_str, source_map[day], d1, d2])

    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = max_len + 5

    # Sheet 2: Audit & Ranking OCR
    ws_audit = wb.create_sheet(title="Selection Audit")
    audit_headers = ["Kategori", "Rank", "Komandan", "Status"]
    ws_audit.append(audit_headers)
    for col_idx in range(1, len(audit_headers) + 1):
        cell = ws_audit.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
    for row in audit:
        ws_audit.append([row["Kategori"], row["Rank"], row["Komandan"], row["Status"]])

    for col in ws_audit.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws_audit.column_dimensions[col[0].column_letter].width = max_len + 5

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _get_font(size: int, bold: bool = False):
    """Load a readable TrueType font, with a safe PIL fallback."""
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for font_path in candidates:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_wrapped_text(draw, text, xy, font, fill, max_width, line_gap=8, max_lines=2):
    """Draw text with wrapping and ellipsis so long commander names stay inside cards."""
    x, y = xy
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textbbox((0, 0), trial, font=font)[2] <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and draw.textbbox((0, 0), last + "…", font=font)[2] > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"

    line_height = draw.textbbox((0, 0), "Ag", font=font)[3] + line_gap
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height


def build_schedule_image(schedule: dict, sunday_date) -> bytes:
    """Create a premium 1600 x 2000 dark-themed weekly schedule poster."""
    scale = 2
    width, height = 1600, 2000
    img = Image.new("RGB", (width, height), (10, 18, 32))
    draw = ImageDraw.Draw(img)

    navy = (10, 18, 32)
    panel = (24, 38, 58)
    panel_alt = (29, 46, 68)
    muted = (164, 181, 202)
    white = (245, 248, 252)
    gold = (250, 198, 71)
    cyan = (56, 189, 248)
    green = (52, 211, 153)
    red = (248, 113, 113)
    line = (53, 72, 96)

    f_kicker = _get_font(24, True)
    f_title = _get_font(68, True)
    f_subtitle = _get_font(30)
    f_stat = _get_font(54, True)
    f_stat_label = _get_font(20, True)
    f_day = _get_font(30, True)
    f_badge = _get_font(17, True)
    f_time = _get_font(18, True)
    f_name = _get_font(27, True)
    f_footer = _get_font(19)

    end_date = sunday_date + timedelta(days=6)
    period = f"{sunday_date.strftime('%d %b %Y').upper()}  —  {end_date.strftime('%d %b %Y').upper()}"

    # Decorative header panel
    draw.rounded_rectangle((48, 42, width - 48, 292), radius=34, fill=(20, 42, 70), outline=(54, 87, 125), width=2)
    draw.text((92, 76), "🚂  ALLIANCE OPERATIONS", font=f_kicker, fill=gold)
    draw.text((92, 118), "CONDUCTOR", font=f_title, fill=white)
    draw.text((96, 202), "WEEKLY SCHEDULE", font=f_subtitle, fill=(205, 220, 239))
    draw.text((width - 590, 220), period, font=_get_font(23, True), fill=gold)

    # Summary metrics
    metric_y1, metric_y2 = 326, 472
    metric_gap = 20
    metric_w = (width - 96 - metric_gap * 2) // 3
    metrics = [("14", "UNIQUE CONDUCTORS"), ("07", "SCHEDULED DAYS"), ("02", "DAILY DEPARTURES")]
    for i, (value, label) in enumerate(metrics):
        x1 = 48 + i * (metric_w + metric_gap)
        x2 = x1 + metric_w
        draw.rounded_rectangle((x1, metric_y1, x2, metric_y2), radius=24, fill=panel, outline=line, width=2)
        vb = draw.textbbox((0, 0), value, font=f_stat)
        draw.text((x1 + (metric_w - (vb[2] - vb[0])) / 2, metric_y1 + 14), value, font=f_stat, fill=gold)
        lb = draw.textbbox((0, 0), label, font=f_stat_label)
        draw.text((x1 + (metric_w - (lb[2] - lb[0])) / 2, metric_y1 + 94), label, font=f_stat_label, fill=muted)

    # Sunday special assignment card
    sun_top, sun_bottom = 500, 746
    draw.rounded_rectangle((48, sun_top, width - 48, sun_bottom), radius=28, fill=(59, 44, 20), outline=(153, 112, 37), width=3)
    draw.text((84, sun_top + 24), f"★  SUNDAY  •  {(sunday_date).strftime('%d %B %Y').upper()}", font=f_day, fill=gold)
    draw.text((84, sun_top + 91), "15:00–16:00 WIB  |  DOOM ELITE HUNTER", font=f_time, fill=(255, 224, 153))
    _draw_wrapped_text(draw, schedule["Sunday"][0], (84, sun_top + 124), f_name, white, 650, max_lines=2)
    draw.line((810, sun_top + 88, 810, sun_bottom - 28), fill=(153, 112, 37), width=2)
    draw.text((858, sun_top + 91), "19:00–20:00 WIB  |  FARMING KING", font=f_time, fill=(255, 224, 153))
    _draw_wrapped_text(draw, schedule["Sunday"][1], (858, sun_top + 124), f_name, white, 650, max_lines=2)

    # Monday to Saturday: two departure columns per day
    start_y = 772
    card_h = 166
    card_gap = 14
    for i, day in enumerate(DAYS[1:]):
        y1 = start_y + i * (card_h + card_gap)
        y2 = y1 + card_h
        bg = panel if i % 2 == 0 else panel_alt
        draw.rounded_rectangle((48, y1, width - 48, y2), radius=22, fill=bg, outline=line, width=2)

        day_date = sunday_date + timedelta(days=i + 1)
        category = "TECHNOLOGY DONATION" if i < 3 else "ALLIANCE DUEL"
        category_color = green if i < 3 else red
        draw.text((82, y1 + 22), day.upper(), font=f_day, fill=white)
        date_text = day_date.strftime("%d %B %Y")
        draw.text((82, y1 + 66), date_text, font=f_footer, fill=muted)

        badge_bbox = draw.textbbox((0, 0), category, font=f_badge)
        badge_w = badge_bbox[2] - badge_bbox[0] + 34
        badge_x = width - 82 - badge_w
        draw.rounded_rectangle((badge_x, y1 + 22, badge_x + badge_w, y1 + 58), radius=16, fill=(31, 58, 61) if i < 3 else (67, 38, 45))
        draw.text((badge_x + 17, y1 + 29), category, font=f_badge, fill=category_color)

        draw.line((width // 2, y1 + 76, width // 2, y2 - 18), fill=line, width=2)
        left_x, right_x = 590, 1110
        draw.text((left_x, y1 + 25), "15:00–16:00 WIB  •  DEPARTURE 1", font=f_time, fill=gold)
        draw.text((right_x, y1 + 25), "19:00–20:00 WIB  •  DEPARTURE 2", font=f_time, fill=cyan)
        _draw_wrapped_text(draw, schedule[day][0], (left_x, y1 + 70), f_name, white, 450, max_lines=2)
        _draw_wrapped_text(draw, schedule[day][1], (right_x, y1 + 70), f_name, white, 420, max_lines=2)

    # Footer and rules
    footer_y = 1868
    draw.rounded_rectangle((48, footer_y, width - 48, 1952), radius=20, fill=(20, 42, 70), outline=line, width=2)
    footer_title = "ALLIANCE CONDUCTOR RULES"
    tb = draw.textbbox((0, 0), footer_title, font=f_badge)
    draw.text(((width - (tb[2] - tb[0])) / 2, footer_y + 12), footer_title, font=f_badge, fill=gold)
    footer_text = "Mon–Wed: Technology Donation   •   Thu–Sat: Alliance Duel   •   14 unique assignments"
    fb = draw.textbbox((0, 0), footer_text, font=f_footer)
    draw.text(((width - (fb[2] - fb[0])) / 2, footer_y + 45), footer_text, font=f_footer, fill=muted)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    buf.seek(0)
    return buf.getvalue()

# ==============================================================================
# ANTARMUKA PENGGUNA STREAMLIT — DARK COMMAND CENTER
# ==============================================================================
st.set_page_config(
    page_title="Conductor Auto-Scheduler",
    page_icon="🚂",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root { --navy:#0b1424; --panel:#142238; --gold:#f5c451; --cyan:#38bdf8; }
    .stApp { background: linear-gradient(145deg, #0b1424 0%, #101d31 55%, #0b1424 100%); }
    [data-testid="stSidebar"] { background: #101b2d; border-right: 1px solid #263a55; }
    [data-testid="stHeader"] { background: rgba(11,20,36,.82); }
    h1, h2, h3 { letter-spacing: .2px; }
    .hero {
        padding: 28px 32px; border-radius: 22px; margin-bottom: 18px;
        background: linear-gradient(115deg, #183454 0%, #14243a 58%, #26354a 100%);
        border: 1px solid #385474;
    }
    .hero-kicker { color:#f5c451; font-size:12px; font-weight:800; letter-spacing:2px; }
    .hero-title { color:#f8fafc; font-size:34px; font-weight:900; margin:4px 0 0 0; }
    .hero-sub { color:#c3d2e4; font-size:14px; margin-top:4px; }
    .section-kicker { color:#f5c451; font-size:11px; font-weight:800; letter-spacing:1.5px; }
    .upload-card {
        background:#142238; border:1px solid #2b405d; border-radius:18px;
        padding:18px 20px 12px 20px; min-height:116px;
    }
    .upload-card.donation { border-top:4px solid #34d399; }
    .upload-card.duel { border-top:4px solid #fb7185; }
    .small-muted { color:#9fb1c8; font-size:12px; }
    div.stButton > button[kind="primary"] {
        background:linear-gradient(90deg,#c99b35,#f5c451); color:#111827;
        border:0; font-weight:800; min-height:46px;
    }
    div.stButton > button[kind="primary"]:hover { border:0; color:#111827; filter:brightness(1.06); }
    div[data-testid="stMetric"] {
        background:#142238; border:1px solid #2b405d; padding:14px 16px;
        border-radius:16px;
    }
    div[data-testid="stMetricLabel"] { color:#aebed2; }
    div[data-testid="stMetricValue"] { color:#f5c451; }
    div[data-testid="stTabs"] button { font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- SIDEBAR: DATABASE ----------------
with st.sidebar:
    st.markdown("## ⚙️ DATABASE CONTROL")
    st.caption("Commander master data source")
    sheet_url = st.text_input("Google Sheet CSV URL", value=DEFAULT_SHEET_URL)
    manual_col = st.text_input(
        "Manual Name Column (optional)",
        value="",
        placeholder="Auto-detect, e.g. Name",
    )
    reload_db = st.button("🔄 Reload Commander Database", use_container_width=True)

    if reload_db:
        load_commander_database.clear()

    try:
        commander_db, detected_col, all_cols = load_commander_database(
            sheet_url, manual_col.strip() or None
        )
        st.success("DATABASE CONNECTED")
        st.metric("Registered Commanders", len(commander_db))
        st.caption(f"Detected column: **{detected_col}**")
        with st.expander("View commander database"):
            st.write(commander_db)
    except Exception as exc:
        st.error(f"Database connection failed: {exc}")
        commander_db = []

    st.divider()
    st.caption("CONDUCTOR AUTO-SCHEDULER")
    st.caption("OCR • Verification • Weekly Allocation")

# ---------------- HERO ----------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">🚂 ALLIANCE OPERATIONS CENTER</div>
      <div class="hero-title">CONDUCTOR AUTO-SCHEDULER</div>
      <div class="hero-sub">Weekly commander management, ranking verification and departure scheduling.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
m1, m2, m3 = st.columns(3)
m1.metric("WEEKLY SLOTS", "14", "Unique conductors")
m2.metric("SCHEDULED DAYS", "7", "Sunday – Saturday")
m3.metric("DAILY DEPARTURES", "2", "15:00 & 19:00 WIB")

# ---------------- STEP 1: UPLOAD ----------------
st.divider()
st.markdown("### 1. Ranking Screenshot Upload")
st.caption("Upload ranking screenshots in highest-to-lowest order. File sorting can be enabled for Part 1, Part 2, etc.")
sort_files_by_name = st.checkbox(
    "Automatically sort files by filename (Part 1, Part 2, Part 3)",
    value=True,
)

col_up1, col_up2 = st.columns(2, gap="large")
with col_up1:
    st.markdown(
        '<div class="upload-card donation"><div class="section-kicker">🏆 TECHNOLOGY DONATION</div>'
        '<h3 style="margin:4px 0;color:#f8fafc;">Donation Ranking</h3>'
        '<div class="small-muted">Commander ranking screenshots • PNG / JPG / WEBP</div></div>',
        unsafe_allow_html=True,
    )
    donation_files = st.file_uploader(
        "Select Donation screenshots",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="donation_uploader",
    )
    if donation_files:
        st.caption(f"✓ {len(donation_files)} file(s) selected")
        with st.expander("View uploaded Donation files"):
            for f in donation_files:
                st.write(f"📄 {f.name}")
with col_up2:
    st.markdown(
        '<div class="upload-card duel"><div class="section-kicker">⚔️ ALLIANCE DUEL</div>'
        '<h3 style="margin:4px 0;color:#f8fafc;">Alliance Duel Ranking</h3>'
        '<div class="small-muted">Commander ranking screenshots • PNG / JPG / WEBP</div></div>',
        unsafe_allow_html=True,
    )
    duel_files = st.file_uploader(
        "Select Alliance Duel screenshots",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="duel_uploader",
    )
    if duel_files:
        st.caption(f"✓ {len(duel_files)} file(s) selected")
        with st.expander("View uploaded Alliance Duel files"):
            for f in duel_files:
                st.write(f"📄 {f.name}")

if st.button("🔍 RUN OCR & NAME VERIFICATION", type="primary", use_container_width=True):
    if not commander_db:
        st.error("Commander database is not available. Check the sidebar settings.")
    elif not donation_files or not duel_files:
        st.warning("Upload at least one screenshot for both Technology Donation and Alliance Duel.")
    else:
        try:
            ocr_reader = load_ocr_reader()
            with st.spinner("Reading Technology Donation screenshots..."):
                don_entries, don_logs = process_uploaded_category(
                    ocr_reader, donation_files, "donation", commander_db, sort_files_by_name
                )
            with st.spinner("Reading Alliance Duel screenshots..."):
                duel_entries, duel_logs = process_uploaded_category(
                    ocr_reader, duel_files, "duel", commander_db, sort_files_by_name
                )

            st.session_state["donation_raw_entries"] = don_entries
            st.session_state["duel_raw_entries"] = duel_entries
            st.session_state["ocr_logs"] = (don_logs, duel_logs)
            st.success("OCR completed. Review and confirm the detected commander names below.")
        except Exception as exc:
            st.error(f"OCR processing failed: {exc}")

# ---------------- STEP 2: OCR VERIFICATION ----------------
if "donation_raw_entries" in st.session_state and "duel_raw_entries" in st.session_state:
    st.divider()
    st.markdown("### 2. OCR Verification & Name Correction")
    st.caption(
        "✅ EXACT: 100% match  •  🔄 AUTO: corrected automatically  •  "
        "❓ REVIEW: confirmation required  •  ⚠️ NOT IN DB: no database match"
    )

    def render_verification_panel(entries: list[dict], prefix: str, title: str):
        st.markdown(f"#### {title}")
        verified_list = []
        icon_map = {"exact": "✅", "auto": "🔄", "review": "❓", "not_in_db": "⚠️"}
        for idx, item in enumerate(entries):
            status = item["status"]
            raw = item["ocr_name"]
            default_final = item["final_name"]
            icon = icon_map.get(status, "•")

            with st.container():
                c1, c2, c3 = st.columns([1.0, 1.5, 2.5])
                with c1:
                    st.markdown(f"**#{item['rank']}** {icon}")
                    st.caption(status.replace("_", " ").upper())
                with c2:
                    st.caption("OCR DETECTED")
                    st.text(raw)
                with c3:
                    cand_names = [nm for _, nm in item.get("candidates", [])]
                    options = list(dict.fromkeys([default_final] + cand_names + commander_db + ["[Enter Manually...]"]))
                    selected_opt = st.selectbox(
                        f"Final commander — Rank {item['rank']}",
                        options=options,
                        index=0,
                        key=f"{prefix}_sel_{idx}",
                    )
                    if selected_opt == "[Enter Manually...]":
                        final_val = st.text_input(
                            f"Manual name — Rank {item['rank']}",
                            value=raw,
                            key=f"{prefix}_man_{idx}",
                        ).strip()
                    else:
                        final_val = selected_opt
                verified_list.append(
                    {
                        "rank": item["rank"],
                        "ocr_name": raw,
                        "final_name": final_val,
                        "status": status,
                    }
                )
            st.divider()
        return dedup_entries(verified_list)

    col_v1, col_v2 = st.columns(2, gap="large")
    with col_v1:
        with st.container(border=True):
            donation_final_data = render_verification_panel(
                st.session_state["donation_raw_entries"], "don", "🏆 Technology Donation Candidates"
            )
            st.metric("Unique Donation Candidates", len(donation_final_data))
    with col_v2:
        with st.container(border=True):
            duel_final_data = render_verification_panel(
                st.session_state["duel_raw_entries"], "duel", "⚔️ Alliance Duel Candidates"
            )
            st.metric("Unique Duel Candidates", len(duel_final_data))

    # ---------------- STEP 3: DATE & SUNDAY ASSIGNMENTS ----------------
    st.divider()
    st.markdown("### 3. Weekly Period & Sunday Special Assignments")
    col_s1, col_s2, col_s3 = st.columns([1.1, 1, 1], gap="large")
    with col_s1:
        picked_date = st.date_input("Select a date within the target week", value=datetime.now().date())
        sunday_date = get_sunday_of_week(picked_date)
        saturday_date = sunday_date + timedelta(days=6)
        st.info(
            f"**Schedule period**\n\n{sunday_date.strftime('%d %B %Y')} – "
            f"{saturday_date.strftime('%d %B %Y')}"
        )

    db_options_sunday = [""] + commander_db + ["[Enter Manually...]"]
    with col_s2:
        st.markdown("**👑 DEPARTURE 1**")
        st.caption("Doom Elite Hunter • 15:00–16:00 WIB")
        doom_choice = st.selectbox("Doom Elite Hunter commander", options=db_options_sunday, key="doom_select")
        if doom_choice == "[Enter Manually...]":
            sunday_doom = st.text_input("Manual Doom Elite Hunter name").strip()
        else:
            sunday_doom = doom_choice.strip()
    with col_s3:
        st.markdown("**👑 DEPARTURE 2**")
        st.caption("Farming King • 19:00–20:00 WIB")
        farm_choice = st.selectbox("Farming King commander", options=db_options_sunday, key="farm_select")
        if farm_choice == "[Enter Manually...]":
            sunday_farming = st.text_input("Manual Farming King name").strip()
        else:
            sunday_farming = farm_choice.strip()

    if st.button("🚂 GENERATE WEEKLY CONDUCTOR SCHEDULE", type="primary", use_container_width=True):
        if not sunday_doom or not sunday_farming:
            st.error("Both Sunday special-assignment commanders are required.")
        elif sunday_doom.casefold() == sunday_farming.casefold():
            st.error("Sunday Departure 1 and Departure 2 commanders must be different.")
        else:
            try:
                schedule, selection_audit = generate_schedule(
                    donation_final_data, duel_final_data, [sunday_doom, sunday_farming]
                )
                wa_text = build_whatsapp_text(schedule, sunday_date)
                excel_bytes = build_excel_bytes(
                    schedule, selection_audit, donation_final_data, duel_final_data, sunday_date
                )
                img_bytes = build_schedule_image(schedule, sunday_date)

                st.session_state["generated_result"] = {
                    "schedule": schedule,
                    "audit": selection_audit,
                    "wa_text": wa_text,
                    "excel_bytes": excel_bytes,
                    "img_bytes": img_bytes,
                    "sunday_str": sunday_date.strftime("%Y-%m-%d"),
                }
                st.success("Weekly schedule generated successfully.")
            except Exception as exc:
                st.error(f"Schedule generation failed: {exc}")

# ---------------- STEP 4: FINAL OUTPUTS ----------------
if "generated_result" in st.session_state:
    res = st.session_state["generated_result"]
    st.divider()
    st.markdown("### 4. Final Conductor Schedule")
    st.caption("14 unique conductor assignments • 7 days • 2 departures per day")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📋 WhatsApp Message", "🖼️ PNG Poster", "📊 Excel Schedule", "🔎 Selection Audit"]
    )
    with tab1:
        st.caption("Copy the formatted message and share it with your alliance.")
        st.code(res["wa_text"], language=None)
    with tab2:
        st.image(res["img_bytes"], caption="Conductor Weekly Schedule — 1600 × 2000 PNG", use_container_width=True)
        st.download_button(
            label="⬇️ DOWNLOAD PNG POSTER",
            data=res["img_bytes"],
            file_name=f"Conductor_Schedule_{res['sunday_str']}.png",
            mime="image/png",
            use_container_width=True,
        )
    with tab3:
        sched_rows = []
        s_date = datetime.strptime(res["sunday_str"], "%Y-%m-%d").date()
        for i, day in enumerate(DAYS):
            d1, d2 = res["schedule"][day]
            sched_rows.append(
                {
                    "Day": day,
                    "Date": (s_date + timedelta(days=i)).strftime("%d/%m/%Y"),
                    "Departure 1 (15:00–16:00 WIB)": d1,
                    "Departure 2 (19:00–20:00 WIB)": d2,
                }
            )
        st.dataframe(pd.DataFrame(sched_rows), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ DOWNLOAD EXCEL WORKBOOK",
            data=res["excel_bytes"],
            file_name=f"Conductor_Schedule_{res['sunday_str']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with tab4:
        st.dataframe(pd.DataFrame(res["audit"]), use_container_width=True, hide_index=True)
