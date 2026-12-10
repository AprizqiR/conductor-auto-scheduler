import html
import inspect
import io
import re
from functools import lru_cache
from pathlib import Path
from string import Template
from datetime import datetime, timedelta
from difflib import SequenceMatcher

import easyocr
import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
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

# Jam keberangkatan: satu sumber untuk UI, WhatsApp, Excel, dan PNG.
DEPARTURES = {1: ("15:00", "16:00"), 2: ("19:00", "20:00")}


def dep_time(n: int, sep: str = "-") -> str:
    start, end = DEPARTURES[n]
    return f"{start}{sep}{end}"


# Palet tunggal: dipakai CSS Streamlit, poster PNG, dan Excel agar tampilan harmonis.
THEME = {
    "bg": "#0B1424",
    "header": "#16304F",
    "panel": "#142238",
    "panel_alt": "#1A2B45",
    "border": "#2B405D",
    "border_hi": "#3C5A80",
    "text": "#F8FAFC",       # teks utama        (kontras >= 15:1)
    "soft": "#CBD5E1",       # teks sekunder     (kontras >= 9:1)
    "muted": "#A9B8CC",      # teks tersier      (kontras >= 7:1)
    "gold": "#F5C451",
    "gold_deep": "#C99B35",
    "gold_bg": "#3A2E14",
    "gold_pill": "#5A4518",
    "cyan": "#38BDF8",
    "green": "#34D399",
    "green_bg": "#0F2F2A",
    "red": "#FDA4AF",
    "red_bg": "#3B1C28",
}

# Aturan di pesan WhatsApp (teks saja). Edit di sini bila kebijakan aliansi berubah.
WA_RULES = [
    "Sunday: special assignment (D1 Doom Elite Hunter, D2 Farming King).",
    "Mon-Wed: from the Technology Donation ranking.",
    "Thu-Sat: from the Alliance Duel ranking.",
    "One slot per conductor. No repeats this week.",
    "Top 6 ranks have priority; ranks 7-14 only replace duplicates.",
    "Cannot attend? Tell leadership early so a replacement can be arranged.",
]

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
                f"File '{f.name}' was detected as a different category ('{detected_kind.upper()}'). "
                f"This group should be {expected_label}."
            )
        file_logs.append(f"`{f.name}`: **{len(names)}** names read")
        combined_raw.extend(names)

    if not combined_raw:
        raise ValueError("No names could be read from the uploaded screenshots.")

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
    for e in sorted(entries, key=lambda x: x["rank"]):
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
                        "Category": category,
                        "Rank": e.get("rank"),
                        "Commander": name,
                        "Status": "SKIPPED - duplicate or empty",
                    }
                )
                continue
            selected.append(name)
            used.add(k)
            audit.append(
                {
                    "Category": category,
                    "Rank": e.get("rank"),
                    "Commander": name,
                    "Status": "SELECTED",
                }
            )
        if len(selected) < 6:
            raise ValueError(
                f"{category}: only {len(selected)} of 6 slots filled. "
                "Upload ranking screenshots up to rank 14 and make sure enough unique names are available."
            )
        for i, day in enumerate(target_days):
            schedule[day] = (selected[i * 2], selected[i * 2 + 1])

    pick_six(donation, "TECHNOLOGY DONATION", ["Monday", "Tuesday", "Wednesday"])
    pick_six(duel, "ALLIANCE DUEL", ["Thursday", "Friday", "Saturday"])

    all_names = [n for pair in schedule.values() for n in pair]
    keys = [key_name(n) for n in all_names]
    if len(keys) != 14 or len(set(keys)) != 14:
        raise RuntimeError("Final validation failed: the schedule does not contain 14 unique names.")
    return schedule, audit



def _rgb(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------------------------
# PESAN WHATSAPP (TEKS SAJA, TANPA EMOJI)
# ------------------------------------------------------------------------------
def build_whatsapp_text(schedule: dict, sunday_date) -> str:
    """Pesan WhatsApp teks saja. Satu-satunya markup yang dipakai: *tebal*.

    Aturan format:
    - Judul dan nama hari ditebalkan, nama komandan polos agar mudah disalin.
    - Satu hari = satu blok 3 baris, dipisah satu baris kosong.
    - Semua jam dalam WIB, ditulis sekali di header, bukan di tiap baris.
    - Tanpa emoji, tanpa tabel, tanpa spasi untuk perataan (WhatsApp memakai font proporsional).
    """
    end_date = sunday_date + timedelta(days=6)
    fmt = "%d %b %Y"
    lines = [
        "*CONDUCTOR SCHEDULE*",
        f"{sunday_date.strftime(fmt)} - {end_date.strftime(fmt)}",
        "All times are WIB (UTC+7).",
        "",
    ]
    for i, day in enumerate(DAYS):
        d1, d2 = schedule[day]
        day_date = sunday_date + timedelta(days=i)
        lines.extend(
            [
                f"*{day.upper()}, {day_date.strftime('%d %b')}*",
                f"D1 ({dep_time(1, '-')}): {d1}",
                f"D2 ({dep_time(2, '-')}): {d2}",
                "",
            ]
        )
    lines.append("*RULES*")
    lines.extend(f"{n}. {rule}" for n, rule in enumerate(WA_RULES, 1))
    lines.extend(["", "Thank you for your participation."])
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# EXCEL
# ------------------------------------------------------------------------------
def build_excel_bytes(schedule: dict, audit: list[dict], donation_data: list[dict], duel_data: list[dict], sunday_date) -> bytes:
    wb = openpyxl.Workbook()
    navy = THEME["header"].lstrip("#")
    thin = Side(style="thin", color="D0D7E2")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill(start_color=navy, end_color=navy, fill_type="solid")
    zebra_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    header_font = Font(name="Calibri", color="FFFFFF", bold=True, size=11)
    body_font = Font(name="Calibri", color="0F172A", size=11)
    title_font = Font(name="Calibri", color=navy, bold=True, size=14)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    left = Alignment(horizontal="left", vertical="center", wrap_text=True)

    def autofit(sheet, first_data_row: int, min_w: int = 14, max_w: int = 42):
        for idx, col in enumerate(sheet.columns, 1):
            longest = max((len(str(c.value or "")) for c in col if c.row >= first_data_row), default=0)
            sheet.column_dimensions[get_column_letter(idx)].width = min(max(longest + 4, min_w), max_w)

    # Sheet 1: jadwal
    ws = wb.active
    ws.title = "Conductor Schedule"
    end_date = sunday_date + timedelta(days=6)
    headers = [
        "Day",
        "Date",
        "Category Source",
        f"Departure 1 ({dep_time(1)} WIB)",
        f"Departure 2 ({dep_time(2)} WIB)",
    ]
    ws["A1"] = f"CONDUCTOR SCHEDULE  |  {sunday_date.strftime('%d/%m/%Y')} - {end_date.strftime('%d/%m/%Y')}"
    ws["A1"].font = title_font
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center")
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    ws.row_dimensions[1].height = 28
    ws.append([])
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=3, column=col_idx)
        cell.fill, cell.font, cell.alignment, cell.border = header_fill, header_font, center, border
    ws.row_dimensions[3].height = 24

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
        r = ws.max_row
        ws.row_dimensions[r].height = 22
        for col_idx in range(1, 6):
            cell = ws.cell(row=r, column=col_idx)
            cell.font, cell.border = body_font, border
            cell.alignment = left if col_idx >= 4 else center
            if i % 2 == 1:
                cell.fill = zebra_fill
    autofit(ws, first_data_row=3)
    ws.freeze_panes = "A4"

    # Sheet 2: audit
    ws_audit = wb.create_sheet(title="Selection Audit")
    audit_headers = ["Category", "Rank", "Commander", "Status"]
    ws_audit.append(audit_headers)
    for col_idx in range(1, len(audit_headers) + 1):
        cell = ws_audit.cell(row=1, column=col_idx)
        cell.fill, cell.font, cell.alignment, cell.border = header_fill, header_font, center, border
    ws_audit.row_dimensions[1].height = 24
    selected_fill = PatternFill(start_color="E7F6EF", end_color="E7F6EF", fill_type="solid")
    skipped_fill = PatternFill(start_color="FDECEC", end_color="FDECEC", fill_type="solid")
    for row in audit:
        ws_audit.append([row["Category"], row["Rank"], row["Commander"], row["Status"]])
        r = ws_audit.max_row
        fill = selected_fill if row["Status"] == "SELECTED" else skipped_fill
        for col_idx in range(1, 5):
            cell = ws_audit.cell(row=r, column=col_idx)
            cell.font, cell.border, cell.fill = body_font, border, fill
            cell.alignment = center if col_idx in (1, 2, 4) else left
    autofit(ws_audit, first_data_row=1)
    ws_audit.freeze_panes = "A2"

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


# ------------------------------------------------------------------------------
# POSTER PNG
# ------------------------------------------------------------------------------
# Urutan pencarian font. Letakkan Inter-Regular.ttf / Inter-Bold.ttf di folder "fonts/"
# di samping script ini agar poster identik dengan UI di semua perangkat.
_FONT_DIR = Path(__file__).resolve().parent / "fonts"
_FONT_FILES = {
    False: [
        _FONT_DIR / "Inter-Regular.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    True: [
        _FONT_DIR / "Inter-Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
}


@lru_cache(maxsize=None)
def _get_font(size: int, bold: bool = False):
    """Muat font TrueType yang terbaca; fallback aman ke font bawaan PIL."""
    for font_path in _FONT_FILES[bold]:
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class _Poster:
    """Kanvas supersampled (SS x): tepi kartu dan teks halus. Semua koordinat dalam piksel logis."""

    SS = 2

    def __init__(self, width: int, height: int, bg: tuple):
        self.w, self.h = width, height
        self.img = Image.new("RGB", (width * self.SS, height * self.SS), bg)
        self.d = ImageDraw.Draw(self.img)

    # --- primitif
    def font(self, size: float, bold: bool = False):
        return _get_font(int(round(size * self.SS)), bold)

    def width(self, s: str, f) -> float:
        return self.d.textlength(s, font=f) / self.SS

    def box(self, xy, radius, fill, outline=None, line=0):
        x1, y1, x2, y2 = (v * self.SS for v in xy)
        self.d.rounded_rectangle(
            (x1, y1, x2, y2), radius=radius * self.SS, fill=fill, outline=outline, width=int(line * self.SS)
        )

    def vline(self, x, y1, y2, color, width=2):
        self.d.line((x * self.SS, y1 * self.SS, x * self.SS, y2 * self.SS), fill=color, width=int(width * self.SS))

    def text(self, x, y, s, f, fill, align="l"):
        """Teks dengan titik acuan di tengah vertikal (y) dan kiri/tengah/kanan (x)."""
        anchor = {"l": "lm", "c": "mm", "r": "rm"}[align]
        try:
            self.d.text((x * self.SS, y * self.SS), s, font=f, fill=fill, anchor=anchor)
        except ValueError:  # font bitmap lama tidak mendukung anchor
            self.d.text((x * self.SS, y * self.SS), s, font=f, fill=fill)

    # --- komponen
    def pill(self, x, cy, s, fg, bg, size=20, h=40, pad=18, align="l") -> float:
        f = self.font(size, True)
        w = self.width(s, f) + 2 * pad
        x1 = x if align == "l" else x - w
        self.box((x1, cy - h / 2, x1 + w, cy + h / 2), h / 2, bg)
        self.text(x1 + pad, cy, s, f, fg)
        return w

    def pair(self, x, cy, a, fa, ca, b, fb, cb, gap=16):
        """Dua teks sebaris (label tebal + keterangan), tanpa tumpang tindih."""
        self.text(x, cy, a, fa, ca)
        self.text(x + self.width(a, fa) + gap, cy, b, fb, cb)

    def _wrap(self, s, f, max_w, max_lines):
        def clip(line):
            if self.width(line, f) <= max_w:
                return line
            while line and self.width(line + "...", f) > max_w:
                line = line[:-1]
            return line.rstrip() + "..."

        words, lines, cur = s.split(), [], ""
        for i, w in enumerate(words):
            trial = f"{cur} {w}".strip()
            if self.width(trial, f) <= max_w or not cur:
                cur = trial
            elif len(lines) == max_lines - 1:
                cur = " ".join([cur] + words[i:])
                break
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        return [clip(line) for line in lines]

    def fit(self, s, box, size_max, size_min, bold, fill, max_lines=2, align="l", squash=True):
        """Teks selalu masuk kotak: kecilkan font dulu, lalu bungkus, terakhir potong dengan '...'."""
        x1, y1, x2, y2 = box
        max_w = x2 - x1
        s = " ".join(str(s).split()) if squash else str(s)
        lines, size = None, size_max
        while size >= size_min:
            f = self.font(size, bold)
            if self.width(s, f) <= max_w:
                lines = [s]
                break
            size -= 2
        if lines is None:
            size = size_min
            f = self.font(size, bold)
            lines = self._wrap(s, f, max_w, max_lines)
        lh = size * 1.2
        top = (y1 + y2) / 2 - lh * len(lines) / 2 + lh / 2
        x = {"l": x1, "c": (x1 + x2) / 2, "r": x2}[align]
        for i, line in enumerate(lines):
            self.text(x, top + i * lh, line, f, fill, align)

    def to_png(self) -> bytes:
        out = self.img.resize((self.w, self.h), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def build_schedule_image(schedule: dict, sunday_date) -> bytes:
    """Poster 1600 x 2000, tema gelap.

    Aturan layout (semua dijaga oleh kode):
    - Margin luar 48 px, padding dalam kartu 36 px, jarak antar-kolom 28 px.
    - Ukuran teks minimum 20 px; nama komandan 28-40 px (otomatis mengecil / dibungkus 2 baris).
    - Setiap teks berada di kotak tetap, tidak ada teks yang bergantung pada posisi teks lain.
    - Pakai hanya karakter Latin (tanpa emoji / simbol khusus) agar tidak muncul kotak kosong.
    """
    W, H, M = 1600, 2000, 48
    c = {k: _rgb(v) for k, v in THEME.items()}
    p = _Poster(W, H, c["bg"])
    end_date = sunday_date + timedelta(days=6)

    # ---------- Header (48-236)
    p.box((M, M, W - M, 236), 32, c["header"], c["border_hi"], 2)
    hx, right_x = M + 44, W - M - 44
    period = f"{sunday_date.strftime('%d %b %Y').upper()} - {end_date.strftime('%d %b %Y').upper()}"
    f_plabel, f_period = p.font(22, True), p.font(32, True)
    right_w = max(p.width("PERIOD", f_plabel), p.width(period, f_period))
    p.text(right_x, 122, "PERIOD", f_plabel, c["muted"], "r")
    p.text(right_x, 162, period, f_period, c["gold"], "r")
    p.text(hx, 80, "ALLIANCE OPERATIONS", p.font(24, True), c["gold"])
    p.fit("CONDUCTOR SCHEDULE", (hx, 106, right_x - right_w - 48, 162), 64, 48, True, c["text"], 1)
    p.text(hx, 196, "Weekly departure roster", p.font(28), c["soft"])

    # ---------- Ringkasan (252-344)
    my1, my2, gap = 252, 344, 20
    mw = (W - 2 * M - 2 * gap) // 3
    f_val, f_lab = p.font(48, True), p.font(22, True)
    for i, (val, label) in enumerate(
        [("14", "UNIQUE CONDUCTORS"), ("07", "SCHEDULED DAYS"), ("02", "DAILY DEPARTURES")]
    ):
        x1 = M + i * (mw + gap)
        p.box((x1, my1, x1 + mw, my2), 22, c["panel"], c["border"], 2)
        wv, wl = p.width(val, f_val), p.width(label, f_lab)
        gx = x1 + (mw - (wv + 18 + wl)) / 2
        p.text(gx, (my1 + my2) / 2, val, f_val, c["gold"])
        p.text(gx + wv + 18, (my1 + my2) / 2, label, f_lab, c["muted"])

    # ---------- Sunday (360-570)
    sy1, sy2 = 360, 570
    p.box((M, sy1, W - M, sy2), 28, c["gold_bg"], c["gold_deep"], 2)
    f_sun = p.font(38, True)
    p.text(84, sy1 + 40, "SUNDAY", f_sun, c["gold"])
    p.text(84 + p.width("SUNDAY", f_sun) + 22, sy1 + 40, sunday_date.strftime("%d %B %Y"), p.font(28), c["soft"])
    p.pill(W - 84, sy1 + 40, "SPECIAL ASSIGNMENT", c["gold"], c["gold_pill"], align="r")
    p.vline(800, sy1 + 84, sy2 - 28, c["gold_deep"])
    for x1, x2, n, role in [(84, 772, 1, "DOOM ELITE HUNTER"), (828, 1516, 2, "FARMING KING")]:
        p.pair(x1, sy1 + 100, role, p.font(22, True), c["gold"], f"{dep_time(n)} WIB", p.font(22), c["soft"])
        p.fit(schedule["Sunday"][n - 1], (x1, sy1 + 122, x2, sy2 - 20), 40, 28, True, c["text"], 2)

    # ---------- Monday-Saturday (586-1814)
    top, ch, cgap = 586, 193, 14
    f_day, f_date = p.font(36, True), p.font(24)
    f_lbl, f_time = p.font(22, True), p.font(22)
    for i, day in enumerate(DAYS[1:]):
        y1 = top + i * (ch + cgap)
        y2 = y1 + ch
        is_don = i < 3
        p.box((M, y1, W - M, y2), 22, c["panel"] if i % 2 == 0 else c["panel_alt"], c["border"], 2)

        # kolom kiri: hari, tanggal, kategori
        p.text(84, y1 + 42, day.upper(), f_day, c["text"])
        p.text(84, y1 + 88, (sunday_date + timedelta(days=i + 1)).strftime("%d %B %Y"), f_date, c["soft"])
        p.pill(
            84,
            y1 + 142,
            "TECHNOLOGY DONATION" if is_don else "ALLIANCE DUEL",
            c["green"] if is_don else c["red"],
            c["green_bg"] if is_don else c["red_bg"],
        )
        p.vline(428, y1 + 28, y2 - 28, c["border"])

        # dua kolom keberangkatan
        p.vline(986, y1 + 28, y2 - 28, c["border"])
        for x1, x2, n, color in [(456, 958, 1, c["gold"]), (1014, 1516, 2, c["cyan"])]:
            p.pair(x1, y1 + 48, f"DEPARTURE {n}", f_lbl, color, f"{dep_time(n)} WIB", f_time, c["soft"])
            p.fit(schedule[day][n - 1], (x1, y1 + 76, x2, y2 - 22), 40, 28, True, c["text"], 2)

    # ---------- Footer: aturan singkat (1832-1952)
    fy1, fy2 = 1832, 1952
    p.box((M, fy1, W - M, fy2), 24, c["header"], c["border_hi"], 2)
    p.text(W / 2, fy1 + 26, "RULES", p.font(22, True), c["gold"], "c")
    rules = [
        "Sun: Special Assignment   |   Mon-Wed: Technology Donation   |   Thu-Sat: Alliance Duel",
        "One slot per conductor   |   14 unique conductors   |   All times in WIB",
    ]
    for k, line in enumerate(rules):
        cy = fy1 + 60 + k * 32
        p.fit(line, (M + 40, cy - 15, W - M - 40, cy + 15), 24, 20, False, c["soft"], 1, "c", squash=False)

    return p.to_png()


# ==============================================================================
# ANTARMUKA PENGGUNA STREAMLIT
# ==============================================================================
# Paksa tema gelap dari script (tanpa config.toml). Di-bungkus try agar aman di semua versi Streamlit.
try:
    for _k, _v in {
        "theme.base": "dark",
        "theme.primaryColor": THEME["gold"],
        "theme.backgroundColor": THEME["bg"],
        "theme.secondaryBackgroundColor": THEME["panel"],
        "theme.textColor": THEME["text"],
    }.items():
        st._config.set_option(_k, _v)
except Exception:
    pass

st.set_page_config(
    page_title="Conductor Auto-Scheduler",
    page_icon="🚂",
    layout="wide",
)

# Catatan: mode gelap sebaiknya dipaksa lewat .streamlit/config.toml (lihat file terlampir).
# CSS di bawah adalah jaring pengaman agar teks tetap terbaca bila tema browser = terang.
_CSS = Template(
    """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    :root {
        --bg:$bg; --panel:$panel; --panel-alt:$panel_alt; --border:$border;
        --text:$text; --soft:$soft; --muted:$muted;
        --gold:$gold; --gold-deep:$gold_deep; --cyan:$cyan;
    }
    html, body, .stApp, .stApp button, .stApp input, .stApp textarea {
        font-family: 'Inter', 'Segoe UI', Roboto, Arial, sans-serif;
    }
    .stApp { background: linear-gradient(145deg, $bg 0%, #101D31 55%, $bg 100%); color: var(--text); }
    .block-container { padding-top: 2.4rem; max-width: 1280px; }
    [data-testid="stSidebar"] { background: #101B2D; border-right: 1px solid var(--border); }
    [data-testid="stHeader"] { background: rgba(11,20,36,.85); }

    /* ---- teks (jaring pengaman kontras) ---- */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 { color: var(--text) !important; letter-spacing: .2px; }
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li { color: var(--soft); }
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] * { color: var(--muted) !important; font-size: 13px; }
    .stApp [data-testid="stWidgetLabel"] p, .stApp label p { color: var(--soft) !important; }
    .stApp input, .stApp textarea { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }
    /* Kolom pilihan & input: SEMUA lapisan di dalam widget diberi latar gelap + teks terang */
    .stApp { color-scheme: dark; }
    .stApp [data-baseweb="select"], .stApp [data-baseweb="select"] *,
    .stApp [data-baseweb="input"], .stApp [data-baseweb="input"] *,
    .stApp [data-baseweb="base-input"], .stApp [data-baseweb="base-input"] *,
    .stApp [data-baseweb="textarea"], .stApp [data-baseweb="textarea"] *,
    .stApp [data-testid="stSelectbox"] [role="combobox"], .stApp [data-testid="stSelectbox"] [role="combobox"] * {
        background-color: #0F1B2E !important; color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important; border-color: var(--border) !important;
    }
    .stApp [data-baseweb="select"] svg, .stApp [data-baseweb="input"] svg { fill: var(--soft) !important; background: transparent !important; }
    .stApp [data-baseweb="select"] input::placeholder, .stApp input::placeholder { color: var(--muted) !important; opacity: 1; }
    .stApp [data-testid="stCheckbox"] span { color: var(--text); }
    div[data-baseweb="popover"] ul, div[data-baseweb="popover"] [role="listbox"] { background: #12213A !important; }
    div[data-baseweb="popover"] li, div[data-baseweb="popover"] li * { color: var(--text) !important; background-color: transparent !important; }
    div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] { background-color: #1F3556 !important; }
    [data-testid="stFileUploaderDropzone"] { background: #0F1B2E; border: 1px dashed #3C5A80; }
    [data-testid="stFileUploaderDropzone"] * { color: var(--soft) !important; }
    [data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 12px; background: var(--panel); }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--text) !important; }
    div[data-testid="stAlert"], div[data-testid="stAlert"] > div, div[data-testid="stAlertContainer"] {
        background: var(--panel) !important; border-radius: 12px;
    }
    div[data-testid="stAlert"] { border: 1px solid var(--border); }
    div[data-testid="stAlert"] *, div[data-testid="stAlertContainer"] * { color: #E6EDF6 !important; }
    [data-testid="stCode"] pre { background: #0F1B2E !important; color: #E6EDF6 !important;
        font-size: 14px; line-height: 1.6; white-space: pre-wrap !important; }
    hr { border-color: var(--border) !important; }

    /* ---- komponen ---- */
    .hero {
        padding: 28px 32px; border-radius: 22px; margin-bottom: 18px;
        background: linear-gradient(115deg, #183454 0%, #14243A 58%, #26354A 100%);
        border: 1px solid #385474;
    }
    .hero-kicker { color: var(--gold); font-size: 13px; font-weight: 800; letter-spacing: 2px; }
    .hero-title { color: var(--text); font-size: 34px; font-weight: 800; line-height: 1.15; margin: 6px 0 0 0; }
    .hero-sub { color: #D5E0EE; font-size: 15px; margin-top: 6px; }
    .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 16px 20px; }
    .kpi-label { color: #B6C4D6; font-size: 12px; font-weight: 700; letter-spacing: 1.2px; }
    .kpi-value { color: var(--gold); font-size: 32px; font-weight: 800; line-height: 1.25; }
    .kpi-sub { color: var(--muted); font-size: 13px; }
    .section-kicker { color: var(--gold); font-size: 12px; font-weight: 800; letter-spacing: 1.5px; }
    .upload-card {
        background: var(--panel); border: 1px solid var(--border); border-radius: 18px;
        padding: 18px 20px 14px 20px; min-height: 112px; margin-bottom: 10px;
    }
    .upload-card.donation { border-top: 4px solid var(--gold); }
    .upload-card.duel { border-top: 4px solid var(--cyan); }
    .upload-title { color: var(--text); font-size: 20px; font-weight: 700; margin: 4px 0 2px 0; }
    .small-muted { color: var(--muted); font-size: 13px; }
    .field-label { color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: 1.2px; margin-bottom: 6px; }
    .rank { color: var(--text); font-size: 22px; font-weight: 800; line-height: 1.2; margin-bottom: 6px; }
    .ocr-text { color: var(--text); font-size: 15px; font-weight: 600; word-break: break-word; padding-top: 6px; }
    .row-sep { border: 0; border-top: 1px solid var(--border); margin: 10px 0 14px 0; opacity: .7; }
    .pill {
        display: inline-block; padding: 3px 10px; border-radius: 999px; border: 1px solid transparent;
        font-size: 12px; font-weight: 700; letter-spacing: .6px; white-space: nowrap;
    }
    .pill.exact { color: #34D399; background: #0F2F2A; border-color: #1F5C4D; }
    .pill.auto { color: #7DD3FC; background: #0F2A3D; border-color: #1F4D6E; }
    .pill.review { color: #FCD34D; background: #3A2E14; border-color: #7A5F1F; }
    .pill.not_in_db { color: #FDA4AF; background: #3B1C28; border-color: #7A3347; }
    .legend { display: flex; flex-wrap: wrap; gap: 8px 22px; margin: 4px 0 14px 0; color: var(--muted); font-size: 13px; }
    .legend span.t { margin-left: 8px; }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #C99B35, #F5C451); color: #111827;
        border: 0; font-weight: 800; letter-spacing: .4px; min-height: 48px;
    }
    div.stButton > button[kind="primary"]:hover { border: 0; color: #111827; filter: brightness(1.06); }
    div[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--border); padding: 14px 16px; border-radius: 16px; }
    div[data-testid="stMetricLabel"] * { color: #B6C4D6 !important; }
    div[data-testid="stMetricValue"] * { color: var(--gold) !important; }
    div[data-testid="stTabs"] button { font-weight: 700; }
    div[data-testid="stTabs"] button p { color: var(--soft) !important; font-size: 15px; }
    div[data-testid="stTabs"] button[aria-selected="true"] p { color: var(--gold) !important; }
    """
).substitute(THEME)
st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)

# Streamlit baru memakai width="stretch"; versi lama memakai use_container_width=True.
STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}
STATUS_LABEL = {"exact": "EXACT", "auto": "AUTO", "review": "REVIEW", "not_in_db": "NOT IN DB"}


def kpi_card(label: str, value: str, sub: str) -> str:
    return (
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
    )


# ---------------- SIDEBAR: DATABASE ----------------
with st.sidebar:
    st.markdown("### DATABASE CONTROL")
    st.caption("Commander master data source")
    sheet_url = st.text_input("Google Sheet CSV URL", value=DEFAULT_SHEET_URL)
    manual_col = st.text_input(
        "Manual Name Column (optional)",
        value="",
        placeholder="Auto-detect, e.g. Name",
    )
    reload_db = st.button("Reload Commander Database", **STRETCH)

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
    st.caption("OCR  |  Verification  |  Weekly Allocation")

# ---------------- HERO ----------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">ALLIANCE OPERATIONS CENTER</div>
      <div class="hero-title">CONDUCTOR AUTO-SCHEDULER</div>
      <div class="hero-sub">Weekly commander management, ranking verification and departure scheduling.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
m1, m2, m3 = st.columns(3)
m1.markdown(kpi_card("WEEKLY SLOTS", "14", "Unique conductors"), unsafe_allow_html=True)
m2.markdown(kpi_card("SCHEDULED DAYS", "7", "Sunday to Saturday"), unsafe_allow_html=True)
m3.markdown(
    kpi_card("DAILY DEPARTURES", "2", f"{DEPARTURES[1][0]} and {DEPARTURES[2][0]} WIB"),
    unsafe_allow_html=True,
)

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
        '<div class="upload-card donation"><div class="section-kicker">TECHNOLOGY DONATION</div>'
        '<div class="upload-title">Donation Ranking</div>'
        '<div class="small-muted">Commander ranking screenshots  |  PNG / JPG / WEBP</div></div>',
        unsafe_allow_html=True,
    )
    donation_files = st.file_uploader(
        "Select Donation screenshots",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="donation_uploader",
    )
    if donation_files:
        st.caption(f"{len(donation_files)} file(s) selected")
        with st.expander("View uploaded Donation files"):
            for f in donation_files:
                st.write(f.name)
with col_up2:
    st.markdown(
        '<div class="upload-card duel"><div class="section-kicker">ALLIANCE DUEL</div>'
        '<div class="upload-title">Alliance Duel Ranking</div>'
        '<div class="small-muted">Commander ranking screenshots  |  PNG / JPG / WEBP</div></div>',
        unsafe_allow_html=True,
    )
    duel_files = st.file_uploader(
        "Select Alliance Duel screenshots",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="duel_uploader",
    )
    if duel_files:
        st.caption(f"{len(duel_files)} file(s) selected")
        with st.expander("View uploaded Alliance Duel files"):
            for f in duel_files:
                st.write(f.name)

if st.button("RUN OCR & NAME VERIFICATION", type="primary", **STRETCH):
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
    st.markdown(
        '<div class="legend">'
        '<div><span class="pill exact">EXACT</span><span class="t">100% match</span></div>'
        '<div><span class="pill auto">AUTO</span><span class="t">corrected automatically</span></div>'
        '<div><span class="pill review">REVIEW</span><span class="t">confirmation required</span></div>'
        '<div><span class="pill not_in_db">NOT IN DB</span><span class="t">no database match</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    def render_verification_panel(entries: list[dict], prefix: str, title: str):
        st.markdown(f"#### {title}")
        verified_list = []
        for idx, item in enumerate(entries):
            status = item["status"]
            raw = item["ocr_name"]
            default_final = item["final_name"]

            c1, c2, c3 = st.columns([0.9, 1.5, 2.6])
            with c1:
                st.markdown(
                    f'<div class="field-label">RANK</div><div class="rank">#{item["rank"]}</div>'
                    f'<span class="pill {status}">{STATUS_LABEL.get(status, status.upper())}</span>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="field-label">OCR DETECTED</div><div class="ocr-text">{html.escape(raw)}</div>',
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown('<div class="field-label">FINAL COMMANDER</div>', unsafe_allow_html=True)
                cand_names = [nm for _, nm in item.get("candidates", [])]
                options = list(dict.fromkeys([default_final] + cand_names + commander_db + ["[Enter Manually...]"]))
                selected_opt = st.selectbox(
                    f"Final commander, rank {item['rank']}",
                    options=options,
                    index=0,
                    key=f"{prefix}_sel_{idx}",
                    label_visibility="collapsed",
                )
                if selected_opt == "[Enter Manually...]":
                    final_val = st.text_input(
                        f"Manual name, rank {item['rank']}",
                        value=raw,
                        key=f"{prefix}_man_{idx}",
                        label_visibility="collapsed",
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
            st.markdown('<hr class="row-sep">', unsafe_allow_html=True)
        return dedup_entries(verified_list)

    col_v1, col_v2 = st.columns(2, gap="large")
    with col_v1:
        with st.container(border=True):
            donation_final_data = render_verification_panel(
                st.session_state["donation_raw_entries"], "don", "Technology Donation Candidates"
            )
            st.metric("Unique Donation Candidates", len(donation_final_data))
    with col_v2:
        with st.container(border=True):
            duel_final_data = render_verification_panel(
                st.session_state["duel_raw_entries"], "duel", "Alliance Duel Candidates"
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
        st.markdown('<div class="section-kicker">DEPARTURE 1</div>', unsafe_allow_html=True)
        st.caption(f"Doom Elite Hunter  |  {dep_time(1)} WIB")
        doom_choice = st.selectbox("Doom Elite Hunter commander", options=db_options_sunday, key="doom_select")
        if doom_choice == "[Enter Manually...]":
            sunday_doom = st.text_input("Manual Doom Elite Hunter name").strip()
        else:
            sunday_doom = doom_choice.strip()
    with col_s3:
        st.markdown('<div class="section-kicker">DEPARTURE 2</div>', unsafe_allow_html=True)
        st.caption(f"Farming King  |  {dep_time(2)} WIB")
        farm_choice = st.selectbox("Farming King commander", options=db_options_sunday, key="farm_select")
        if farm_choice == "[Enter Manually...]":
            sunday_farming = st.text_input("Manual Farming King name").strip()
        else:
            sunday_farming = farm_choice.strip()

    if st.button("GENERATE WEEKLY CONDUCTOR SCHEDULE", type="primary", **STRETCH):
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
    st.caption("14 unique conductor assignments  |  7 days  |  2 departures per day")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["WhatsApp Message", "PNG Poster", "Excel Schedule", "Selection Audit"]
    )
    with tab1:
        st.caption("Text only, no emoji. Copy and paste into WhatsApp; *asterisks* display as bold.")
        st.code(res["wa_text"], language=None)
    with tab2:
        st.image(res["img_bytes"], caption="Conductor Weekly Schedule  |  1600 x 2000 PNG", **STRETCH)
        st.caption("Tip: in WhatsApp, send the PNG as a Document to avoid image compression.")
        st.download_button(
            label="DOWNLOAD PNG POSTER",
            data=res["img_bytes"],
            file_name=f"Conductor_Schedule_{res['sunday_str']}.png",
            mime="image/png",
            **STRETCH,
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
                    f"Departure 1 ({dep_time(1)} WIB)": d1,
                    f"Departure 2 ({dep_time(2)} WIB)": d2,
                }
            )
        st.dataframe(pd.DataFrame(sched_rows), **STRETCH, hide_index=True)
        st.download_button(
            label="DOWNLOAD EXCEL WORKBOOK",
            data=res["excel_bytes"],
            file_name=f"Conductor_Schedule_{res['sunday_str']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            **STRETCH,
        )
    with tab4:
        st.dataframe(pd.DataFrame(res["audit"]), **STRETCH, hide_index=True)
