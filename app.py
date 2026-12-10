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
st.set_page_config(
    page_title="Conductor Auto-Scheduler",
    page_icon="🚂",
    layout="wide",
)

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


def _get_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_schedule_image(schedule: dict, sunday_date) -> bytes:
    """Membuat kartu gambar jadwal mingguan (PNG)."""
    width, height = 1000, 760
    img = Image.new("RGB", (width, height), color=(18, 24, 38))
    draw = ImageDraw.Draw(img)

    font_title = _get_font(28)
    font_sub = _get_font(18)
    font_hdr = _get_font(17)
    font_row = _get_font(17)
    font_foot = _get_font(14)

    end_date = sunday_date + timedelta(days=6)
    draw.rectangle([(0, 0), (width, 105)], fill=(30, 58, 138))
    draw.text((40, 24), "CONDUCTOR SCHEDULE", fill=(255, 255, 255), font=font_title)
    draw.text(
        (40, 64),
        f"Periode: {sunday_date.strftime('%d/%m/%Y')} - {end_date.strftime('%d/%m/%Y')}",
        fill=(219, 234, 254),
        font=font_sub,
    )

    # Header tabel
    y = 125
    draw.rectangle([(40, y), (width - 40, y + 45)], fill=(51, 65, 85))
    draw.text((60, y + 12), "HARI & TANGGAL", fill=(255, 255, 255), font=font_hdr)
    draw.text((340, y + 12), "DEPARTURE 1 (15.00 WIB)", fill=(250, 204, 21), font=font_hdr)
    draw.text((660, y + 12), "DEPARTURE 2 (19.00 WIB)", fill=(56, 189, 248), font=font_hdr)

    y += 52
    for i, day in enumerate(DAYS):
        dt_str = (sunday_date + timedelta(days=i)).strftime("%d/%m/%Y")
        d1, d2 = schedule[day]
        bg = (30, 41, 59) if i % 2 == 0 else (23, 32, 48)
        if day == "Sunday":
            bg = (69, 26, 3)
        draw.rectangle([(40, y), (width - 40, y + 62)], fill=bg)
        draw.text((60, y + 19), f"{day} ({dt_str})", fill=(241, 245, 249), font=font_row)
        draw.text((340, y + 19), d1, fill=(255, 255, 255), font=font_row)
        draw.text((660, y + 19), d2, fill=(255, 255, 255), font=font_row)
        y += 68

    draw.text(
        (40, height - 45),
        "Rules: Sun = Special Assignment | Mon-Wed = Tech Donation | Thu-Sat = Alliance Duel (14 Unique Conductors)",
        fill=(148, 163, 184),
        font=font_foot,
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


# ==============================================================================
# ANTARMUKA PENGGUNA STREAMLIT
# ==============================================================================
st.title("🚂 Conductor Auto-Scheduler")
st.markdown(
    "**Alur:** Upload screenshot ranking per kategori → OCR & verifikasi nama → "
    "input 2 kondektur khusus Minggu → generate jadwal otomatis (14 kondektur unik)."
)

# ---------------- SIDEBAR: DATABASE KOMANDAN ----------------
with st.sidebar:
    st.header("⚙️ Pengaturan Database")
    sheet_url = st.text_input("URL Google Sheet (CSV)", value=DEFAULT_SHEET_URL)
    manual_col = st.text_input("Nama Kolom Manual (opsional)", value="", placeholder="Otomatis deteksi 'Name'")

    if st.button("🔄 Muat Ulang Database"):
        load_commander_database.clear()

    try:
        commander_db, detected_col, all_cols = load_commander_database(
            sheet_url, manual_col.strip() or None
        )
        st.success(f"Database aktif: **{len(commander_db)}** komandan (kolom `{detected_col}`)")
        with st.expander("Lihat daftar komandan"):
            st.write(commander_db)
    except Exception as exc:
        st.error(f"Gagal memuat database: {exc}")
        commander_db = []

# ---------------- TAHAP 1: UPLOAD SCREENSHOT & PROSES OCR ----------------
st.header("1. Upload Screenshot Ranking")
sort_files_by_name = st.checkbox(
    "Urutkan file otomatis berdasarkan nama file (misal: Part 1, Part 2, Part 3)",
    value=True,
)

col_up1, col_up2 = st.columns(2)
with col_up1:
    st.subheader("🏆 Technology Donation")
    donation_files = st.file_uploader(
        "Pilih screenshot Donation (rank tertinggi → terendah)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="donation_uploader",
    )

with col_up2:
    st.subheader("⚔️ Alliance Duel")
    duel_files = st.file_uploader(
        "Pilih screenshot Alliance Duel (rank tertinggi → terendah)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="duel_uploader",
    )

if st.button("🔍 Jalankan OCR & Verifikasi Nama", type="primary", use_container_width=True):
    if not commander_db:
        st.error("Database komandan belum berhasil dimuat. Periksa pengaturan di sidebar.")
    elif not donation_files or not duel_files:
        st.warning("Harap unggah minimal satu screenshot untuk **Technology Donation** dan **Alliance Duel**.")
    else:
        try:
            ocr_reader = load_ocr_reader()
            with st.spinner("Membaca screenshot Technology Donation..."):
                don_entries, don_logs = process_uploaded_category(
                    ocr_reader, donation_files, "donation", commander_db, sort_files_by_name
                )
            with st.spinner("Membaca screenshot Alliance Duel..."):
                duel_entries, duel_logs = process_uploaded_category(
                    ocr_reader, duel_files, "duel", commander_db, sort_files_by_name
                )

            st.session_state["donation_raw_entries"] = don_entries
            st.session_state["duel_raw_entries"] = duel_entries
            st.session_state["ocr_logs"] = (don_logs, duel_logs)
            st.success("✅ Proses OCR selesai! Silakan periksa hasil verifikasi nama di bawah ini.")
        except Exception as exc:
            st.error(f"❌ Terjadi kesalahan saat OCR: {exc}")

# ---------------- TAHAP 2: VERIFIKASI INTERAKTIF HASIL OCR ----------------
if "donation_raw_entries" in st.session_state and "duel_raw_entries" in st.session_state:
    st.divider()
    st.header("2. Verifikasi & Koreksi Hasil OCR")
    st.caption(
        "Status: ✅ `exact` (cocok 100%) | 🔄 `auto` (koreksi otomatis) | "
        "❓ `review` (perlu konfirmasi) | ⚠️ `not_in_db` (tidak ditemukan di database)"
    )

    def render_verification_panel(entries: list[dict], prefix: str, title: str):
        st.subheader(title)
        verified_list = []
        icon_map = {"exact": "✅", "auto": "🔄", "review": "❓", "not_in_db": "⚠️"}

        for idx, item in enumerate(entries):
            status = item["status"]
            raw = item["ocr_name"]
            default_final = item["final_name"]
            icon = icon_map.get(status, "•")

            c1, c2, c3 = st.columns([1.2, 2.5, 2.3])
            with c1:
                st.markdown(f"**Rank {item['rank']}** {icon} `{status}`")
            with c2:
                st.text(f"OCR: {raw}")
            with c3:
                # Buat opsi pilihan cepat: rekomendasi teratas + seluruh database + input manual
                cand_names = [nm for _, nm in item.get("candidates", [])]
                options = list(dict.fromkeys([default_final] + cand_names + commander_db + ["[Ketik Manual...]"]))
                selected_opt = st.selectbox(
                    f"Nama Final Rank {item['rank']}",
                    options=options,
                    index=0,
                    key=f"{prefix}_sel_{idx}",
                    label_visibility="collapsed",
                )
                if selected_opt == "[Ketik Manual...]":
                    final_val = st.text_input(
                        f"Ketik nama Rank {item['rank']}",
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
        return dedup_entries(verified_list)

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        donation_final_data = render_verification_panel(
            st.session_state["donation_raw_entries"], "don", "🏆 Kandidat Technology Donation"
        )
        st.info(f"Total kandidat unik Donation: **{len(donation_final_data)}**")

    with col_v2:
        duel_final_data = render_verification_panel(
            st.session_state["duel_raw_entries"], "duel", "⚔️ Kandidat Alliance Duel"
        )
        st.info(f"Total kandidat unik Duel: **{len(duel_final_data)}**")

    # ---------------- TAHAP 3: INPUT MINGGU & GENERATE JADWAL ----------------
    st.divider()
    st.header("3. Input Tanggal & Kondektur Khusus Hari Minggu")

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        picked_date = st.date_input("📅 Tanggal Sunday (awal minggu)", value=datetime.now().date())
        sunday_date = get_sunday_of_week(picked_date)
        saturday_date = sunday_date + timedelta(days=6)
        st.caption(f"Periode jadwal: **{sunday_date.strftime('%d/%m/%Y')} – {saturday_date.strftime('%d/%m/%Y')}**")

    db_options_sunday = [""] + commander_db + ["[Ketik Manual...]"]

    with col_s2:
        doom_choice = st.selectbox(
            "👑 Departure 1 — Doom Elite Hunter",
            options=db_options_sunday,
            key="doom_select",
        )
        if doom_choice == "[Ketik Manual...]":
            sunday_doom = st.text_input("Nama manual Doom Elite Hunter").strip()
        else:
            sunday_doom = doom_choice.strip()

    with col_s3:
        farm_choice = st.selectbox(
            "👑 Departure 2 — Farming King",
            options=db_options_sunday,
            key="farm_select",
        )
        if farm_choice == "[Ketik Manual...]":
            sunday_farming = st.text_input("Nama manual Farming King").strip()
        else:
            sunday_farming = farm_choice.strip()

    if st.button("🚂 Generate Jadwal Kondektur", type="primary", use_container_width=True):
        if not sunday_doom or not sunday_farming:
            st.error("Kedua nama kondektur khusus hari Minggu wajib diisi.")
        elif sunday_doom.casefold() == sunday_farming.casefold():
            st.error("Nama kondektur Minggu Departure 1 dan Departure 2 tidak boleh sama.")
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
            except Exception as exc:
                st.error(f"❌ Gagal menyusun jadwal: {exc}")

# ---------------- TAHAP 4: OUTPUT JADWAL FINAL ----------------
if "generated_result" in st.session_state:
    res = st.session_state["generated_result"]
    st.divider()
    st.header("4. Hasil Jadwal Kondektur Final (14 Slot Unik)")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📋 Teks Siap Copy (WhatsApp)", "🖼️ Kartu Jadwal (PNG)", "📊 Tabel & Download Excel", "🔎 Audit Pemilihan"]
    )

    with tab1:
        st.caption("Klik ikon salin di pojok kanan atas kotak teks di bawah ini:")
        st.code(res["wa_text"], language=None)

    with tab2:
        st.image(res["img_bytes"], caption="Preview Kartu Jadwal Kondektur", use_container_width=True)
        st.download_button(
            label="⬇️ Download Gambar Jadwal (.png)",
            data=res["img_bytes"],
            file_name=f"Conductor_Schedule_{res['sunday_str']}.png",
            mime="image/png",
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
                    "Departure 1 (15.00–16.00 WIB)": d1,
                    "Departure 2 (19.00–20.00 WIB)": d2,
                }
            )
        st.dataframe(pd.DataFrame(sched_rows), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Download File Excel (.xlsx)",
            data=res["excel_bytes"],
            file_name=f"Conductor_Schedule_{res['sunday_str']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    with tab4:
        st.dataframe(pd.DataFrame(res["audit"]), use_container_width=True, hide_index=True)
