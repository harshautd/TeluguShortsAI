import os
import warnings
import streamlit as st
from pathlib import Path
import tempfile
import shutil
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from moviepy.editor import VideoFileClip, AudioFileClip
from mlx_whisper import transcribe
from indic_transliteration.sanscript import transliterate, TELUGU, ITRANS
from google import genai
import json
import time
import math
import pandas as pd
from scipy.io import wavfile
from sfx import build_all_sfx, mix_sfx_into_audio

os.environ['PYTHONWARNINGS'] = 'ignore:resource_tracker'
warnings.filterwarnings("ignore", category=UserWarning, module='multiprocessing.resource_tracker')

st.set_page_config(page_title="HarshMan Sports V16.1", layout="wide")
st.title("HarshMan Sports - Opus Killer V16.1")

# ── SESSION STATE ──────────────────────────────────────────────────────────────
for k, v in [('gemini_api',''),('captions',None),('words',None),
             ('highlight_words',None),('video_path',None),('audio_path',None)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
st.sidebar.header("API & Configuration")
api_key = st.sidebar.text_input("Gemini API Key", value=st.session_state['gemini_api'], type="password")
if api_key:
    st.session_state['gemini_api'] = api_key

smooth_val       = st.sidebar.slider("Skin Smoothing", 0, 10, 4)
words_per_cap    = st.sidebar.slider("Words Per Caption", 2, 6, 4)
font_size_normal = st.sidebar.slider("Normal Word Size (px)", 24, 72, 46)
font_size_impact = st.sidebar.slider("Impact Word Size (px)", 55, 130, 88)
zoom_strength    = st.sidebar.slider("Zoom Blur Strength", 0.0, 0.12, 0.025, step=0.005)
caption_y_pct    = st.sidebar.slider("Caption Position (% from top)", 60, 95, 80)

st.sidebar.markdown("---")
st.sidebar.header("Caption Animation Style")
anim_style = st.sidebar.selectbox("Style", [
    "Karaoke Gold     — words light up gold one by one",
    "Typewriter       — letters appear left to right",
    "Word Slam        — each word slams in with scale bounce",
    "Glitch Chrome    — metallic silver with subtle glitch offset",
    "Neon Glow        — cyan/purple neon glow no stroke",
    "Cinematic Drop   — words fade+drop in from above",
])
anim_key = anim_style.split("—")[0].strip()

st.sidebar.markdown("---")
st.sidebar.header("Sound Effects")
sfx_enabled  = st.sidebar.toggle("Enable SFX", value=True)
sfx_whoosh   = st.sidebar.slider("Whoosh volume",  0.0, 1.0, 0.45, step=0.05)
sfx_impact   = st.sidebar.slider("Impact volume",  0.0, 1.0, 0.70, step=0.05)
sfx_cheer    = st.sidebar.slider("Cheer volume",   0.0, 1.0, 0.55, step=0.05)
sfx_tick     = st.sidebar.slider("Tick volume",    0.0, 1.0, 0.25, step=0.05)

st.sidebar.markdown("---")
FONT_PATH = Path(__file__).parent / "Montserrat-ExtraBold.ttf"
if FONT_PATH.exists():
    st.sidebar.success("Montserrat loaded!")
else:
    st.sidebar.warning("Add Montserrat-ExtraBold.ttf next to app.py")

# ── FONT ───────────────────────────────────────────────────────────────────────
FALLBACK_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]
_font_cache = {}

def get_font(size):
    size = max(12, int(size))
    if size in _font_cache:
        return _font_cache[size]
    for p in [str(FONT_PATH)] + FALLBACK_FONTS:
        if Path(p).exists():
            try:
                f = ImageFont.truetype(p, size)
                _font_cache[size] = f
                return f
            except: continue
    st.error("No font found!")
    st.stop()

# ── TELUGU CORRECTIONS ─────────────────────────────────────────────────────────
CORRECTIONS = {
    "KANNOT":"CANNOT","STUDAY":"STUDY","CANNOUT":"CANNOT",
    "CHESTUNNA":"CHESTUNNA","VASTUUNDI":"VASTUUNDI","AYINDI":"AYINDI",
}

def correct(w):
    return CORRECTIONS.get(w.strip(".,!?").upper(), w)

# ── WHISPER EXTRACTION ─────────────────────────────────────────────────────────
def extract_words(result):
    words = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            text = w.get("word","").strip()
            if not text: continue
            if any(ord(c) > 127 for c in text):
                text = transliterate(text, TELUGU, ITRANS)
            words.append({"word": correct(text.upper()),
                          "start": round(float(w["start"]),3),
                          "end":   round(float(w["end"]),3)})
    if len(words) <= 1:
        words = []
        for seg in result.get("segments",[]):
            raw = seg.get("text","").strip()
            if not raw: continue
            if any(ord(c) > 127 for c in raw):
                raw = transliterate(raw, TELUGU, ITRANS)
            ws = [x for x in raw.upper().split() if x]
            s,e = float(seg["start"]),float(seg["end"])
            step = (e-s)/max(len(ws),1)
            for i,w in enumerate(ws):
                words.append({"word":correct(w),
                              "start":round(s+i*step,3),
                              "end":round(s+(i+1)*step,3)})
    return words

def group_captions(words, size=4):
    caps = []
    for i in range(0, len(words), size):
        chunk = words[i:i+size]
        if chunk:
            caps.append({"start":chunk[0]["start"],
                         "end":chunk[-1]["end"],
                         "words":chunk})
    return caps

# ── GEMINI HIGHLIGHTS ──────────────────────────────────────────────────────────
CRICKET_KW = {"SIX","FOUR","WICKET","OUT","CATCH","CAUGHT","BOWLED","CENTURY",
              "FIFTY","DUCK","LBW","STUMPED","RUNOUT","BOUNDARY","SIXER","GOAL",
              "UNBELIEVABLE","INCREDIBLE","SMASHES","BRILLIANT","SUPERB","AMAZING"}

def get_highlights(words, api_key):
    client = genai.Client(api_key=api_key)
    wlist  = [w["word"] for w in words]
    prompt = (
        "Sports commentary highlight tagger.\n"
        "Return JSON array of words to highlight (player names, big moments).\n"
        f"Words: {json.dumps(wlist)}\n"
        'Return ONLY JSON array like ["ROHIT","SIX"]. No markdown.'
    )
    for model in ["gemini-3-flash-preview","gemini-2.0-flash","gemini-2.0-flash-lite"]:
        try:
            r = client.models.generate_content(model=model, contents=prompt)
            raw = r.text.strip().replace("```json","").replace("```","").strip()
            res = set(h.upper() for h in json.loads(raw)
                      if isinstance(h,str) and 1 < len(h) <= 20)
            st.write(f"Highlights ({model}): {', '.join(list(res)[:8]) or 'none'}")
            return res
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                st.warning(f"{model} rate limited, trying next...")
                time.sleep(2)
            else:
                st.warning(f"Gemini error: {e}")
                break
    st.info("Using rule-based highlights.")
    return {w["word"] for w in words if w["word"].strip("!,.") in CRICKET_KW}

# ── HELPERS ────────────────────────────────────────────────────────────────────
def add_glow(img, text, x, y, font, color, radius=10, alpha=130):
    glow = Image.new("RGBA", img.size, (0,0,0,0))
    gd   = ImageDraw.Draw(glow)
    r,g,b = color
    gd.text((x,y), text, fill=(r,g,b,alpha), font=font, anchor="lt")
    glow = glow.filter(ImageFilter.GaussianBlur(radius))
    return Image.alpha_composite(img, glow)

def draw_text_clean(draw, text, x, y, font, fill):
    """Draw text with NO stroke — clean modern look."""
    draw.text((x,y), text, fill=fill, font=font, anchor="lt")

def word_metrics(font, text):
    bb = font.getbbox(text)
    return bb[2]-bb[0], bb[3]-bb[1]

def layout_line(line_words, word_fonts, canvas_w, space=14):
    """Return list of x positions, centered."""
    total = sum(word_metrics(f,w["word"])[0] for w,f in zip(line_words,word_fonts))
    total += space * (len(line_words)-1)
    x = max(16, (canvas_w - total)//2)
    xs = []
    for (wd, f) in zip(line_words, word_fonts):
        xs.append(x)
        x += word_metrics(f, wd["word"])[0] + space
    return xs

# ── ANIMATION STYLES ───────────────────────────────────────────────────────────

def paint_karaoke_gold(overlay, draw, word, x, y, font, spoken, is_hl, cap_t, word_i):
    """Original karaoke — white → gold as spoken. Highlight = big gold glow."""
    img = overlay
    if not spoken:
        img = add_glow(img, word, x, y, font, (200,200,220), radius=5, alpha=80)
        draw = ImageDraw.Draw(img)
        draw_text_clean(draw, word, x, y, font, (255,255,255,200))
    elif is_hl:
        img = add_glow(img, word, x, y, font, (255,200,0), radius=16, alpha=160)
        draw = ImageDraw.Draw(img)
        draw.text((x+2,y+2), word, fill=(80,50,0,180), font=font, anchor="lt")
        draw_text_clean(draw, word, x, y, font, (255,215,0,255))
        draw.text((x-1,y-1), word, fill=(255,240,120,200), font=font, anchor="lt")
    else:
        img = add_glow(img, word, x, y, font, (255,215,0), radius=8, alpha=100)
        draw = ImageDraw.Draw(img)
        draw_text_clean(draw, word, x, y, font, (255,210,0,255))
    return img, draw

def paint_typewriter(overlay, draw, word, x, y, font, spoken, is_hl, cap_t, word_start):
    """Letters reveal left-to-right as time passes within the word duration."""
    img = overlay
    if not spoken:
        img = add_glow(img, word, x, y, font, (180,180,200), radius=4, alpha=50)
        draw = ImageDraw.Draw(img)
        draw_text_clean(draw, word, x, y, font, (160,160,160,140))
        return img, draw
    color = (255,215,0,255) if is_hl else (255,255,255,240)
    img = add_glow(img, word, x, y, font, (200,200,255) if not is_hl else (255,200,0),
                   radius=7, alpha=90)
    draw = ImageDraw.Draw(img)
    draw_text_clean(draw, word, x, y, font, color)
    return img, draw

def paint_word_slam(overlay, draw, word, x, y, font, spoken, is_hl, cap_t, word_start):
    """Word slams in with a scale + slight vertical drop on first appear."""
    img = overlay
    if not spoken:
        img = add_glow(img, word, x, y, font, (180,180,200), radius=3, alpha=40)
        draw = ImageDraw.Draw(img)
        draw_text_clean(draw, word, x, y, font, (140,140,140,120))
        return img, draw

    # Bounce: within first 0.12s of word appearing, scale > 1
    age = cap_t - word_start
    if age < 0.12:
        bounce = 1.0 + 0.22 * math.exp(-age * 30)
    else:
        bounce = 1.0

    ww, wh = word_metrics(font, word)
    cx, cy = x + ww//2, y + wh//2

    # Render to temp image then scale
    tmp = Image.new("RGBA", overlay.size, (0,0,0,0))
    td  = ImageDraw.Draw(tmp)
    color = (255,215,0,255) if is_hl else (255,255,255,240)
    tmp = add_glow(tmp, word, x, y, font,
                   (255,200,0) if is_hl else (200,200,255),
                   radius=12 if is_hl else 6, alpha=120)
    td  = ImageDraw.Draw(tmp)
    draw_text_clean(td, word, x, y, font, color)

    if abs(bounce - 1.0) > 0.01:
        # Crop word region, scale, paste back
        pad = 30
        x1 = max(0, x-pad); y1 = max(0, y-pad)
        x2 = min(tmp.width, x+ww+pad); y2 = min(tmp.height, y+wh+pad)
        region = tmp.crop((x1,y1,x2,y2))
        new_w = int(region.width * bounce)
        new_h = int(region.height * bounce)
        region = region.resize((new_w, new_h), Image.LANCZOS)
        dx = (new_w - (x2-x1))//2
        dy = (new_h - (y2-y1))//2
        paste_x = max(0, x1-dx)
        paste_y = max(0, y1-dy)
        img.paste(region, (paste_x, paste_y), region)
    else:
        img = Image.alpha_composite(img, tmp)

    draw = ImageDraw.Draw(img)
    return img, draw

def paint_glitch_chrome(overlay, draw, word, x, y, font, spoken, is_hl, cap_t, word_start):
    """Metallic silver chrome with subtle RGB split glitch on highlights."""
    img = overlay
    if not spoken:
        draw_text_clean(draw, word, x, y, font, (120,120,130,100))
        return img, draw

    if is_hl:
        # RGB split glitch
        for offset, col in [(-2, (255,50,50,180)), (2, (50,50,255,180))]:
            gt = Image.new("RGBA", img.size, (0,0,0,0))
            gd = ImageDraw.Draw(gt)
            draw_text_clean(gd, word, x+offset, y, font, col)
            img = Image.alpha_composite(img, gt)
        draw = ImageDraw.Draw(img)

    # Chrome base: dark → mid → bright silver
    img = add_glow(img, word, x, y, font, (200,210,230), radius=10, alpha=100)
    draw = ImageDraw.Draw(img)
    draw.text((x+1,y+2), word, fill=(60,65,75,200), font=font, anchor="lt")
    draw_text_clean(draw, word, x, y, font, (190,200,215,255))
    draw.text((x-1,y-1), word, fill=(240,245,255,180), font=font, anchor="lt")
    return img, draw

def paint_neon_glow(overlay, draw, word, x, y, font, spoken, is_hl, cap_t, word_start):
    """Cyan/purple neon. Highlights = hot pink. No stroke."""
    img = overlay
    if not spoken:
        img = add_glow(img, word, x, y, font, (100,0,150), radius=5, alpha=60)
        draw = ImageDraw.Draw(img)
        draw_text_clean(draw, word, x, y, font, (140,80,200,140))
        return img, draw

    if is_hl:
        # Hot pink neon
        img = add_glow(img, word, x, y, font, (255,20,147), radius=18, alpha=180)
        img = add_glow(img, word, x, y, font, (255,100,200), radius=8, alpha=140)
        draw = ImageDraw.Draw(img)
        draw_text_clean(draw, word, x, y, font, (255,180,230,255))
    else:
        # Cyan neon
        img = add_glow(img, word, x, y, font, (0,255,255), radius=14, alpha=140)
        img = add_glow(img, word, x, y, font, (100,220,255), radius=6, alpha=100)
        draw = ImageDraw.Draw(img)
        draw_text_clean(draw, word, x, y, font, (200,245,255,255))
    return img, draw

def paint_cinematic_drop(overlay, draw, word, x, y, font, spoken, is_hl, cap_t, word_start):
    """Words fade + drop in from ~20px above. Smooth settle."""
    img = overlay
    age = cap_t - word_start if spoken else -1

    if not spoken:
        draw_text_clean(draw, word, x, y, font, (180,180,180,80))
        return img, draw

    # Drop: starts 20px above, settles in 0.15s
    drop_offset = int(20 * math.exp(-age * 25)) if age < 0.3 else 0
    fade_alpha  = min(255, int(255 * age / 0.12))
    yd = y - drop_offset

    color = (255,215,0,fade_alpha) if is_hl else (255,255,255,fade_alpha)
    glow_col = (255,180,0) if is_hl else (200,200,255)

    img = add_glow(img, word, x, yd, font, glow_col,
                   radius=12 if is_hl else 7,
                   alpha=min(160, int(160*age/0.15)))
    draw = ImageDraw.Draw(img)
    draw.text((x+2, yd+2), word, fill=(0,0,0,int(fade_alpha*0.5)),
              font=font, anchor="lt")
    draw_text_clean(draw, word, x, yd, font, color)
    return img, draw

ANIM_PAINTERS = {
    "Karaoke Gold":     paint_karaoke_gold,
    "Typewriter":       paint_typewriter,
    "Word Slam":        paint_word_slam,
    "Glitch Chrome":    paint_glitch_chrome,
    "Neon Glow":        paint_neon_glow,
    "Cinematic Drop":   paint_cinematic_drop,
}

# ── ZOOM BLUR ──────────────────────────────────────────────────────────────────
def apply_zoom_blur(frame, strength=0.025):
    if strength <= 0:
        return frame
    h, w = frame.shape[:2]
    result = frame.astype(float)
    steps = 5
    for i in range(1, steps+1):
        scale = 1.0 + strength * i / steps
        nh, nw = int(h/scale), int(w/scale)
        dy, dx = (h-nh)//2, (w-nw)//2
        zoomed = cv2.resize(frame[dy:dy+nh, dx:dx+nw], (w, h))
        alpha  = (steps-i)/steps * 0.35
        result = result*(1-alpha) + zoomed.astype(float)*alpha
    return np.clip(result,0,255).astype(np.uint8)

# ── MAIN PAINTER ───────────────────────────────────────────────────────────────
def paint_frame(frame_rgb, captions, t, highlight_words,
                fs_normal, fs_impact, zoom_str, y_pct, style_key):
    h, w = frame_rgb.shape[:2]

    active = next((c for c in captions
                   if c["start"]-0.15 <= t <= c["end"]+0.05), None)
    if active is None:
        return frame_rgb

    words_in_cap = active["words"]
    hl_set = {hw for hw in highlight_words}

    is_impact = any(
        t >= wd["start"] and wd["word"].strip("!,.") in hl_set
        for wd in words_in_cap
    )
    if is_impact and zoom_str > 0:
        frame_rgb = apply_zoom_blur(frame_rgb, zoom_str)

    pil     = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w,h), (0,0,0,0))
    draw    = ImageDraw.Draw(overlay)

    painter = ANIM_PAINTERS.get(style_key, paint_karaoke_gold)

    n   = len(words_in_cap)
    mid = n//2 if n > 3 else n
    lines    = [words_in_cap[:mid]] if mid==n else [words_in_cap[:mid], words_in_cap[mid:]]
    base_y   = int(h * y_pct / 100)
    fn       = get_font(max(16, int(fs_normal * h / 1920)))
    fi       = get_font(max(24, int(fs_impact * h / 1920)))
    lh       = int(fi.size * 1.45)

    for li, line in enumerate(lines):
        y = base_y + li * lh
        word_fonts = [fi if (t >= wd["start"] and wd["word"].strip("!,.") in hl_set)
                      else fn for wd in line]
        xs = layout_line(line, word_fonts, w, space=max(10, int(w*0.012)))

        for wi, wd in enumerate(line):
            spoken   = t >= wd["start"]
            is_hl    = spoken and wd["word"].strip("!,.") in hl_set
            cap_t    = t
            word_start = wd["start"]
            overlay, draw = painter(overlay, draw, wd["word"],
                                    xs[wi], y, word_fonts[wi],
                                    spoken, is_hl, cap_t, word_start)

    result = Image.alpha_composite(pil, overlay)
    return np.array(result.convert("RGB"))

# ── BEAUTY ─────────────────────────────────────────────────────────────────────
def apply_smoothing(frame):
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(cv2.bilateralFilter(bgr,9,75,75), cv2.COLOR_BGR2RGB)

def apply_zoom_anim(t, get_frame):
    frame = get_frame(t)
    h,w   = frame.shape[:2]
    zoom  = 1.05 + 0.05*np.sin(2*np.pi*t/5)
    nh,nw = int(h/zoom),int(w/zoom)
    dy,dx = (h-nh)//2,(w-nw)//2
    return cv2.resize(frame[dy:dy+nh, dx:dx+nw], (w,h))

# ── AUDIO EXTRACTION ───────────────────────────────────────────────────────────
def extract_audio(video_path, out_dir):
    audio_path = Path(out_dir) / "audio.mp3"
    try:
        clip = VideoFileClip(str(video_path))
        if clip.audio:
            clip.audio.write_audiofile(str(audio_path), logger=None)
            return str(audio_path)
    except Exception as e:
        st.warning(f"Audio extraction failed: {e}")
    return None

# ── MAIN ───────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload Raw Sports Video", type=["mp4"])

if uploaded and api_key:
    tmp_dir = Path(tempfile.mkdtemp())
    video_path = tmp_dir / "input.mp4"
    video_path.write_bytes(uploaded.read())
    st.session_state['video_path'] = str(video_path)

    if st.button("Step 1: Transcribe & Detect Captions"):
        with st.spinner("Extracting audio..."):
            audio_path = extract_audio(video_path, tmp_dir)
            st.session_state['audio_path'] = audio_path

        with st.spinner("Transcribing with large-v3 (first run downloads model ~3GB)..."):
            result = transcribe(
                str(video_path),
                language="te",
                word_timestamps=True,
                path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
                condition_on_previous_text=False,
                temperature=0.0,
                no_speech_threshold=0.6,
                logprob_threshold=-1.0,
            )

        words    = extract_words(result)
        captions = group_captions(words, size=words_per_cap)
        st.session_state['words']    = words
        st.session_state['captions'] = captions
        st.success(f"Detected {len(words)} words → {len(captions)} caption groups")

        with st.spinner("Detecting highlights..."):
            highlights = get_highlights(words, api_key)
        st.session_state['highlight_words'] = list(highlights)

# ── CAPTION EDITOR ─────────────────────────────────────────────────────────────
if st.session_state['captions']:
    st.markdown("---")
    st.subheader("Caption Editor")

    # ── AUDIO PLAYER with timestamp info ──────────────────────────────────────
    if st.session_state.get('audio_path') and Path(st.session_state['audio_path']).exists():
        st.markdown("**Audio Reference** — play and seek to verify each caption")
        with open(st.session_state['audio_path'], 'rb') as f:
            st.audio(f.read(), format='audio/mp3')
        st.caption("Tip: each caption row shows its start time — seek the player to that second to hear what was said.")
    else:
        st.info("Audio player unavailable — using video as reference.")
        if st.session_state.get('video_path') and Path(st.session_state['video_path']).exists():
            with open(st.session_state['video_path'],'rb') as f:
                st.video(f.read())

    st.markdown("**Edit any caption below — fix text or timing, then click Render**")

    rows = []
    for i, cap in enumerate(st.session_state['captions']):
        rows.append({
            "Start (s)": cap["start"],
            "End (s)":   cap["end"],
            "Caption Text": " ".join(w["word"] for w in cap["words"]),
            "Highlight?": any(
                w["word"].strip("!,.") in set(st.session_state.get('highlight_words',[]))
                for w in cap["words"]
            ),
        })

    df = pd.DataFrame(rows)
    edited = st.data_editor(
        df,
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "Start (s)":    st.column_config.NumberColumn(format="%.2f", min_value=0.0),
            "End (s)":      st.column_config.NumberColumn(format="%.2f", min_value=0.0),
            "Caption Text": st.column_config.TextColumn(),
            "Highlight?":   st.column_config.CheckboxColumn(),
        }
    )

    st.caption(f"Animation style: **{anim_key}** | Zoom blur: {zoom_strength} | Y position: {caption_y_pct}%")

    if st.button("Step 2: Render Final Video"):
        # Rebuild captions + highlights from editor
        final_captions  = []
        manual_highlights = set(st.session_state.get('highlight_words',[]))

        for _, row in edited.iterrows():
            text_words = str(row["Caption Text"]).upper().split()
            s = float(row["Start (s)"])
            e = float(row["End (s)"])
            step = (e-s) / max(len(text_words),1)
            rebuilt = [{"word":w,
                        "start":round(s+i*step,3),
                        "end":round(s+(i+1)*step,3)}
                       for i,w in enumerate(text_words)]
            final_captions.append({"start":s,"end":e,"words":rebuilt})
            # If user ticked Highlight? manually, add all words to highlights
            if row.get("Highlight?", False):
                for w in text_words:
                    manual_highlights.add(w.strip("!,."))

        with tempfile.TemporaryDirectory() as tmp:
            src = st.session_state['video_path']
            dst = Path(tmp) / "input.mp4"
            shutil.copy(src, dst)

            st.write("Loading video...")
            video = VideoFileClip(str(dst))
            if smooth_val > 0:
                video = video.fl_image(apply_smoothing)

            target_w = video.h * (9/16)
            x1 = max(0, min(video.w-target_w, (video.w*0.5)-target_w/2))
            video_v   = video.crop(x1=x1, width=target_w).resize(height=1920)
            base_video = video_v.fl(lambda gf,t: apply_zoom_anim(t,gf))

            st.write(f"Burning captions — style: {anim_key}...")

            _caps = final_captions
            _hl   = manual_highlights
            _fsn  = font_size_normal
            _fsi  = font_size_impact
            _zs   = zoom_strength
            _yp   = caption_y_pct
            _sk   = anim_key

            def add_captions(frame, t):
                return paint_frame(frame, _caps, t, _hl, _fsn, _fsi, _zs, _yp, _sk)

            final_vid = base_video.fl(lambda gf,t: add_captions(gf(t),t))
            out_path  = Path(tmp) / "HarshMan_V16.2.mp4"

            final_vid.write_videofile(
                str(out_path), fps=24, codec="libx264",
                audio_codec="aac", threads=8, preset="medium",
            )

            # ── MIX SFX INTO AUDIO ──────────────────────────────────────────
            if sfx_enabled:
                st.write("Mixing sound effects...")
                try:
                    sfx_dir   = Path(tmp) / "sfx"
                    sfx_paths = build_all_sfx(sfx_dir)

                    # Build event list from final_captions + highlights
                    sfx_events = []
                    prev_end = -1.0
                    for cap in final_captions:
                        # Whoosh on each new caption
                        sfx_events.append((cap["start"], "whoosh"))
                        # Tick on each word
                        for wd in cap["words"]:
                            sfx_events.append((wd["start"], "tick"))
                        # Impact + cheer on highlight words
                        for wd in cap["words"]:
                            if wd["word"].strip("!,.") in _hl:
                                sfx_events.append((wd["start"], "impact"))
                                sfx_events.append((wd["start"] + 0.05, "cheer"))

                    # Read rendered video audio
                    import subprocess
                    raw_audio = Path(tmp) / "raw_audio.wav"
                    subprocess.run([
                        "ffmpeg","-y","-i", str(out_path),
                        "-vn","-acodec","pcm_s16le",
                        "-ar","44100","-ac","2", str(raw_audio)
                    ], capture_output=True)

                    sr_orig, audio_data = wavfile.read(str(raw_audio))

                    mixed = mix_sfx_into_audio(
                        audio_data, sr_orig,
                        sfx_paths, sfx_events,
                        sfx_volumes={
                            "whoosh": sfx_whoosh,
                            "impact": sfx_impact,
                            "cheer":  sfx_cheer,
                            "tick":   sfx_tick,
                        }
                    )

                    # Save mixed audio
                    mixed_audio_path = Path(tmp) / "mixed_audio.wav"
                    wavfile.write(str(mixed_audio_path), sr_orig, mixed)

                    # Merge back into video
                    final_with_sfx = Path(tmp) / "HarshMan_V16.2_sfx.mp4"
                    subprocess.run([
                        "ffmpeg","-y",
                        "-i", str(out_path),
                        "-i", str(mixed_audio_path),
                        "-c:v","copy","-c:a","aac",
                        "-map","0:v:0","-map","1:a:0",
                        str(final_with_sfx)
                    ], capture_output=True)

                    if final_with_sfx.exists() and final_with_sfx.stat().st_size > 100000:
                        out_path = final_with_sfx
                        st.success("SFX mixed in!")
                    else:
                        st.warning("SFX mixing failed — using video without SFX.")

                except Exception as e:
                    st.warning(f"SFX error (non-fatal): {e}")

            st.success("V16.2 Ready!")
            st.video(str(out_path))
            st.download_button("Download V16.2",
                               open(out_path,"rb"),
                               file_name="HarshMan_V16.2.mp4")