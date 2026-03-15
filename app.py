import os
import warnings
import streamlit as st
from pathlib import Path
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from moviepy.editor import VideoFileClip, CompositeVideoClip, VideoClip, ImageClip
from mlx_whisper import transcribe
from indic_transliteration.sanscript import transliterate, TELUGU, ITRANS
from google import genai
import json

# --- 1. SYSTEM STABILITY ---
os.environ['PYTHONWARNINGS'] = 'ignore:resource_tracker'
warnings.filterwarnings("ignore", category=UserWarning, module='multiprocessing.resource_tracker')

st.set_page_config(page_title="HarshMan Sports V15.2 Opus Killer", layout="wide")
st.title("HarshMan Sports - Opus Killer V15.2")

# --- 2. CONFIGURATION ---
if 'gemini_api' not in st.session_state:
    st.session_state['gemini_api'] = ''

st.sidebar.header("API & Configuration")
api_key = st.sidebar.text_input("Gemini API Key", value=st.session_state['gemini_api'], type="password")
if api_key:
    st.session_state['gemini_api'] = api_key

smooth_val = st.sidebar.slider("Skin Smoothing Strength", 0, 10, 6)
words_per_caption = st.sidebar.slider("Words Per Caption", 2, 6, 4)

st.sidebar.markdown("---")
FONT_PATH = Path(__file__).parent / "Montserrat-ExtraBold.ttf"
if FONT_PATH.exists():
    st.sidebar.success("Montserrat ExtraBold loaded!")
else:
    st.sidebar.warning("Add Montserrat-ExtraBold.ttf next to app.py")

# --- 3. FONT LOADER ---
FALLBACK_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]
_font_cache = {}

def get_safe_font(size):
    if size in _font_cache:
        return _font_cache[size]
    for p in [str(FONT_PATH)] + FALLBACK_FONTS:
        if Path(p).exists():
            try:
                f = ImageFont.truetype(p, size)
                _font_cache[size] = f
                return f
            except:
                continue
    st.error("No font found! Add Montserrat-ExtraBold.ttf next to app.py.")
    st.stop()

def get_stroke_widths(font_size):
    return max(6, int(font_size * 0.43)), max(2, int(font_size * 0.04))

# --- 4. WORD POSITION CALCULATOR ---
def get_word_x_positions(words, font, canvas_w):
    space_w = max(font.getbbox(" ")[2], 18)
    word_widths = [font.getbbox(w["word"])[2] - font.getbbox(w["word"])[0] for w in words]
    total_w = sum(word_widths) + space_w * (len(words) - 1)
    x = max(20, (canvas_w - total_w) // 2)
    positions = []
    for ww in word_widths:
        positions.append(x)
        x += ww + space_w
    return positions, word_widths

# --- 5. CORE CAPTION PAINTER ---
# Paints captions directly onto a video frame (RGB numpy array).
# This avoids ALL MoviePy RGBA compositing issues entirely.
def paint_captions_on_frame(frame_rgb, captions, current_time, highlight_words):
    """
    Takes a video frame (H x W x 3 numpy array) and paints the correct
    caption for current_time directly onto it. Returns modified frame.
    """
    h, w = frame_rgb.shape[:2]
    font_size = max(32, int(h * 0.051))
    font = get_safe_font(font_size)
    outer_sw, inner_sw = get_stroke_widths(font_size)
    glow_sw = max(4, int(font_size * 0.18))
    shadow_offset = max(4, int(font_size * 0.10))
    line_height = int(font_size * 1.33)

    # Find which caption is active right now
    active = None
    for cap in captions:
        if cap["start"] - 0.15 <= current_time <= cap["end"] + 0.05:
            active = cap
            break
    if active is None:
        return frame_rgb

    words_in_cap = active["words"]
    n = len(words_in_cap)
    mid = n // 2 if n > 3 else n
    lines = [words_in_cap[:mid]] if mid == n else [words_in_cap[:mid], words_in_cap[mid:]]
    base_y = int(h * 0.77) if len(lines) == 2 else int(h * 0.80)

    # Convert frame to PIL RGBA for drawing
    pil_frame = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for line_i, line_words in enumerate(lines):
        y = base_y + line_i * line_height
        positions, _ = get_word_x_positions(line_words, font, w)
        offset = 0 if line_i == 0 else mid

        for wi, word_data in enumerate(line_words):
            global_wi = offset + wi
            word_text = word_data["word"]
            x = positions[wi]
            pos = (x, y)

            spoken = current_time >= word_data["start"]
            if spoken:
                is_hl = word_text.upper().strip("!,.") in {hw.upper() for hw in highlight_words}
                color = "#FF6B00" if is_hl else "#FFD700"
            else:
                color = "#FFFFFF"

            # Outer stroke
            draw.text(pos, word_text, fill="black", font=font, anchor="lt",
                      stroke_width=outer_sw, stroke_fill="black")
            # Shadow
            draw.text((x + shadow_offset, y + shadow_offset), word_text,
                      fill="#000000BB", font=font, anchor="lt")
            # Colored text
            draw.text(pos, word_text, fill=color, font=font, anchor="lt",
                      stroke_width=inner_sw, stroke_fill="black")

            # Glow for spoken words
            if spoken:
                glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                gd = ImageDraw.Draw(glow)
                gc = "#FF6B0033" if color == "#FF6B00" else "#FFD70033"
                gd.text(pos, word_text, fill=gc, font=font, anchor="lt",
                        stroke_width=glow_sw, stroke_fill=gc)
                glow = glow.filter(ImageFilter.GaussianBlur(6))
                overlay = Image.alpha_composite(overlay, glow)
                draw = ImageDraw.Draw(overlay)

    # Composite overlay onto frame
    result = Image.alpha_composite(pil_frame, overlay)
    return np.array(result.convert("RGB"))

# --- 6. WORD GROUPING ---
def group_words_to_captions(words, group_size=4):
    captions = []
    for i in range(0, len(words), group_size):
        chunk = words[i:i + group_size]
        if chunk:
            captions.append({
                "start": chunk[0]["start"],
                "end": chunk[-1]["end"],
                "words": chunk,
            })
    return captions

def extract_words_from_whisper(result):
    words = []

    # Try word-level timestamps first
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            text = w.get("word", "").strip()
            if not text:
                continue
            if any(ord(c) > 127 for c in text):
                text = transliterate(text, TELUGU, ITRANS)
            words.append({
                "word": text.upper(),
                "start": round(float(w["start"]), 3),
                "end": round(float(w["end"]), 3),
            })

    # Fallback: if word-level failed, split each segment into individual words
    # and distribute timestamps evenly across them
    if len(words) <= 1:
        st.warning("Word-level timestamps unavailable — using segment-level fallback.")
        words = []
        for seg in result.get("segments", []):
            raw_text = seg.get("text", "").strip()
            if not raw_text:
                continue
            if any(ord(c) > 127 for c in raw_text):
                raw_text = transliterate(raw_text, TELUGU, ITRANS)
            seg_words = [w for w in raw_text.upper().split() if w]
            if not seg_words:
                continue
            seg_start = round(seg["start"], 3)
            seg_end   = round(seg["end"], 3)
            duration  = seg_end - seg_start
            step      = duration / len(seg_words)
            for i, word in enumerate(seg_words):
                words.append({
                    "word": word,
                    "start": round(seg_start + i * step, 3),
                    "end":   round(seg_start + (i + 1) * step, 3),
                })

    return words

# --- 7. GEMINI HIGHLIGHT DETECTION ---
def get_highlight_words(words, api_key):
    try:
        client = genai.Client(api_key=api_key)
        word_list = [w["word"] for w in words]
        prompt = (
            "You are a cricket/sports commentary tagger.\n"
            "Given these words from sports commentary (already Romanized),\n"
            "return a JSON array of words to highlight in gold.\n"
            "Include: player names, SIX, WICKET, FOUR, CENTURY, GOAL, OUT, CATCH.\n"
            f"Words: {json.dumps(word_list)}\n"
            'Return ONLY a JSON array. Example: ["ROHIT", "SIX"]\n'
            "No explanation, no markdown."
        )
        response = client.models.generate_content(model="gemini-3-flash-preview", contents=prompt)
        raw = response.text.strip().replace("```json", "").replace("```", "").strip()
        # Filter out garbage (Gemini sometimes returns repeated chars)
        return set(
            str(h).upper() for h in json.loads(raw)
            if isinstance(h, str) and 1 < len(h) <= 20
        )
    except Exception as e:
        st.warning(f"Gemini failed: {e}. Continuing without highlights.")
        return set()

# --- 8. BEAUTY FILTERS ---
def apply_skin_smoothing(frame):
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(cv2.bilateralFilter(bgr, 9, 75, 75), cv2.COLOR_BGR2RGB)

def apply_smooth_zoom(t, get_frame):
    frame = get_frame(t)
    h, w = frame.shape[:2]
    zoom = 1.05 + 0.05 * np.sin(2 * np.pi * t / 5)
    nh, nw = int(h / zoom), int(w / zoom)
    dy, dx = (h - nh) // 2, (w - nw) // 2
    return cv2.resize(frame[dy:dy+nh, dx:dx+nw], (w, h))

# --- 9. MAIN PROCESSING ---
uploaded_file = st.file_uploader("Upload Raw Sports Video", type=["mp4"])

if uploaded_file and api_key and st.button("Render Opus-Killer Short"):
    with tempfile.TemporaryDirectory() as tmp:
        video_path = Path(tmp) / "input.mp4"
        video_path.write_bytes(uploaded_file.read())

        st.write("Loading video...")
        video = VideoFileClip(str(video_path))

        if smooth_val > 0:
            video = video.fl_image(apply_skin_smoothing)

        # 9:16 crop
        target_w = video.h * (9 / 16)
        x1 = max(0, min(video.w - target_w, (video.w * 0.5) - target_w / 2))
        video_v = video.crop(x1=x1, width=target_w).resize(height=1920)
        base_video = video_v.fl(lambda gf, t: apply_smooth_zoom(t, gf))

        st.write("Transcribing with word-level timestamps...")
        result = transcribe(
            str(video_path),
            language="te",
            word_timestamps=True,
            path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
            condition_on_previous_text=False,  # prevents hallucination loops
            temperature=0.0,                   # greedy decode = more accurate
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
        )
        words = extract_words_from_whisper(result)

        if not words:
            st.error("No words detected.")
            st.stop()

        st.write(f"Detected {len(words)} words")
        captions = group_words_to_captions(words, group_size=words_per_caption)
        st.write(f"Created {len(captions)} caption groups")

        st.write("Detecting highlights via Gemini...")
        highlight_words = get_highlight_words(words, api_key)
        if highlight_words:
            st.write(f"Highlights: {', '.join(list(highlight_words)[:10])}")

        # Burn captions directly onto every frame using fl_image
        # This is 100% reliable — no MoviePy RGBA compositing at all
        st.write("Burning captions onto frames...")

        def add_captions(frame, t):
            return paint_captions_on_frame(frame, captions, t, highlight_words)

        final = base_video.fl(lambda gf, t: add_captions(gf(t), t))

        st.write("Rendering final video...")
        out_path = Path(tmp) / "HarshMan_V15.2.mp4"
        final.write_videofile(
            str(out_path), fps=24, codec="libx264",
            audio_codec="aac", threads=8, preset="medium",
        )

        st.success("Done!")
        st.video(str(out_path))
        st.download_button(
            "Download", open(out_path, "rb"),
            file_name="HarshMan_V15.2.mp4",
        )