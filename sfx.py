import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, resample
from pathlib import Path

SR = 44100

def normalize(sig, peak=0.85):
    m = np.max(np.abs(sig))
    return sig / m * peak if m > 0 else sig

def fade(sig, fade_in=0.005, fade_out=0.03):
    fi = int(SR * fade_in)
    fo = int(SR * fade_out)
    sig[:fi]  *= np.linspace(0, 1, fi)
    sig[-fo:] *= np.linspace(1, 0, fo)
    return sig

def butterworth(sig, cutoff, btype='low', order=4):
    sos = butter(order, cutoff/(SR/2), btype=btype, output='sos')
    return sosfilt(sos, sig)

def save_wav(sig, path):
    sig16 = (normalize(sig) * 32767).astype(np.int16)
    wavfile.write(str(path), SR, sig16)

def make_whoosh(duration=0.25):
    t = np.linspace(0, duration, int(SR * duration))
    freq_env = np.exp(np.linspace(np.log(200), np.log(2200), len(t)))
    phase = np.cumsum(freq_env / SR * 2 * np.pi)
    tone = np.sin(phase) * 0.5
    noise = np.random.randn(len(t)) * 0.4
    noise = butterworth(noise, 3000, 'low')
    noise = butterworth(noise, 300, 'high')
    env = np.exp(-t * 12) * (1 - np.exp(-t * 60))
    sig = (tone + noise) * env
    return fade(sig, 0.002, 0.05)

def make_impact(duration=0.35):
    t = np.linspace(0, duration, int(SR * duration))
    freq_env = np.exp(np.linspace(np.log(80), np.log(38), len(t)))
    phase = np.cumsum(freq_env / SR * 2 * np.pi)
    thud = np.sin(phase) * np.exp(-t * 18) * 0.9
    crack = np.random.randn(len(t))
    crack = butterworth(crack, 8000, 'high')
    crack *= np.exp(-t * 40) * 0.5
    mid = np.sin(2*np.pi*180*t) * np.exp(-t*25) * 0.6
    return fade(thud + crack + mid, 0.001, 0.06)

def make_cheer(duration=1.2):
    t = np.linspace(0, duration, int(SR * duration))
    sig = np.zeros(len(t))
    for lo, hi, amp in [(300,800,0.6),(800,1800,0.4),(1800,4000,0.2),(80,300,0.3)]:
        layer = np.random.randn(len(t))
        layer = butterworth(layer, hi, 'low')
        layer = butterworth(layer, lo, 'high')
        sig += layer * amp
    rise = np.clip(t / 0.3, 0, 1)
    decay = np.clip((duration - t) / 0.5, 0, 1)
    sig *= (rise * decay) ** 0.5
    return fade(sig, 0.05, 0.12)

def make_tick(duration=0.06):
    t = np.linspace(0, duration, int(SR * duration))
    tone = np.sin(2*np.pi*1200*t)
    click = np.random.randn(len(t))
    click = butterworth(click, 5000, 'low')
    click = butterworth(click, 800, 'high')
    env = np.exp(-t * 120)
    return fade((tone * 0.3 + click * 0.7) * env, 0.001, 0.015)

def build_all_sfx(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sfx = {"whoosh":make_whoosh(),"impact":make_impact(),
           "cheer":make_cheer(),"tick":make_tick()}
    paths = {}
    for name, sig in sfx.items():
        p = out_dir / f"{name}.wav"
        save_wav(sig, p)
        paths[name] = str(p)
    return paths

def mix_sfx_into_audio(original_audio_array, original_sr,
                       sfx_paths, sfx_events, sfx_volumes=None):
    if sfx_volumes is None:
        sfx_volumes = {"whoosh":0.45,"impact":0.70,"cheer":0.55,"tick":0.25}
    sfx_arrays = {}
    for name, path in sfx_paths.items():
        sr_sfx, data = wavfile.read(path)
        data = data.astype(float) / 32767.0
        if sr_sfx != original_sr:
            n_new = int(len(data) * original_sr / sr_sfx)
            data = resample(data, n_new)
        sfx_arrays[name] = data
    audio = original_audio_array.astype(float) / 32767.0
    stereo = audio.ndim == 2
    for (t_sec, sfx_name) in sfx_events:
        if sfx_name not in sfx_arrays:
            continue
        sfx_data = sfx_arrays[sfx_name] * sfx_volumes.get(sfx_name, 0.5)
        start = int(t_sec * original_sr)
        end = min(len(audio), start + len(sfx_data))
        sfx_slice = sfx_data[:end-start]
        if stereo:
            audio[start:end, 0] += sfx_slice
            audio[start:end, 1] += sfx_slice
        else:
            audio[start:end] += sfx_slice
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)
