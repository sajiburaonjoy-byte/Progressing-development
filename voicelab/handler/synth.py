"""Deterministic synthetic mixtures, optional owner audio sources, and frozen splits."""
import hashlib
import json
import os
from functools import lru_cache
import numpy as np

SR = 16000
HOP = 256
SAMPLE_SECONDS = 8
SCENARIOS = (
    ("speech_only", .20), ("speech_music", .20), ("speech_noise", .12),
    ("effect_before_speech", .15), ("effect_inside_speech", .05),
    ("foreign_only", .18), ("pause", .10),
)
MEDIA = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac")


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12))


def _level(x, db):
    x = np.asarray(x, np.float32)
    return x * (10.0 ** (float(db) / 20.0))


def _fit(x, n, rng):
    x = np.asarray(x, np.float32).reshape(-1)
    if len(x) == 0:
        return np.zeros(n, np.float32)
    if len(x) >= n:
        start = int(rng.integers(0, len(x) - n + 1))
        return x[start:start+n].copy()
    reps = int(np.ceil(n / len(x)))
    y = np.tile(x, reps)[:n].copy()
    # Avoid a hard loop boundary when a short source has to be repeated.
    fade = min(int(.02 * SR), len(x) // 4)
    if fade > 1:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        y[fade:2*fade] = y[fade:2*fade] * ramp + y[:fade] * (1-ramp)
    return y


def _tone(rng, n, f, amp=.1):
    t = np.arange(n, dtype=np.float64) / SR
    phases = rng.uniform(0, 2*np.pi, 8)
    y = np.zeros(n, np.float64)
    for h, phase in enumerate(phases, 1):
        y += np.sin(2*np.pi*f*h*t + phase) * amp / (h ** 1.2)
    return y.astype(np.float32)


def procedural(kind, n, rng):
    """Generate a varied fallback source when an owner dataset is not present."""
    t = np.arange(n, dtype=np.float64) / SR
    if kind == "speech":
        f0 = rng.uniform(90, 160) if rng.random() < .65 else rng.uniform(160, 260)
        # Moving source-filter resonances and syllabic pauses.
        phase = 2*np.pi*np.cumsum(f0 * (1 + .035*np.sin(2*np.pi*.7*t))) / SR
        source = sum(np.sin(h*phase + rng.uniform(0, 2*np.pi))/h for h in range(1, 18))
        formants = np.zeros(n)
        for center, width, amp in ((rng.uniform(450,850),100,.25),
                                   (rng.uniform(900,1500),160,.18),
                                   (rng.uniform(1800,2800),240,.10)):
            formants += amp*np.sin(2*np.pi*center*t + rng.uniform(0,6)) * np.exp(-((np.sin(2*np.pi*center*t))/(width/center))**2)
        syllable = (np.sin(2*np.pi*rng.uniform(2.2,4.5)*t + rng.uniform(0,6)) > -.25).astype(float)
        syllable = np.convolve(syllable, np.ones(320)/320, mode="same")
        breath = rng.normal(0, .004, n)
        y = (source*.045 + formants*.06 + breath) * syllable
        return (y / max(_rms(y), 1e-8) * .12).astype(np.float32)
    if kind == "music":
        bpm = rng.uniform(75, 145)
        beat = .5 + .5*np.sin(2*np.pi*(bpm/60)*t)
        root = rng.choice([82.4, 98, 110, 130.8, 146.8, 164.8, 196])
        chord = sum(_tone(rng, n, root*ratio, .018) for ratio in (1, 1.25, 1.5, 2))
        return (chord * (.35 + .65*beat)).astype(np.float32)
    if kind == "noise":
        mode = rng.choice(["white", "pink", "brown", "hum"])
        if mode == "white": z = rng.normal(size=n)
        elif mode == "brown": z = np.cumsum(rng.normal(size=n)); z /= max(np.std(z), 1e-8)
        elif mode == "hum": z = sum(np.sin(2*np.pi*f*t) for f in (50,100,150,200)) + .2*rng.normal(size=n)
        else:
            white = rng.normal(size=n)
            spec = np.fft.rfft(white); freqs = np.fft.rfftfreq(n, 1/SR)
            z = np.fft.irfft(spec/np.sqrt(np.maximum(freqs, 1)), n=n)
        return (z / max(np.std(z), 1e-8) * .08).astype(np.float32)
    if kind == "effect":
        mode = rng.choice(["glide", "whoosh", "hit", "click"])
        if mode == "glide":
            f = np.linspace(rng.uniform(120,300), rng.uniform(700,1400), n)
            y = np.sin(2*np.pi*np.cumsum(f)/SR) * np.exp(-3*t/max(t[-1], 1e-3))
        elif mode == "whoosh":
            z = rng.normal(size=n); smooth = np.convolve(z, np.ones(25)/25, "same")
            y = (z-smooth) * np.sin(np.pi*np.minimum(t/max(t[-1],1e-3),1))
        elif mode == "hit":
            y = rng.normal(size=n) * np.exp(-t*rng.uniform(3,12))
        else:
            y = np.zeros(n); y[0:min(160,n)] = rng.normal(size=min(160,n)) * np.exp(-np.arange(min(160,n))/22)
        return (y / max(_rms(y), 1e-8) * .12).astype(np.float32)
    return np.zeros(n, np.float32)


@lru_cache(maxsize=64)
def _source_paths(data_root):
    result = {}
    roots = {
        "speech": [os.path.join(data_root, "voices"), os.path.join(data_root, "..", "audio")],
        "music": [os.path.join(data_root, "music")],
        "noise": [os.path.join(data_root, "noise")],
        "effect": [os.path.join(data_root, "effects")],
    }
    for kind, dirs in roots.items():
        paths = []
        for root in dirs:
            if os.path.isdir(root):
                for base, _, files in os.walk(root):
                    if kind == "speech" and os.path.exists(os.path.join(base, ".situation")):
                        continue          # recordings with music/effects are situations, not clean voice stems
                    paths.extend(os.path.join(base, f) for f in files if f.lower().endswith(MEDIA) and not f.endswith(".side.flac"))
        result[kind] = tuple(sorted(set(paths)))
    return result


@lru_cache(maxsize=24)
def _read_source(path):
    from .feats import load_pair
    mid, side = load_pair(path)
    mid = np.asarray(mid, np.float32).reshape(-1)
    return mid


def _source(kind, n, rng, data_root=None, assignments=None, role=None):
    paths = _source_paths(os.path.abspath(data_root))[kind] if data_root else ()
    if assignments is not None and role is not None:
        paths = tuple(p for p in paths if assignments.get(hashlib.md5(os.path.abspath(p).encode()).hexdigest()) == role)
    if paths:
        path = paths[int(rng.integers(0, len(paths)))]
        return _fit(_read_source(path), n, rng), path
    return procedural(kind, n, rng), None


def _stereoize(x, rng, width):
    x = np.asarray(x, np.float32)
    if width <= 1e-8:
        return x.copy(), None
    delay = int(rng.integers(0, max(1, int(.0005*SR))))
    decor = np.roll(x, delay) * rng.uniform(.97, 1.03)
    side = (decor - x) * float(width)
    return x, side.astype(np.float32)


def sample(index, seed=0, data_root=None, return_details=False, assignments=None, role=None):
    """Return deterministic 8 s mixture, multi-label frames, clean voice and foreign stem.

    If data_root is supplied, sources are sampled from voices/music/noise/effects;
    procedural generators remain the fallback for empty folders.
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(index)]))
    n = SAMPLE_SECONDS * SR
    names, probs = zip(*SCENARIOS)
    scenario = str(rng.choice(names, p=probs))
    speech = np.zeros(n, np.float32); music = speech.copy(); effect = speech.copy(); noise = speech.copy()
    source_map = {}
    if scenario in ("speech_only", "speech_music", "speech_noise", "effect_before_speech", "effect_inside_speech"):
        speech, source_map["speech"] = _source("speech", n, rng, data_root, assignments, role)
    if scenario == "speech_music": music, source_map["music"] = _source("music", n, rng, data_root, assignments, role)
    if scenario == "speech_noise": noise, source_map["noise"] = _source("noise", n, rng, data_root, assignments, role)
    if scenario in ("effect_before_speech", "effect_inside_speech", "foreign_only"):
        effect, source_map["effect"] = _source("effect", n, rng, data_root, assignments, role)
    if scenario == "foreign_only":
        foreign_kind = str(rng.choice(["music", "noise", "effect"]))
        if foreign_kind == "music": music, source_map["music"] = _source("music", n, rng, data_root, assignments, role)
        elif foreign_kind == "noise": noise, source_map["noise"] = _source("noise", n, rng, data_root, assignments, role)
    if scenario == "effect_before_speech":
        # Effect begins before speech and decays under the first spoken words.
        speech_start = int(rng.uniform(1.0, 3.5)*SR)
        speech[:speech_start] = 0
        fade_n = min(n-speech_start, int(rng.uniform(1.0,2.0)*SR))
        speech[speech_start:speech_start+fade_n] *= np.linspace(0,1,fade_n,dtype=np.float32)
        effect *= np.linspace(1,0,n,dtype=np.float32)
    elif scenario == "effect_inside_speech":
        start = int(rng.uniform(.5,4.5)*SR); dur = int(rng.uniform(.25,1.5)*SR)
        gate = np.zeros(n,np.float32); gate[start:min(n,start+dur)] = 1
        effect *= gate
    levels = {
        "speech": rng.uniform(-3,3),
        "music": rng.uniform(-5,20),
        "effect": rng.uniform(-15,6),
        "noise": rng.uniform(5,35),
    }
    speech = _level(speech, levels["speech"])
    if np.any(music): music = _level(music, 20*np.log10(max(_rms(speech),1e-8))-levels["music"]-20*np.log10(max(_rms(music),1e-8)))
    if np.any(noise): noise = _level(noise, 20*np.log10(max(_rms(speech),1e-8))-levels["noise"]-20*np.log10(max(_rms(noise),1e-8)))
    if np.any(effect): effect = _level(effect, 20*np.log10(max(_rms(speech),1e-8))+levels["effect"]-20*np.log10(max(_rms(effect),1e-8)))
    gain = rng.uniform(-12,6)
    speech, music, effect, noise = [_level(x,gain) for x in (speech,music,effect,noise)]
    mix = speech + music + effect + noise
    # 70% exact mono speech, 20% subtle side speech, 10% source without side.
    stereo_mode = rng.choice(["mono", "slight", "none"], p=[.70,.20,.10])
    side = None
    if stereo_mode == "slight":
        _, side = _stereoize(speech,rng,10**(-rng.uniform(25,45)/20))
    # Foreign sources can be mono or wide independently of speech.
    foreign = music + effect + noise
    if rng.random() < .75:
        _, foreign_side = _stereoize(foreign,rng,rng.uniform(.05,1.0))
        side = foreign_side if side is None else side + foreign_side
    if stereo_mode == "none": side = None
    if side is not None:
        side = np.asarray(side,np.float32)
        side *= 10**(rng.uniform(-1.5,1.5)/20)
        max_delay = int(.0003*SR)
        if max_delay: side = np.roll(side,int(rng.integers(-max_delay,max_delay+1)))
    mix = _level(mix, -20*np.log10(max(_rms(mix),1e-8)) + rng.uniform(-12,0))
    # Frame labels derive from the clean component stems, not the mixture.
    frames = n//HOP + 1
    targets = np.zeros((frames,4),np.float32)
    for j, stem in enumerate((speech,music,effect,noise)):
        padded = np.pad(stem,(0,max(0,frames*HOP-len(stem))))[:frames*HOP]
        power = np.mean(padded.reshape(-1,HOP)**2,axis=1)
        active = 10*np.log10(power+1e-12) > -50
        if j == 3 and levels["noise"] >= 25: active[:] = False
        targets[:,j] = active
    foreign = (music+effect+noise).astype(np.float32)
    details = {"scenario":scenario,"sources":source_map,"stereo_mode":str(stereo_mode),"levels_db":levels,"global_gain_db":gain,"side":side}
    out = (mix.astype(np.float32),targets,speech.astype(np.float32),foreign)
    return (*out,details) if return_details else out


def split_files(paths, state_path):
    """Freeze path-hash splits and ensure each multi-file class has validation data."""
    old = {}
    if os.path.exists(state_path):
        with open(state_path,encoding="utf-8") as f: old = json.load(f)
    original_keys = set(old)
    groups = {}
    for p in sorted(map(os.path.abspath,paths)):
        key = hashlib.md5(p.encode()).hexdigest()
        if key not in old: old[key] = "valid" if int(key[:8],16)%100 < 15 else "train"
        groups.setdefault(os.path.basename(os.path.dirname(p)),[]).append((key,p))
    # Existing assignments never move; when a class has >=2 files and none valid,
    # assign the lowest hash among newly added files to validation.
    for group in groups.values():
        if len(group) >= 2 and not any(old[k] == "valid" for k,_ in group):
            new = [(k,p) for k,p in group if k not in original_keys]
            if new:
                key,_ = min(new,key=lambda item:item[0])
                old[key] = "valid"
    os.makedirs(os.path.dirname(state_path) or ".",exist_ok=True)
    tmp = state_path + ".tmp"
    with open(tmp,"w",encoding="utf-8") as f: json.dump(old,f,indent=2,sort_keys=True)
    os.replace(tmp,state_path)
    return old


FEEDBACK_LABELS = {"speech": 0, "music": 1, "effect": 2, "noise": 3, "pause": None}


def _read_training_window(item, rng):
    """Load one owner-labelled region into an eight-second training window."""
    from .feats import load_pair
    path = os.path.abspath(os.path.expanduser(str(item["file"])))
    start = float(item["start"]); end = float(item["end"])
    label = str(item["label"]).lower()
    if label not in FEEDBACK_LABELS or start < 0 or end <= start:
        raise ValueError("invalid handler feedback entry")
    mid, side = load_pair(path)
    mid = np.asarray(mid, np.float32).reshape(-1)
    side = None if side is None else np.asarray(side, np.float32).reshape(-1)
    if side is not None and len(side) != len(mid):
        raise ValueError("feedback mid/side length mismatch")
    a = min(len(mid), int(start * SR)); b = min(len(mid), int(end * SR))
    if b <= a:
        raise ValueError("feedback region is outside the source file")
    region_n = b - a
    # Keep the labelled interval intact; place it at a deterministic random
    # offset when it fits, otherwise use the first eight seconds of the region.
    n = SAMPLE_SECONDS * SR
    if region_n <= n:
        offset = int(rng.integers(0, n-region_n+1))
        x = np.zeros(n, np.float32)
        # Copy the surrounding source window where available, then place the
        # exact labelled segment at its selected offset.
        src_left = max(0, a-offset)
        src_right = min(len(mid), src_left+n)
        dst_left = max(0, offset-(a-src_left))
        count = min(src_right-src_left, n-dst_left)
        if count > 0: x[dst_left:dst_left+count] = mid[src_left:src_left+count]
        q = None
        if side is not None:
            q = np.zeros(n, np.float32)
            if count > 0: q[dst_left:dst_left+count] = side[src_left:src_left+count]
        label_start = offset
        label_end = min(n, offset+region_n)
    else:
        crop = int(rng.integers(a, max(a+1, b-n+1))) if region_n > n else a
        x = mid[crop:crop+n].copy()
        q = None if side is None else side[crop:crop+n].copy()
        if len(x) < n:
            x = np.pad(x, (0,n-len(x)))
            if q is not None: q = np.pad(q,(0,n-len(q)))
        label_start, label_end = 0, min(n, region_n)
    frames = n // HOP + 1
    labels = np.zeros((frames,4),np.float32)
    weights = np.zeros((frames,4),np.float32)
    f0 = max(0, int(label_start // HOP)); f1 = min(frames, int(np.ceil(label_end/HOP))+1)
    weights[f0:f1,:] = 3.0
    cls = FEEDBACK_LABELS[label]
    if cls is not None: labels[f0:f1,cls] = 1.0
    details = {"scenario":"owner_feedback", "source":path, "label":label,
               "label_region_seconds":[label_start/SR,label_end/SR], "side":q}
    return x, labels, q, weights, details


def sample_training(index, seed=0, data_root=None, work_root="work", assignments=None, role="train"):
    """Return a deterministic synthetic, hard-negative, or owner-feedback window."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(index), 0xA17]))
    handler_root = os.path.join(work_root, "handler")
    feedback_path = os.path.join(handler_root, "feedback.json")
    hard_path = os.path.join(handler_root, "hard_negatives.json")

    feedback = []
    if os.path.isfile(feedback_path):
        with open(feedback_path, encoding="utf-8") as f: feedback = json.load(f)
        if not isinstance(feedback, list): raise ValueError("feedback.json must contain a list")
    hard = []
    if os.path.isfile(hard_path):
        with open(hard_path, encoding="utf-8") as f: hard = json.load(f)
        if not isinstance(hard, list): raise ValueError("hard_negatives.json must contain a list")
    draw = float(rng.random())
    if feedback and draw < .10:
        item = feedback[int(rng.integers(0,len(feedback)))]
        x, labels, side, weights, details = _read_training_window(item,rng)
        return x, labels, np.zeros_like(x), np.zeros_like(x), details, weights
    hard_low, hard_high = (0.10, 0.20) if feedback else (0.0, 0.10)
    if hard and hard_low <= draw < hard_high:
        item = hard[int(rng.integers(0,len(hard)))]
        item = dict(item); item["label"] = "speech"
        x, labels, side, weights, details = _read_training_window(item,rng)
        # A hard negative is explicitly a clean-speech example: all frames in
        # the reviewed region are speech and none are music/effect/noise.
        return x, labels, np.zeros_like(x), np.zeros_like(x), details, weights

    x, labels, clean, foreign, details = sample(index, seed, data_root, True, assignments, role)
    weights = np.ones_like(labels, dtype=np.float32)
    return x, labels, clean, foreign, details, weights
