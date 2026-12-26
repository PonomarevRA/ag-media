"""Shared filter settings for screen audio, recognition copies and voice isolation."""

# Raise quiet speech after cleaning, compress stronger phrases and leave room for AAC peaks.
VOICE_LEVEL = "acompressor=threshold=0.1:ratio=2:attack=8:release=160:makeup=3,alimiter=limit=0.84:level=false:latency=true"
# Recorded microphones can be tens of dB below full scale. Gate residual noise
# first, then raise and compress speech before the AAC encode.
MIC_LEVEL = (
    "agate=threshold=0.0009:range=0.025:ratio=2.8:attack=1:release=110:knee=2,"
    "acompressor=threshold=0.008:ratio=3.3:attack=8:release=120:makeup=20,"
    "alimiter=limit=0.78:level=false:latency=true"
)


def noise_filter(directory, level):
    """Use one noise reduction profile for the saved track and short recognition copies."""
    from voice_studio.audio.audio_processing import DENOISE_MODEL

    neural = DENOISE_MODEL.is_file()
    if neural:
        (directory / "denoise.rnnn").symlink_to(DENOISE_MODEL)
    if level < 3:
        if neural:
            mix = (0, 0.3, 0.6)[level]
            return f"arnndn=m=denoise.rnnn:mix={mix}"
        return f"afftdn=nr={level * 4}:nf=-36"

    # At 48 kHz RNNoise buffers 10 ms and afftdn buffers 25 ms. Flush their tails
    # before trimming the delay so a chunk boundary cannot swallow a final consonant.
    delay = 1200 + (480 if neural else 0)
    filters = [f"apad=pad_len={delay}", "highpass=f=80:p=1"]
    if neural:
        # RNNoise classifies quiet speech more reliably at a typical input level.
        # Keep some of the speech it misses and restore the gain before the gate.
        filters.extend(["volume=4", "arnndn=m=denoise.rnnn:mix=0.72", "volume=0.25",
                        "afftdn=nr=4:nf=-56:gs=5"])
    else:
        filters.append("afftdn=nr=16:nf=-36:gs=5")
    # Gentle expansion between words, with a low threshold for consonants.
    filters.extend([
        "agate=threshold=0.0015:range=0.5:ratio=1.6:attack=1:release=190:knee=4",
        f"atrim=start_sample={delay}", "asetpts=PTS-STARTPTS",
    ])
    return ",".join(filters)
