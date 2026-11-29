#!/usr/bin/env python3
"""Generate classification test fixtures.

Synthesizes short tone-per-channel PCM files (channel N carries a distinct
frequency so bed routing is audibly and measurably verifiable), then uses
`afconvert` to produce CAF variants carrying explicit Core Audio channel
layout tags. Untagged WAV variants exercise the channel-count fallback paths
of SAKSpatialAudioClassifier.

`stereo.mp3` is `stereo.wav` encoded with ffmpeg's libmp3lame: the one
compressed format here that AVFoundation decodes by itself, and the only MP3.
It is skipped, with a warning, when ffmpeg is missing.

`tagged_stereo.opus`, `.mp3` and `.m4a` are `stereo.wav` (the MP3 and M4A
its first second) carrying tags and a small cover image, for the metadata
tests: Vorbis comments, ID3v2 and iTunes atoms. They too need ffmpeg.

Run from this directory:  python3 Scripts/generate_fixtures.py
Requires macOS (afconvert, afinfo); the MP3 additionally needs ffmpeg.
"""

import base64
import math
import os
import shutil
import struct
import subprocess
import sys
import wave
import zlib

SAMPLE_RATE = 48000
DURATION_SECONDS = 2.0
AMPLITUDE = 0.25
BASE_FREQUENCY_HZ = 220.0  # channel n plays 220 * 2^(n/12)

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (basename, channel count, afconvert layout tag or None for untagged WAV,
#  fragment expected in afinfo's human-readable "Channel layout:" line)
FIXTURES = [
    ("mono", 1, None, None),
    ("stereo", 2, None, None),
    ("untagged_4ch", 4, None, None),  # must classify as FOA (square-count heuristic)
    ("untagged_6ch", 6, None, None),
    ("untagged_8ch", 8, None, None),
    ("quad_tagged", 4, "Quadraphonic", "Quadraphonic"),
    ("51_tagged", 6, "MPEG_5_1_A", "5.1"),
    ("71_tagged", 8, "MPEG_7_1_C", "7.1"),
    ("octo_tagged", 8, "Octagonal", "Octagonal"),
    ("714_atmos_tagged", 12, "Atmos_7_1_4", "7.1.4"),
    ("512_atmos_tagged", 8, "Atmos_5_1_2", "5.1.2"),
    ("514_atmos_tagged", 10, "Atmos_5_1_4", "5.1.4"),
    ("712_atmos_tagged", 10, "Atmos_7_1_2", "7.1.2"),
    ("916_atmos_tagged", 16, "Atmos_9_1_6", "9.1.6"),
]


def tone_for_channel(channel_index: int, frame_index: int) -> float:
    frequency = BASE_FREQUENCY_HZ * (2.0 ** (channel_index / 12.0))
    return AMPLITUDE * math.sin(2.0 * math.pi * frequency * frame_index / SAMPLE_RATE)


def write_wav(path: str, channel_count: int) -> None:
    frame_count = int(SAMPLE_RATE * DURATION_SECONDS)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(channel_count)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        frames = bytearray()
        for frame in range(frame_count):
            for channel in range(channel_count):
                sample = int(tone_for_channel(channel, frame) * 32767)
                frames += struct.pack("<h", sample)
        handle.writeframes(bytes(frames))


def verify_layout(path: str, expected_fragment: str) -> None:
    info = subprocess.run(
        ["afinfo", path], capture_output=True, text=True, check=True
    ).stdout
    layout_lines = [line for line in info.splitlines() if "Channel layout:" in line]
    if not any(expected_fragment in line for line in layout_lines):
        print(info)
        raise SystemExit(f"{path}: expected '{expected_fragment}' in afinfo channel layout")


def write_mp3(source_wav: str, path: str) -> bool:
    """Encodes `source_wav` as a constant-bitrate MP3 with no tags, so that
    the file is the same wherever it is made. False if ffmpeg is missing."""
    if shutil.which("ffmpeg") is None:
        print(f"skipped {path}: ffmpeg not found", file=sys.stderr)
        return False
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", source_wav,
         "-c:a", "libmp3lame", "-b:a", "96k", "-map_metadata", "-1",
         "-fflags", "+bitexact", "-id3v2_version", "0", "-write_xing", "0", path],
        check=True,
    )
    return True


COVER_SIZE = 16


def write_cover_png(path: str) -> bytes:
    """A 16x16 solid red PNG, built here rather than by an encoder so that its
    bytes are the same wherever it is made. Returns them."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    rows = b"".join(b"\x00" + b"\xff\x00\x00" * COVER_SIZE for _ in range(COVER_SIZE))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", COVER_SIZE, COVER_SIZE, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows, 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as handle:
        handle.write(png)
    return png


def flac_picture_block(png: bytes) -> str:
    """The base64 FLAC picture block that Vorbis comments carry cover art in
    (`METADATA_BLOCK_PICTURE`): ffmpeg will not attach a picture to Ogg Opus."""
    mime = b"image/png"
    block = (struct.pack(">I", 3)                      # front cover
             + struct.pack(">I", len(mime)) + mime
             + struct.pack(">I", 0)                    # no description
             + struct.pack(">IIII", COVER_SIZE, COVER_SIZE, 24, 0)
             + struct.pack(">I", len(png)) + png)
    return base64.b64encode(block).decode("ascii")


# Tags common to every tagged fixture: what File Info shows.
COMMON_TAGS = [
    ("title", "Tagged Tone"),
    ("artist", "Test Artist"),
    ("album", "Test Album"),
    ("genre", "Ambient"),
    ("date", "2021"),
]


def metadata_args(tags) -> list:
    args = []
    for key, value in tags:
        args += ["-metadata", f"{key}={value}"]
    return args


def ffmpeg(args: list) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + args, check=True)


def write_tagged_opus(source_wav: str, path: str, png: bytes) -> None:
    """`source_wav` as Ogg Opus with Vorbis comments: the common tags, track
    and disc with totals, and the fields the Vorbis parser treats specially
    (BPM, language, compilation, geo location), a key of the user's own, a
    value holding '=', and cover art."""
    tags = COMMON_TAGS + [
        ("tracknumber", "3/12"),
        ("discnumber", "1/2"),
        ("bpm", "120"),
        ("language", "eng"),
        ("compilation", "1"),
        ("geo_location", "51.5;-0.12"),
        ("custom key", "Custom Value"),
        ("comment", "a=b"),  # ffmpeg writes this as DESCRIPTION
        ("METADATA_BLOCK_PICTURE", flac_picture_block(png)),
    ]
    ffmpeg(["-i", source_wav, "-c:a", "libopus", "-b:a", "64k", "-map_metadata", "-1",
            "-fflags", "+bitexact"] + metadata_args(tags) + [path])


def write_tagged_avf(source_wav: str, path: str, cover: str, codec_args: list) -> None:
    """The first second of `source_wav`, tagged (ID3v2 or iTunes, as the
    container has it) and with cover art."""
    tags = COMMON_TAGS + [
        ("track", "3/12"),
        ("disc", "1/2"),
        # ffmpeg writes this as an ID3 TXXX frame (not USLT), and the MP4
        # muxer as ©lyr. No BPM: the MP3 would get a second TXXX, which
        # AVFFile cannot hold beside the first, and the MP4 none at all.
        ("lyrics", "La la la"),
    ]
    ffmpeg(["-t", "1", "-i", source_wav, "-i", cover, "-map", "0:a", "-map", "1:v"]
           + codec_args
           + ["-c:v", "copy", "-disposition:v", "attached_pic", "-map_metadata", "-1",
              "-fflags", "+bitexact"] + metadata_args(tags) + [path])


def write_tagged_fixtures(source_wav: str) -> list:
    """`tagged_stereo.{opus,mp3,m4a}`, for the metadata tests. Empty if
    ffmpeg is missing."""
    if shutil.which("ffmpeg") is None:
        print("skipped the tagged fixtures: ffmpeg not found", file=sys.stderr)
        return []
    cover = os.path.join(OUT_DIR, ".cover_scratch.png")
    png = write_cover_png(cover)
    written = []
    try:
        path = os.path.join(OUT_DIR, "tagged_stereo.opus")
        write_tagged_opus(source_wav, path, png)
        written.append(path)

        path = os.path.join(OUT_DIR, "tagged_stereo.mp3")
        write_tagged_avf(source_wav, path, cover,
                         ["-c:a", "libmp3lame", "-b:a", "96k",
                          "-id3v2_version", "3", "-write_xing", "0"])
        written.append(path)

        path = os.path.join(OUT_DIR, "tagged_stereo.m4a")
        write_tagged_avf(source_wav, path, cover, ["-c:a", "aac", "-b:a", "96k"])
        written.append(path)
    finally:
        os.remove(cover)
    return written


def main() -> None:
    generated = []
    for basename, channel_count, layout_tag, expected_fragment in FIXTURES:
        if layout_tag is None:
            path = os.path.join(OUT_DIR, f"{basename}.wav")
            write_wav(path, channel_count)
        else:
            scratch = os.path.join(OUT_DIR, f".{basename}_scratch.wav")
            write_wav(scratch, channel_count)
            path = os.path.join(OUT_DIR, f"{basename}.caf")
            subprocess.run(
                ["afconvert", "-f", "caff", "-d", "LEI16", "-l", layout_tag, scratch, path],
                check=True,
            )
            os.remove(scratch)
            verify_layout(path, expected_fragment)
        generated.append(os.path.basename(path))
        print(f"wrote {path}")

    mp3_path = os.path.join(OUT_DIR, "stereo.mp3")
    if write_mp3(os.path.join(OUT_DIR, "stereo.wav"), mp3_path):
        generated.append(os.path.basename(mp3_path))
        print(f"wrote {mp3_path}")

    for path in write_tagged_fixtures(os.path.join(OUT_DIR, "stereo.wav")):
        generated.append(os.path.basename(path))
        print(f"wrote {path}")

    print(f"\n{len(generated)} fixtures generated: {', '.join(generated)}")


if __name__ == "__main__":
    sys.exit(main())
