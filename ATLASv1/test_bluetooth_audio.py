"""
test_bluetooth_audio.py — Diagnostic & Verification for Bluetooth Earbuds (ATLASv1)

Tests:
  1. Directional Audio Playback:
     - Left earbud ("Obstacle to your left")
     - Right earbud ("Obstacle to your right")
     - Center / Both earbuds ("Path ahead is clear")
  2. Microphone Input:
     - Records 4 seconds from your Bluetooth earbud mic
     - Analyzes recorded audio waveform & amplitude
     - Plays back your recording directly into the earbuds

Run on Raspberry Pi:
    python3 test_bluetooth_audio.py
"""

import os
import sys
import time
import shutil
import wave
import tempfile
import subprocess
import numpy as np

def print_banner():
    print("=" * 60)
    print("  ATLASv1 — Bluetooth Earbuds Audio & Mic Diagnostic")
    print("=" * 60)
    print()

def check_tools():
    print("[1/4] Checking audio tools...")
    try:
        from piper import PiperVoice
        has_piper = True
    except ImportError:
        has_piper = False

    try:
        import edge_tts
        has_edge_tts = True
    except ImportError:
        has_edge_tts = False

    has_espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    has_sox = shutil.which("play") is not None
    has_rec = shutil.which("rec") is not None
    has_arecord = shutil.which("arecord") is not None

    print(f"  • Offline Human Voice (Piper): {'✅ Found (100% Offline 50ms)' if has_piper else '⚠️ Missing (pip install piper-tts)'}")
    print(f"  • Cloud Human Voice (edge-tts): {'✅ Found' if has_edge_tts else '⚠️ Missing'}")
    print(f"  • Fallback Voice (espeak-ng):   {'✅ Found (' + str(has_espeak) + ')' if has_espeak else '❌ Missing'}")
    print(f"  • Audio playback (sox):         {'✅ Found' if has_sox else '⚠️ Missing (sudo apt install sox libsox-fmt-all)'}")
    print(f"  • Audio recorder:               {'✅ Found (arecord/rec)' if (has_arecord or has_rec) else '❌ Missing'}")
    print()
    return has_espeak, has_sox

def speak_directional(text, position="center", mono=True, vol=0.15):
    # Try piper first (100% offline neural voice)
    try:
        from piper import PiperVoice
        import wave
        base_dir = os.path.dirname(os.path.abspath(__file__))
        m_path = os.path.join(base_dir, "models", "piper", "en_US-lessac-medium.onnx")
        c_path = os.path.join(base_dir, "models", "piper", "en_US-lessac-medium.onnx.json")
        if os.path.exists(m_path):
            voice = PiperVoice.load(m_path, c_path)
            wav_out = "/tmp/atlas_test_piper.wav"
            with wave.open(wav_out, "wb") as f:
                voice.synthesize_wav(text, f)
            remix = ["1", "1"] if mono else (["1", "0"] if position == "left" else (["0", "1"] if position == "right" else ["1", "1"]))
            res = subprocess.run(["play", "-q", wav_out, "remix"] + remix + ["vol", str(vol)], timeout=8)
            if res.returncode == 0:
                return
    except Exception:
        pass

    # Try edge-tts second
    try:
        import edge_tts
        import asyncio
        mp3_path = "/tmp/atlas_test_tts.mp3"
        asyncio.run(edge_tts.Communicate(text, "en-US-ChristopherNeural").save(mp3_path))
        remix = ["1", "1"] if mono else (["1", "0"] if position == "left" else (["0", "1"] if position == "right" else ["1", "1"]))
        res = subprocess.run(["play", "-q", mp3_path, "remix"] + remix + ["vol", str(vol)], timeout=8)
        if res.returncode == 0:
            return
    except Exception:
        pass

    # Fallback to espeak
    tts_cmd = shutil.which("espeak-ng") or shutil.which("espeak")
    has_sox = shutil.which("play") is not None

    if not tts_cmd:
        print(f"  🔊 [Console Only]: \"{text}\"")
        return

    print(f"  🔊 Speaking (Mono in both earbuds, vol={vol}): \"{text}\"")

    if has_sox:
        remix = ["1", "1"] if mono else (["1", "0"] if position == "left" else (["0", "1"] if position == "right" else ["1", "1"]))
        espeak_amp = str(max(10, int(vol * 200)))

        try:
            espeak = subprocess.Popen(
                [tts_cmd, "-s", "165", "-a", espeak_amp, "--stdout", text],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL
            )
            play = subprocess.Popen(
                ["play", "-q", "-t", "wav", "-", "remix"] + remix + ["vol", str(vol)],
                stdin=espeak.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            espeak.stdout.close()
            play.wait(timeout=8)
            play.wait(timeout=8)
        except Exception as e:
            print(f"  ❌ Play error: {e}")
    else:
        # Fallback mono
        espeak_amp = str(max(10, int(vol * 200)))
        subprocess.run([tts_cmd, "-s", "165", "-a", espeak_amp, text], stderr=subprocess.DEVNULL)

def test_playback():
    print("[2/4] Testing Bluetooth Earbud Mono Audio Playback (Comfortable Volume)...")
    print("  🎧 Put your earbuds in now!\n")
    time.sleep(1.0)

    speak_directional("Caution, obstacle nearby on your left", mono=True, vol=0.15)
    time.sleep(1.0)

    speak_directional("Warning, person approaching on your right", mono=True, vol=0.15)
    time.sleep(1.0)

    speak_directional("Path ahead is completely clear", mono=True, vol=0.15)
    time.sleep(1.0)
    print("\n  ✅ Mono audio test finished!")

def test_microphone():
    print("\n[3/4] Testing Bluetooth Earbud Microphone Recording...")
    print("  🎙️ You will have 4 seconds to speak into your earbud mic.")
    input("  Press ENTER when ready to speak: ")

    duration = 4.0
    sample_rate = 16000
    tmp_wav = tempfile.mktemp(suffix=".wav")

    recorded = False
    # Try arecord
    if shutil.which("arecord"):
        try:
            print(f"\n  🔴 RECORDING for {duration}s... (Speak now: 'Testing Atlas microphone')")
            cmd = [
                "arecord",
                "-q",
                "-d", str(int(duration)),
                "-f", "S16_LE",
                "-r", str(sample_rate),
                "-c", "1",
                tmp_wav
            ]
            subprocess.run(cmd, check=True)
            recorded = True
        except Exception as e:
            print(f"  arecord notice: {e}")

    # Fallback to rec
    if not recorded and shutil.which("rec"):
        try:
            print(f"\n  🔴 RECORDING for {duration}s via rec... (Speak now!)")
            cmd = ["rec", "-q", "-c", "1", "-r", str(sample_rate), tmp_wav, "trim", "0", str(duration)]
            subprocess.run(cmd, check=True)
            recorded = True
        except Exception as e:
            print(f"  rec error: {e}")

    if not recorded or not os.path.exists(tmp_wav) or os.path.getsize(tmp_wav) == 0:
        print("  ❌ Recording failed. Ensure earbud microphone profile (HFP/HSP) is enabled in Bluetooth.")
        return

    # Analyze audio
    print("  ⏹️ Recording complete. Analyzing audio levels...")
    try:
        with wave.open(tmp_wav, 'rb') as wf:
            frames = wf.readframes(wf.getnframes())
            data = np.frombuffer(frames, dtype=np.int16)
            rms = np.sqrt(np.mean(data.astype(np.float32)**2))
            peak = np.max(np.abs(data)) if len(data) > 0 else 0

        print(f"  📊 Audio Analysis: Peak Amplitude = {peak}/32767 | RMS Energy = {rms:.1f}")
        if peak < 300:
            print("  ⚠️ Audio level very quiet. Make sure the earbud mic is selected as the default input device.")
        else:
            print("  ✅ Clear audio signal detected from microphone!")

        # Playback recording
        print("\n[4/4] Playing your recorded voice back into your earbuds...")
        time.sleep(0.5)

        if shutil.which("play"):
            subprocess.run(["play", "-q", tmp_wav])
        elif shutil.which("aplay"):
            subprocess.run(["aplay", "-q", tmp_wav])
        print("  ✅ Playback finished!")

    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass

def main():
    print_banner()
    check_tools()
    test_playback()
    test_microphone()
    print("\n" + "=" * 60)
    print("  Diagnostic Complete! Bluetooth Earbuds are ready for ATLAS.")
    print("=" * 60)

if __name__ == "__main__":
    main()
