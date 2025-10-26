# File: app.py
# Streamlit Audio Redactor – v1..v4 per spec
# v1: nagrywanie i odtwarzanie glosu (audiorecorder + player)
# v2: transkrypcja (OpenAI Whisper-1)
# v3: edycja audio na podstawie fraz [[...]] zaznaczonych w transkrypcji
# v4: zapis/eksport audio (plik do pobrania)

from __future__ import annotations
import os
import io
import re
import json
from typing import List, Tuple

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pydub import AudioSegment

# zewnetrzny komponent do nagrywania (https://github.com/theevann/streamlit-audiorecorder)
from audiorecorder import audiorecorder

# -----------------------
# Konfiguracja aplikacji
# -----------------------
st.set_page_config(page_title="Audio Redactor – Whisper + Pydub", page_icon="🎙️", layout="wide")
st.title("🎙️ Audio Redactor – transkrypcja i wycinanie fraz")
st.caption("v1 nagrywanie · v2 transkrypcja · v3 edycja · v4 zapis")

# Klucz OpenAI
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", None)
client: OpenAI | None = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
if not OPENAI_API_KEY:
    st.warning("Brak OPENAI_API_KEY – dodaj w .env lub w Streamlit Secrets.")

# -----------------------
# Funkcje pomocnicze
# -----------------------

def transcribe_whisper(file_bytes: bytes, file_name: str = "audio.wav", language: str = "pl", verbose: bool = True) -> dict:
    """Transkrypcja przez Whisper-1. Zwraca dict z polami: text, segments (gdy verbose=True)."""
    if client is None:
        raise RuntimeError("Brak klienta OpenAI.")
    bio = io.BytesIO(file_bytes)
    bio.name = file_name
    kwargs = {"model": "whisper-1", "file": bio, "language": language}
    if verbose:
        kwargs["response_format"] = "verbose_json"  # zawiera segmenty z czasami
    resp = client.audio.transcriptions.create(**kwargs)
    # openai v1 zwraca Pydantic-like obiekt – serializujemy do dict
    if hasattr(resp, "model_dump"):
        data = resp.model_dump()
    else:
        data = json.loads(resp.json()) if hasattr(resp, "json") else dict(resp)
    return data


def extract_marked_phrases(text: str) -> List[str]:
    """Wyszukaj frazy zaznaczone [[...]] i zwroc w formie listy (lowercased, bez nawiasow)."""
    patt = re.compile(r"\[\[(.+?)\]\]")
    phrases = [m.group(1).strip().lower() for m in patt.finditer(text)]
    # usun duplikaty, zachowaj kolejnosc
    seen = set(); out = []
    for p in phrases:
        if p and p not in seen:
            seen.add(p); out.append(p)
    return out


def map_phrases_to_intervals(transcript_verbose: dict, phrases: List[str]) -> List[Tuple[int,int]]:
    """Na podstawie segmentow Whispera i fraz tworzy przyblizone przedzialy czasu (ms) do wyciecia.
    Metoda: dopasowujemy fraze w tekscie segmentu (lowercase); czas start/end dla tej frazy
    liczony proporcjonalnie do pozycji znakow w segmencie.
    Zwraca posortowane przedzialy [start_ms, end_ms]."""
    if not phrases:
        return []
    segs = transcript_verbose.get("segments") or []
    cut_intervals: List[Tuple[int,int]] = []
    for seg in segs:
        seg_text = (seg.get("text") or "").strip()
        if not seg_text:
            continue
        t0 = float(seg.get("start", 0.0))
        t1 = float(seg.get("end", 0.0))
        duration = max(0.0, t1 - t0)
        lower = seg_text.lower()
        if not lower or duration <= 0:
            continue
        for ph in phrases:
            start_idx = lower.find(ph)
            while start_idx != -1:
                end_idx = start_idx + len(ph)
                # proporcjonalne odwzorowanie indeksu znakow na czas
                if len(lower) > 0:
                    rel_start = start_idx / len(lower)
                    rel_end = end_idx / len(lower)
                else:
                    rel_start = 0.0; rel_end = 0.0
                cut_start = t0 + rel_start * duration
                cut_end = t0 + rel_end * duration
                cut_intervals.append((int(cut_start*1000), int(cut_end*1000)))
                # szukaj kolejnego wystapienia w tym samym segmencie
                next_pos = lower.find(ph, end_idx)
                if next_pos == -1:
                    break
                start_idx = next_pos
    # scal zachodzace na siebie przedzialy
    cut_intervals.sort()
    merged: List[Tuple[int,int]] = []
    for s,e in cut_intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s,e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return [(int(s), int(e)) for s,e in merged]


def cut_audio(original: AudioSegment, intervals_ms: List[Tuple[int,int]]) -> AudioSegment:
    """Wytnij wskazane przedzialy z audio i zwroc nowy AudioSegment."""
    if not intervals_ms:
        return original
    result = AudioSegment.silent(duration=0, frame_rate=original.frame_rate)
    cursor = 0
    for (s,e) in intervals_ms:
        s = max(0, s); e = max(0, e)
        if s > cursor:
            result += original[cursor:s]
        cursor = max(cursor, e)
    if cursor < len(original):
        result += original[cursor:]
    return result


def audiosegment_from_bytes(data: bytes, mime: str | None = None) -> AudioSegment:
    return AudioSegment.from_file(io.BytesIO(data))


def audiosegment_to_wav_bytes(seg: AudioSegment) -> bytes:
    buf = io.BytesIO()
    seg.export(buf, format="wav")
    return buf.getvalue()

# -----------------------
# UI – v1: nagrywanie / odtwarzanie
# -----------------------
left, right = st.columns(2)
with left:
    st.subheader("v1 · Nagrywanie / wczytywanie")
    st.write("Nagraj glos lub zaladuj plik (wav/mp3/m4a).")
    recorded: AudioSegment | None = None
    audio_rec = audiorecorder("🎙️ Start", "⏹️ Stop")
    if len(audio_rec) > 0:  # komponent zwraca AudioSegment
        st.success("Nagrano audio.")
        recorded = audio_rec
        st.audio(audiosegment_to_wav_bytes(recorded), format="audio/wav")

    uploaded = st.file_uploader("Lub wczytaj plik audio", type=["wav","mp3","m4a","ogg","flac"])    
    uploaded_segment: AudioSegment | None = None
    if uploaded is not None:
        try:
            data = uploaded.read()
            uploaded_segment = audiosegment_from_bytes(data, uploaded.type)
            st.info(f"Wczytano: {uploaded.name}")
            st.audio(audiosegment_to_wav_bytes(uploaded_segment), format="audio/wav")
        except Exception as e:
            st.error(f"Nie udalo sie odczytac audio: {e}")

with right:
    st.subheader("Ustawienia")
    lang = st.selectbox("Jezyk transkrypcji (Whisper)", ["pl","en","de","es"], index=0)
    st.caption("Domyslnie: polski (pl)")

# wybierz zrodlo audio do dalszej pracy
source_audio: AudioSegment | None = recorded or uploaded_segment

# -----------------------
# v2: Transkrypcja
# -----------------------
st.divider()
st.subheader("v2 · Transkrypcja")
col_t1, col_t2 = st.columns([1,2])
with col_t1:
    trans_btn = st.button("📝 Transkrybuj", disabled=(client is None or source_audio is None))
with col_t2:
    st.caption("Po transkrypcji zaznacz niechciane wyrazy/frazy w nawiasach [[ ... ]]")

if "transcript_verbose" not in st.session_state:
    st.session_state.transcript_verbose = None
if "transcript_text" not in st.session_state:
    st.session_state.transcript_text = ""

if trans_btn and source_audio is not None:
    with st.spinner("Transkrybuje (Whisper-1)..."):
        try:
            wav_bytes = audiosegment_to_wav_bytes(source_audio)
            data = transcribe_whisper(wav_bytes, file_name="audio.wav", language=lang, verbose=True)
            st.session_state.transcript_verbose = data
            st.session_state.transcript_text = data.get("text", "").strip()
        except Exception as e:
            st.error(f"Blad transkrypcji: {e}")

# edytowalne pole z mozliwoscia zaznaczania [[...]]
st.session_state.transcript_text = st.text_area(
    "Transkrypcja (edytuj – oznacz usuwane fragmenty jako [[fraza]]):",
    value=st.session_state.transcript_text,
    height=220,
)

# -----------------------
# v3: Edycja – wycinanie fraz
# -----------------------
st.divider()
st.subheader("v3 · Edycja audio na podstawie [[...]]")
cut_btn = st.button("✂️ Wytnij zaznaczone frazy", disabled=(source_audio is None or not st.session_state.transcript_text))

if "edited_audio" not in st.session_state:
    st.session_state.edited_audio = None
if "cut_intervals" not in st.session_state:
    st.session_state.cut_intervals = []

if cut_btn and source_audio is not None:
    phrases = extract_marked_phrases(st.session_state.transcript_text)
    if not phrases:
        st.warning("Nie wykryto fraz w [[...]]. Dodaj np. [[yyy]] albo [[to skasuj]].")
    elif st.session_state.transcript_verbose is None:
        st.warning("Brak danych segmentowych – wykonaj transkrypcje jeszcze raz.")
    else:
        intervals = map_phrases_to_intervals(st.session_state.transcript_verbose, phrases)
        st.session_state.cut_intervals = intervals
        edited = cut_audio(source_audio, intervals)
        st.session_state.edited_audio = edited
        st.success(f"Gotowe. Wyciecia: {len(intervals)} przedzial(y).")

# podglad efektu
if st.session_state.edited_audio is not None:
    st.write("**Podglad po edycji**:")
    st.audio(audiosegment_to_wav_bytes(st.session_state.edited_audio), format="audio/wav")
    # lista przedzialow
    if st.session_state.cut_intervals:
        with st.expander("Szczegoly wyciec (ms)"):
            st.json(st.session_state.cut_intervals)

# -----------------------
# v4: Zapis / eksport
# -----------------------
st.divider()
st.subheader("v4 · Zapis / eksport")
cols = st.columns(2)
with cols[0]:
    if source_audio is not None:
        st.download_button(
            "⬇️ Pobierz oryginal (WAV)",
            data=audiosegment_to_wav_bytes(source_audio),
            file_name="audio_original.wav",
            mime="audio/wav",
        )
with cols[1]:
    if st.session_state.edited_audio is not None:
        st.download_button(
            "⬇️ Pobierz po edycji (WAV)",
            data=audiosegment_to_wav_bytes(st.session_state.edited_audio),
            file_name="audio_edited.wav",
            mime="audio/wav",
        )

st.caption("Uwaga: mapowanie fraz [[...]] na czas opiera sie na segmentach Whisper (przyblizenie proporcjonalne do dlugosci tekstu w segmencie).")

# End of app.py

# -----------------------------
# File: requirements.txt
#
# streamlit>=1.36.0
# streamlit-audiorecorder==0.0.4
# openai>=1.40.0
# python-dotenv>=1.0.1
# pydub>=0.25.1
#
# -----------------------------
# File: packages.txt
#
# ffmpeg
#
# -----------------------------
# File: .env.example
#
# OPENAI_API_KEY=sk-REPLACE_ME
#
# -----------------------------
# File: .streamlit/secrets.toml (dodaj w Streamlit Cloud w UI – tutaj tylko przyklad)
#
# OPENAI_API_KEY = "sk-REPLACE_ME"
#
# -----------------------------
# File: README.md
#
# # Audio Redactor (Streamlit + Whisper + Pydub)
# 
# Aplikacja do nagrywania/wgrywania audio, transkrypcji (Whisper-1) i wycinania wskazanych fraz [[...]] z oryginalnego audio.
# 
# ## Funkcje
# - **v1**: nagrywanie (streamlit-audiorecorder) i odtwarzanie
# - **v2**: transkrypcja (OpenAI Whisper-1, response_format=verbose_json)
# - **v3**: edycja – zaznacz w transkrypcji frazy do usuniecia w nawiasach `[[ ... ]]`; aplikacja mapuje je na czasy segmentow i wycina z audio
# - **v4**: zapis – pobranie plikow WAV (oryginal i po edycji)
# 
# ## Uruchomienie lokalne
# ```bash
# python -m venv .venv && source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
# pip install -r requirements.txt
# cp .env.example .env  # wstaw swoj klucz
# streamlit run app.py
# ```
# 
# ## Wdrozenie (Streamlit Community Cloud)
# - Repozytorium na GitHub (app.py, requirements.txt, packages.txt, README.md, .env.example)
# - W **Settings → Secrets** dodaj `OPENAI_API_KEY`
# - Upewnij sie, ze jest plik `packages.txt` z `ffmpeg` (potrzebny pydub)
# 
# ## Uwaga o precyzji wyciec
# Whisper API zwraca segmenty z poczatkiem/koncem (s). Brak precyzyjnych znacznikow dla kazdego slowa, dlatego mapowanie pozycji tekstu w segmencie na czas jest **przyblizone** (proporcjonalne do dlugosci tekstu). Do prostej cenzury „yyy”, „eee”, krotkich fraz – dziala dobrze. Dla profesjonalnego montazu rozwarz narzedzia z alignerem (np. Montreal Forced Aligner) lub modele ASR z word timestamps.
