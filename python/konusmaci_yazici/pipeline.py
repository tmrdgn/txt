"""Söz parçası -> (konuşmacı, metin) -> dosya akışı."""
from __future__ import annotations

import queue
import threading

from .segmenter import Utterance
from .speakers import EmbeddingModel, SpeakerRegistry
from .transcriber import Transcriber
from .writer import TranscriptWriter


class Pipeline:
    def __init__(self, transcriber: Transcriber, embedder: EmbeddingModel,
                 registry: SpeakerRegistry, writer: TranscriptWriter,
                 on_line=print):
        self.transcriber = transcriber
        self.embedder = embedder
        self.registry = registry
        self.writer = writer
        self.on_line = on_line

    def handle(self, utt: Utterance) -> None:
        text = self.transcriber.transcribe(utt.audio)
        if not text:
            return
        emb = self.embedder.embed(utt.audio)
        speaker, sim = self.registry.identify(emb, duration=utt.duration)
        self.writer.write(speaker, text, utt.start, utt.end, sim)
        if self.on_line:
            self.on_line(f"[{self.writer._clock(utt.start)}] {speaker}: {text}")


class BackgroundPipeline:
    """Mikrofon kaydı kesilmesin diye işleme ayrı bir iş parçacığında yapılır."""

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.q: queue.Queue[Utterance | None] = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            utt = self.q.get()
            if utt is None:
                break
            try:
                self.pipeline.handle(utt)
            except Exception as e:  # tek bir parça yüzünden durma
                print(f"! Parça işlenemedi: {e}")

    def submit(self, utt: Utterance) -> None:
        self.q.put(utt)

    def close(self) -> None:
        self.q.put(None)
        self.thread.join()
