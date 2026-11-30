"""Prediction stabilizer and word composer for real-time ASL webcam inference.

Follows Section 4 and Section 6.1 of the proposal:
- A prediction is committed only when the same class persists for N consecutive
  frames with confidence >= tau.
- The `nothing` class (no hand) acts as a separator so identical letters can be
  typed consecutively (e.g., H-E-L-[nothing]-L-O -> HELLO).
- `space` appends a space; `del` removes the last character.
"""

from dataclasses import dataclass
from typing import Optional

from .config import DEL_CLASS, NOTHING_CLASS, SPACE_CLASS


@dataclass
class StabilizerState:
    raw_label: str
    raw_confidence: float
    candidate_label: Optional[str]
    streak: int
    required_frames: int
    progress: float
    committed_event: Optional[str]
    text: str


class PredictionStabilizer:
    """Consecutive-frame stabilizer and word builder."""

    def __init__(
        self,
        required_frames: int = 8,
        confidence_threshold: float = 0.75,
        max_text_length: int = 200,
    ) -> None:
        self.required_frames = max(1, int(required_frames))
        self.confidence_threshold = float(confidence_threshold)
        self.max_text_length = max_text_length
        self.reset()

    def reset(self) -> None:
        self.text: str = ""
        self._candidate: Optional[str] = None
        self._streak: int = 0
        self._last_committed: Optional[str] = None

    def clear_text(self) -> None:
        self.text = ""
        self._last_committed = None

    def backspace(self) -> None:
        if self.text:
            self.text = self.text[:-1]

    def add_space(self) -> None:
        if len(self.text) < self.max_text_length:
            self.text += " "

    def update(self, label: str, confidence: float) -> StabilizerState:
        """Process one frame's prediction and update the composed text."""
        committed_event: Optional[str] = None

        if confidence < self.confidence_threshold:
            # Below threshold: do not advance streak, gently reset candidate
            self._candidate = None
            self._streak = 0
            return StabilizerState(
                raw_label=label,
                raw_confidence=confidence,
                candidate_label=None,
                streak=0,
                required_frames=self.required_frames,
                progress=0.0,
                committed_event=None,
                text=self.text,
            )

        if label == self._candidate:
            self._streak += 1
        else:
            self._candidate = label
            self._streak = 1

        progress = min(1.0, self._streak / self.required_frames)

        if self._streak >= self.required_frames:
            if label == NOTHING_CLASS:
                # `nothing` unlocks repeating the same letter consecutively
                if self._last_committed is not None:
                    self._last_committed = None
                    committed_event = NOTHING_CLASS
            elif label != self._last_committed:
                if label == SPACE_CLASS:
                    if len(self.text) < self.max_text_length:
                        self.text += " "
                        committed_event = SPACE_CLASS
                elif label == DEL_CLASS:
                    if self.text:
                        self.text = self.text[:-1]
                        committed_event = DEL_CLASS
                else:
                    if len(self.text) < self.max_text_length:
                        self.text += label
                        committed_event = label
                self._last_committed = label

        return StabilizerState(
            raw_label=label,
            raw_confidence=confidence,
            candidate_label=self._candidate,
            streak=min(self._streak, self.required_frames),
            required_frames=self.required_frames,
            progress=progress,
            committed_event=committed_event,
            text=self.text,
        )
