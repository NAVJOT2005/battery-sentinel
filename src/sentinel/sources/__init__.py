"""Frame sources: webcam, video file and image folder behind one interface.

Live and replay demos run the same code path. Every source yields ``Frame``
objects in RGB order, so the detector does not need to know where pixels came
from.
"""

from sentinel.sources.base import Frame, FrameSource, build_source
from sentinel.sources.folder import FolderSource
from sentinel.sources.video import VideoSource
from sentinel.sources.webcam import WebcamSource

__all__ = [
    "FolderSource",
    "Frame",
    "FrameSource",
    "VideoSource",
    "WebcamSource",
    "build_source",
]
