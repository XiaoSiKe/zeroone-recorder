"""macOS microphone authorization. Never start a stream before the decision."""
from __future__ import annotations

import sys

from PySide6.QtCore import QObject, Signal


class MicrophoneAccess(QObject):
    decided = Signal(bool)

    def request(self) -> None:
        if sys.platform != "darwin":
            self.decided.emit(True)
            return
        from AVFoundation import (
            AVCaptureDevice,
            AVMediaTypeAudio,
            AVAuthorizationStatusAuthorized,
            AVAuthorizationStatusNotDetermined,
        )

        status = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio)
        if status == AVAuthorizationStatusNotDetermined:
            # AVFoundation calls back from a non-GUI queue. Qt dispatches to the receiver.
            def completed(allowed: bool) -> None:
                # The native completion block must return void, not Signal.emit's bool.
                self.decided.emit(bool(allowed))

            AVCaptureDevice.requestAccessForMediaType_completionHandler_(AVMediaTypeAudio, completed)
        else:
            self.decided.emit(status == AVAuthorizationStatusAuthorized)
