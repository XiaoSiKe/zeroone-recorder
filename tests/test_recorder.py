import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from audio_recorder import AudioRecorder, FileAudioRecorder, Microphone
from main import FloatingVoiceApp
from microphone_access import MicrophoneAccess
from ui_widgets import ExpandedPanelWidget


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.mic = Microphone()
        self.stt = AudioRecorder(self.mic)
        self.file = FileAudioRecorder(self.mic)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name, value in (
            ("sd.query_devices", {"index": 2, "default_samplerate": 48000}),
            ("_find_ffmpeg", None),
        ):
            mock = patch("audio_recorder." + name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)
        stream = patch("audio_recorder.sd.InputStream")
        self.stream = stream.start()
        self.addCleanup(stream.stop)
        self.addCleanup(self.stt.stop)
        self.addCleanup(self.file.stop)

    def feed(self, level):
        callback = self.stream.call_args.kwargs["callback"]
        callback(np.full((2400, 1), level, dtype=np.float32), 2400, None, None)

    def test_shared_native_input_and_independent_stop(self):
        self.stt.start()
        path = self.file.start(Path(self.tmp.name))
        self.stream.assert_called_once()
        self.assertEqual(self.stream.call_args.kwargs["samplerate"], 48000)
        self.feed(0.25)
        self.assertAlmostEqual(self.mic.level, 0.4)
        pcm = self.stt.stop()
        self.assertEqual(pcm.size, 800)
        self.assertTrue(self.stt.has_signal)
        self.assertTrue(self.mic.active)
        self.feed(-0.25)
        self.assertEqual(self.file.stop(), path)
        self.assertFalse(self.file.error)
        self.assertTrue(self.file.has_signal)
        self.assertFalse(self.mic.active)
        with wave.open(str(path)) as w:
            self.assertEqual(w.getframerate(), 48000)
            self.assertEqual(w.getnframes(), 4800)
            samples = np.frombuffer(w.readframes(4800), dtype="<i2")
            self.assertEqual((samples[0], samples[-1]), (8192, -8192))

    def test_silence_disconnect_recovery_and_reverse_stop(self):
        self.file.start(Path(self.tmp.name))
        self.stt.start()
        with patch("audio_recorder.time.monotonic", return_value=100):
            self.mic._last_input = self.mic._last_signal = 97
            self.assertIn("中断", self.mic.warning)
            self.feed(0)
            self.assertIn("无输入", self.mic.warning)
            self.file.stop()
            self.assertFalse(self.file.has_signal)
            self.assertFalse(self.stt.has_signal)
            self.feed(0.01)
            self.assertFalse(self.mic.warning)
            self.assertTrue(self.stt.has_signal)
            self.assertTrue(self.mic.active)
            self.stream.assert_called_once()

    def test_encoder_error_reported(self):
        with patch.object(self.file, "_writer_loop_wav", side_effect=OSError("磁盘已满")):
            self.file.start(Path(self.tmp.name))
            self.file.stop()
        self.assertIn("磁盘已满", self.file.error)
        self.assertFalse(self.mic.active)

    def test_rejected_rates_release_streams(self):
        self.stream.return_value.start.side_effect = RuntimeError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "无法打开麦克风"):
            self.file.start(Path(self.tmp.name))
        self.assertEqual(self.stream.return_value.close.call_count, 3)
        self.assertFalse(self.mic.active)
        self.assertFalse(list(Path(self.tmp.name).iterdir()))


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.c = FloatingVoiceApp.__new__(FloatingVoiceApp)
        self.c._quitting = False
        self.c._engine = Mock()
        self.c._panel = ExpandedPanelWidget()
        self.c._panel.set_model_ready(True)
        self.c._edit_gen = 4
        self.c._committed_text = ""
        self.c._recorder = Mock(is_recording=False, has_signal=True)
        self.c._had_segment = False

    @unittest.skipUnless(os.sys.platform == "darwin", "macOS only")
    def test_first_permission_callback_returns_void(self):
        import AVFoundation as av

        with patch.object(av, "AVCaptureDevice") as capture:
            capture.authorizationStatusForMediaType_.return_value = av.AVAuthorizationStatusNotDetermined
            access = MicrophoneAccess()
            results = []
            access.decided.connect(results.append)
            access.request()
            callback = capture.requestAccessForMediaType_completionHandler_.call_args.args[1]
            self.assertIsNone(callback(True))
            self.assertEqual(results, [True])

    def test_missing_selected_mic_does_not_silently_switch(self):
        action = Mock()
        self.c._pending_action = action
        self.c._cfg = {"device_name": "已断开的设备"}
        self.c._mic = Mock(active=False)
        with patch.object(self.c, "_refresh_devices"), patch("main.resolve_device_by_name", return_value=None):
            self.c._on_access(True)
        action.assert_not_called()
        self.assertIn("断开", self.c._panel._status_label.text())

    def test_denial_does_not_open_input(self):
        action = Mock()
        self.c._pending_action = action
        with patch.object(self.c._panel, "offer_mic_settings") as settings:
            self.c._on_access(False)
            settings.assert_called_once()
        action.assert_not_called()
        self.assertIsNone(self.c._pending_action)

    def test_empty_recognition_has_actionable_status(self):
        self.c._on_transcribed("", True, 4)
        self.assertIn("未识别", self.c._panel._status_label.text())
        self.c._recorder.has_signal = False
        self.c._finish_recording(np.zeros(16000))
        self.assertIn("没有收到声音", self.c._panel._status_label.text())

    def test_segment_precedes_tail(self):
        self.c._pending_stop = (np.ones(16000), 4)
        with patch("main.TranscribeThread") as worker:
            self.c._active_workers = []
            self.c._on_segment_committed("第一段", False, 4)
            worker.return_value.start.assert_called_once()
            self.c._on_transcribed("结尾", True, 4)
        self.assertEqual(self.c._panel.get_transcript(), "第一段结尾")

    def test_late_segment_does_not_restore_deleted_text(self):
        self.c._pending_stop = (np.ones(16000), 3)
        self.c._on_segment_committed("旧内容", False, 3)
        self.assertEqual(self.c._panel.get_transcript(), "")
        self.assertFalse(self.c._panel._busy)
