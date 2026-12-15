"""Exercise the native music label entry without a window or a real worker."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import unittest


@unittest.skipUnless(find_spec("PySide6"), "Qt desktop not installed")
class MusicLabelEntryTests(unittest.TestCase):
    def setUp(self):
        import mct_desktop_qt as desktop
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.audio = base / "歌曲 01.mp3"
        self.source = base / "maidata.txt"
        self.sections = base / "手工段落.json"
        for path in (self.audio, self.source, self.sections):
            path.touch()
        self.values = dict(audio=str(self.audio), mode="fit", source=str(self.source),
                           level="13.5", difficulty=5, bpm="188", offset="0.02",
                           sections=str(self.sections), output=str(base / "output"),
                           checkpoint="ignore.pt", engine="v5-transformer")
        self.backend = desktop.DashboardBackend()
        self.backend._connected = True
        self.backend._submit_post = Mock(side_effect=AssertionError("must never submit generation"))
        self.factory = Mock(ExitStatus=desktop.QProcess.ExitStatus, ProcessError=desktop.QProcess.ProcessError)
        self.process = self.factory.return_value
        self.viewer = Mock()
        for mocker in (patch.object(desktop, "QProcess", self.factory),
                       patch.object(desktop, "QDesktopServices", self.viewer)):
            mocker.start()
            self.addCleanup(mocker.stop)
        self.addCleanup(self.backend.shutdown)

    def start(self):
        self.backend.startMusicLabels(self.values)
        self.assertTrue(self.backend.musicLabelsActive)
        self.assertTrue(self.backend.actionPending)
        args = self.process.start.call_args.args[1]
        self.assertEqual(Path(args[3]).name, "label_music.py")
        self.assertNotIn("--checkpoint", args)
        self.assertNotIn("ignore.pt", args)
        return dict(zip(args[4::2], args[5::2]))

    def finish(self, code=0):
        callback = self.process.finished.connect.call_args.args[0]
        callback(code, self.factory.ExitStatus.NormalExit)

    def test_fit_uses_original_clock_and_opens_only_its_completed_report_on_request(self):
        opts = self.start()
        self.assertEqual(opts["--source"], str(self.source.resolve()))
        self.assertEqual(opts["--sections"], str(self.sections.resolve()))
        self.assertNotIn("--offset", opts)
        self.assertNotIn("--bpm", opts)
        self.backend.startMusicLabels(self.values)
        self.factory.assert_called_once()
        folder = Path(opts["--output"])
        self.assertEqual(folder.parent, Path(self.values["output"]).resolve())
        report = folder / "music-labels.html"
        report.touch()
        self.finish()
        self.assertTrue(self.backend.musicLabelsReady)
        self.assertFalse(self.backend.actionPending)
        self.viewer.openUrl.assert_not_called()
        self.backend.openMusicLabels()
        self.assertEqual(Path(self.viewer.openUrl.call_args.args[0].toLocalFile()), report)

    def test_dual_studio_requests_only_the_selected_heads_using_original_clock(self):
        checkpoint = self.audio.with_suffix('.pt')
        checkpoint.touch()
        self.values.update(use_dual=True,chart_type='dx',checkpoint=str(checkpoint))
        opts = self.start()
        self.assertEqual(opts['--transformer-checkpoint'],str(checkpoint.resolve()))
        self.assertEqual(opts['--chart-type'],'dx')
        self.assertNotIn('--offset',opts)
        self.assertNotIn('--bpm',opts)
        self.finish(1)

    def test_audio_ignores_stale_fit_source_and_preserves_zero_offset(self):
        self.values.update(mode="audio", source="stale.txt", offset=0, sections="")
        opts = self.start()
        self.assertEqual(opts["--offset"], "0")
        self.assertEqual(opts["--bpm"], "188")
        self.assertNotIn("--source", opts)
        self.assertNotIn("--sections", opts)
        self.finish()
        self.assertFalse(self.backend.musicLabelsReady)
        self.assertIn("失败", self.backend.musicLabelsMessage)

    def test_cancel_and_shutdown_only_stop_the_selected_worker(self):
        folder = Path(self.start()["--output"])
        self.backend.stopMusicLabels()
        self.backend.shutdown()
        self.process.kill.assert_called_once()
        self.process.waitForFinished.assert_called_once()
        (folder / "music-labels.html").touch()
        self.finish()
        self.assertIn("取消", self.backend.musicLabelsMessage)
        self.assertFalse(self.backend.musicLabelsReady)
        self.assertFalse(self.backend.actionPending)
        self.viewer.openUrl.assert_not_called()

    def test_bad_input_and_launch_errors_release_action_lock(self):
        self.backend.startMusicLabels(dict(self.values, source=""))
        self.assertFalse(self.backend.actionPending)
        self.factory.assert_not_called()
        self.start()
        self.process.errorString.return_value = "missing interpreter"
        self.process.errorOccurred.connect.call_args.args[0](self.factory.ProcessError.FailedToStart)
        self.assertFalse(self.backend.actionPending)
        self.assertFalse(self.backend.musicLabelsActive)
        self.assertIn("missing interpreter", self.backend.musicLabelsMessage)
        self.finish(1)
        self.assertIn("missing interpreter", self.backend.musicLabelsMessage)


if __name__ == "__main__":
    unittest.main()
