"""Check preview state transitions without starting Chromium or audio playback."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class PreviewFallbackTests(unittest.TestCase):
    def setUp(self):
        try:
            from miaview_web_preview import MiaViewWebDialog
            from mct_desktop_qt import DashboardBackend
        except ImportError as exc:
            self.skipTest(f'Qt WebEngine unavailable: {exc}')
        self.backend = DashboardBackend
        self.web = SimpleNamespace(_closed=False, _failed=False, _checking=False,
                                   _deadline=Mock(), _poll=Mock(), status=Mock(), view=Mock(),
                                   fallbackRequested=Mock())
        for name in ('_loaded', '_check_player', '_player_state', '_fail', '_stop_checks'):
            setattr(self.web, name, getattr(MiaViewWebDialog, name).__get__(self.web))

    def test_html_load_waits_for_sdk_and_chart_before_showing_ready(self):
        self.web._loaded(True)
        check = self.web.view.page.return_value.runJavaScript
        check.assert_called_once()
        self.web._check_player()
        check.assert_called_once()  # A slow renderer must not accumulate requests.
        check.call_args.args[1]('loading')
        self.web.status.setText.assert_not_called()
        self.web._check_player()
        check.call_args.args[1]('ready')
        self.web._deadline.stop.assert_called_once()
        self.web.status.setText.assert_called_once_with('本地 MiaView Web 已就绪')
        self.web.fallbackRequested.emit.assert_not_called()

    def test_renderer_error_after_success_is_handled_once(self):
        self.web._player_state('ready')
        self.web._player_state('error')
        self.web._loaded(False)
        self.web._player_state('ready')
        self.web.fallbackRequested.emit.assert_called_once()
        self.web._poll.stop.assert_called_once()
        self.assertNotIn('已就绪', self.web.status.setText.call_args.args[0])

    def test_close_ignores_late_js_response(self):
        self.web._loaded(True)
        callback = self.web.view.page.return_value.runJavaScript.call_args.args[1]
        self.web._stop_checks()
        callback('error')
        self.web._loaded(False)
        self.web.fallbackRequested.emit.assert_not_called()

    def test_only_replace_the_failing_window_and_keep_the_verified_bundle(self):
        web, current = Mock(), Mock()
        backend = SimpleNamespace(_chart_preview=current, _show_preview=Mock(), toast=Mock())
        url = 'http://127.0.0.1:9999/preview/example/'
        document = dict(events=[dict(time=1., notes=[])])
        native = Mock()
        with patch.dict('sys.modules', {'native_chart_preview': SimpleNamespace(ChartPreviewDialog=native)}):
            self.backend._native_preview(backend, url, document, b'cover', failed=web)
            native.assert_not_called()
            backend._chart_preview = web
            self.backend._native_preview(backend, url, document, b'cover', failed=web, reason='WebGL')
            native.assert_called_once_with(document, url+'audio', b'cover')
            web.close.assert_called_once()
            current.close.assert_not_called()
            backend._show_preview.assert_called_once_with(native.return_value)
            backend.toast.emit.assert_called_once()


if __name__ == '__main__':
    unittest.main()
