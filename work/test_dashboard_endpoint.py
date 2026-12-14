from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from app_version import VERSION
from dashboard_endpoint import DashboardIdentityError, identity_payload, select_endpoint, validate_identity


class DashboardEndpointTests(TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_rejects_old_and_mixed_versions(self):
        correct = identity_payload(self.root)
        validate_identity(correct, self.root)
        old_v4 = dict(correct)
        old_v4.pop('v5', None)
        old_v4['v4'] = {'version': '0.5.0'}
        for state in (
            {'release_root': str(self.root), 'v4': {'version': '0.5.0'}},
            {'release_root': str(self.root), 'v5': {'version': '0.5.0'}},
            identity_payload(self.root, training_version='0.5.0'),
            old_v4,
            {**correct, 'v5': {'version': '0.5.0'}},
            identity_payload(self.root.parent),
            {**correct, 'core_version': 'V4'},
        ):
            with self.subTest(state=state), self.assertRaises(DashboardIdentityError):
                validate_identity(state, self.root)

    def test_idle_stale_listener_uses_next_port_and_reuses_healthy_one(self):
        stale = {'release_root': str(self.root), 'v5': {'active': False, 'version': '0.5.0'}}
        with patch('dashboard_endpoint.probe', side_effect=lambda port: stale if port == 5070 else None):
            self.assertEqual(select_endpoint(self.root, 5070), (5071, False))
        listeners = {5070: {}, 5072: identity_payload(self.root)}
        with patch('dashboard_endpoint.probe', side_effect=listeners.get):
            self.assertEqual(select_endpoint(self.root, 5070), (5072, True))

    def test_blocks_handoff_when_same_project_has_a_running_task(self):
        stale = {'release_root': str(self.root), 'v5': {'active': True, 'version': '0.5.0'}}
        with patch('dashboard_endpoint.probe', return_value=stale):
            with self.assertRaisesRegex(DashboardIdentityError, '仍有任务'):
                select_endpoint(self.root, 5070)

    def test_current_version_accepts_legacy_v4_identity_key(self):
        state = identity_payload(self.root)
        state.pop('v5', None)
        state['v4'] = {'version': VERSION}
        validate_identity(state, self.root)

    def test_pinned_previews_do_not_attach_to_a_pre_feature_listener(self):
        old = identity_payload(self.root)
        old.pop('comparison_preview')
        listeners = {5070: old}
        with patch('dashboard_endpoint.probe', side_effect=listeners.get):
            self.assertEqual(select_endpoint(self.root, 5070), (5070, True))
            self.assertEqual(select_endpoint(self.root, 5070, require_comparison=True), (5071, False))
            listeners[5072] = identity_payload(self.root)
            self.assertEqual(select_endpoint(self.root, 5070, require_comparison=True), (5072, True))
