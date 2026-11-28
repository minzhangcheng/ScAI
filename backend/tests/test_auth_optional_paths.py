"""Authentication exemptions are limited to exact route boundaries.

Every file, download, report and figure alias is authenticated.
The only token-authorized deliveries are the exact one-shot export exchange
and the exact one-shot single-file delivery redemption.
"""
import pytest

from backend.middleware.auth import _is_auth_optional


@pytest.mark.parametrize("path, expected", [
    ('/api/session/x/report/../etc', False),
    ('/api/session/x/./export', False),
    ('/api/session/abc/export', False),
    ('/api/session/abc/export/prepare', False),
    ('/api/session/abc/export/download', True),
    ('/api/session/abc/export/download?token=one-shot', True),
    ('/api/session/abc/export/download/extra', False),
    ('/api/session/abc/export/download/', False),
    ('/api/session/abc/file-delivery/download?token=one-shot', True),
    ('/api/session/abc/file-delivery/ticket', False),
    ('/api/session/abc/file-delivery/download/extra', False),
    ('/api/session/abc/x/file-delivery/download', False),
    ('/api/session//export/download', False),
    ('/api/session/abc/notexport/extra', False),
    ('/api/session/abc/exports', False),
    ('/api/session/abc/myexport/data', False),
    ('/api/session/abc/report/html', False),
    ('/api/session/abc/report/preview', False),
    ('/api/session/abc/report/figure/x.png', False),
    ('/api/session/abc/something/report/html', False),
    ('/api/session/abc/exploration-report/html', False),
    ('/api/session/abc/annotation-report/html', False),
    ('/api/session/abc/detailed-report/html', False),
    ('/api/session/abc/stage-review-report/r1/html', False),
    ('/api/session/abc/round-report/s1/html', False),
    ('/api/session/abc/x/exploration-report/html', False),
    ('/api/session/abc/figure/fid/png', False),
    ('/api/session/abc/integrated-report/g/figure/1', False),
    ('/api/session/abc/x/figure/fid/png', False),
    ('/api/file/something', False),
    ('/api/download/something', False),
    ('/api/file', False),
    ('/api/download', False),
    ('/api/admin/users', False),
    ('/api/session/abc/detail', False),
])
def test_auth_optional_route_boundaries(path, expected):
    assert _is_auth_optional(path) is expected
