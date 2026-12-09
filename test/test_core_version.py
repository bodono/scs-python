"""The SCS core built into scs has the package's own version.

scs.__version__ is the version of the SCS C library compiled into the
extension, from the scs_source submodule. Each scs release pins scs_source at
the SCS release of the same version and bumps both in one commit, so the two
agree. A .postN, pre-release or dev version of scs keeps the core of its base
version, so the comparison is on the release numbers only.

A build that compiles the extension against another SCS checkout, such as a
packaging recipe whose separately pinned core was not moved at a version bump,
fails here instead of shipping an older solver under a newer version.
"""
import re
from importlib.metadata import version

import scs


def release(v):
    """The release numbers of a version string: '3.2.7.post2' -> '3.2.7'."""
    return re.match(r"\d+(\.\d+)*", v).group(0)


def test_release_numbers():
    assert release("3.3.2") == "3.3.2"
    assert release("3.2.7.post2") == "3.2.7"
    assert release("3.4.0rc1") == "3.4.0"
    assert release("3.4.0.dev0") == "3.4.0"


def test_core_version_matches_package_version():
    package = version("scs")
    assert release(package) == scs.__version__, (
        f"scs {package} is built with the SCS {scs.__version__} core; its "
        f"scs_source should be the SCS {release(package)} release"
    )
