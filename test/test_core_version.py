"""The SCS core built into scs has the package's own version.

scs.__version__ is the version of the SCS C library compiled into the
extension, from the scs_source submodule. Each scs release pins scs_source at
an SCS commit of the same version (the SCS release tag, since 3.2.6), so the
two agree. A .postN release has the core version of its base release (the core
commit may move, as at 3.2.4.post2), so the comparison is on the release
numbers only. Any commit that moves scs_source to a core with a new version
must set the package version to match in the same commit.

A build that compiles the extension against another SCS checkout, such as a
packaging recipe whose separately pinned core was not moved at a version bump,
fails here instead of shipping an older solver under a newer version.

Needs scs installed as a distribution (pip, wheel or conda): the package
version is read from its metadata.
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


def test_core_version_matches_package_version():
    package = version("scs")
    assert release(package) == scs.__version__, (
        f"scs {package} is built with the SCS {scs.__version__} core: build "
        f"it against the SCS {release(package)} release (scs_source), or set "
        f"the package version to match the core"
    )
