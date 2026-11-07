"""Override of python-for-android's OpenSSL recipe, for Fedora build hosts.

Why this exists
---------------
The OpenSSL recipe drives its whole build with Perl: first ``perl Configure``,
then the generated Makefile, which calls ``util/mkdef.pl`` and ``util/dofile.pl``
with whatever interpreter path Configure recorded. Fedora splits the Perl
standard library across RPM packages, so the base install lacks FindBin,
IPC::Cmd, Params::Check and friends; those RPMs are unpacked by hand into
``~/tools/perlmods`` (see ``android/build.py --add-perl-module``, which needs no
sudo).

Setting PERL5LIB in the shell does not reach those Perl scripts: python-for-
android builds a curated environment for each recipe (``Arch.get_env()`` starts
from an empty dict and copies across only HOME, the proxy variables and CCACHE_*
/ SOURCE_DATE_EPOCH style names), so a shell-level PERL5LIB is dropped before
perl runs. A ``perl`` wrapper on PATH fails too: Configure records the resolved
interpreter, and the Makefile then runs /usr/bin/perl directly. Adding the
variable inside ``get_recipe_env()`` is the only place where it survives.

Overriding a built-in recipe this way is supported: ``Recipe.recipe_dirs()``
looks in the ``--local-recipes`` directory first, and the PySide6 Android
deploy tool passes ``deployment/recipes`` there, which is also where it puts
the generated PySide6 and shiboken6 recipes.

Why the built-in recipe is loaded by path
-----------------------------------------
While this module is being imported it is itself registered as
``pythonforandroid.recipes.openssl``, so importing that name from here would
resolve to a half-initialised module.
"""

import importlib.util
import os
import os.path

import pythonforandroid
from pythonforandroid.recipe import Recipe  # noqa: F401  keeps the base import working


def _perl_module_path() -> str:
    """The Perl library dirs that hold the hand-unpacked RPM contents."""
    root = os.path.join(os.path.expanduser("~"), "tools", "perlmods")
    dirs = [
        os.path.join(root, "usr", "share", "perl5"),
        os.path.join(root, "usr", "share", "perl5", "vendor_perl"),
        os.path.join(root, "usr", "lib64", "perl5"),
        os.path.join(root, "usr", "lib64", "perl5", "vendor_perl"),
    ]
    return os.pathsep.join(d for d in dirs if os.path.isdir(d))


_p4a_package_dir = os.path.dirname(pythonforandroid.__file__)
_base_recipe_file = os.path.join(_p4a_package_dir, "recipes", "openssl", "__init__.py")
_spec = importlib.util.spec_from_file_location(
    "_historia_chan_openssl_base", _base_recipe_file
)
_base_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base_module)


class OpenSSLRecipe(_base_module.OpenSSLRecipe):
    """Same build as upstream, with the Perl module path added to the env."""

    def get_recipe_env(self, *args, **kwargs):
        # Signature taken through as-is: the built-in recipe does not use the
        # same arguments as Recipe.get_recipe_env.
        env = super().get_recipe_env(*args, **kwargs)
        perl_path = _perl_module_path()
        if perl_path:
            env["PERL5LIB"] = perl_path
        return env


recipe = OpenSSLRecipe()
